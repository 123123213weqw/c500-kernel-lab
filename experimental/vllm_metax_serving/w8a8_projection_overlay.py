"""运行时加载和校验：只通过显式 load-format 替换本地投影权重。"""
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path

from c500_projection_contract import PROJECTIONS, REVISION, SHARD, quantization_config, read_header


MANIFEST = "C500_PROJECTION_OVERLAY.json"


LOAD_FORMAT = "c500_projection_overlay"


GROUPS = {
    "gdn": ("linear_attn", "linear_attention"),
    "attention": ("self_attn", "full_attention"),
}


FUSED_ALIAS = {"gdn": {"qkvz": "in_proj_qkvz"}, "attention": {"qkv": "qkv_proj"}}


def expected_layers(group):
    return [i for i in range(64) if (i % 4 == 3) == (group == "attention")]


def selection_slots(layers, slots=None):
    if not layers or not set(layers) <= GROUPS.keys():
        raise ValueError("unsupported projection groups")
    slots = {} if slots is None else slots
    if not set(slots) <= layers.keys():
        raise ValueError("slot selection requires the corresponding layer group")
    result = {}
    for group in layers:
        names = slots.get(group, tuple(PROJECTIONS[group]))
        if not names or len(set(names)) != len(names) or not set(names) <= PROJECTIONS[group].keys():
            raise ValueError(f"unrecognized or fragmented projection slot selection: {group}")
        result[group] = tuple(sorted(names))
    return result


def selected(layers, slots=None):
    groups_to_slots = selection_slots(layers, slots)
    out = {}
    for group, indexes in sorted(layers.items()):
        if len(indexes) != len(set(indexes)) or not indexes or not set(indexes) <= set(expected_layers(group)):
            raise ValueError(f"invalid target layers for {group}")
        for n in indexes:
            for slot in groups_to_slots[group]:
                for key, shape in PROJECTIONS[group][slot]:
                    out[f"model.language_model.layers.{n}.{key}"] = shape
    return out


def delta_quant_config(config, layers, slots=None):
    selected(layers, slots)
    groups_to_slots = selection_slots(layers, slots)
    baseline = quantization_config(list(range(64)))
    if config != baseline:
        raise ValueError("overlay requires the unchanged all-MLP W8A8 base")
    scheme = baseline["config_groups"]["target_mlp_w8a8"]
    prefix = r"(?:language_model\.model|model\.language_model|model)"
    for group, indexes in sorted(layers.items()):
        branch, _ = GROUPS[group]
        ids = "|".join(map(str, sorted(indexes)))
        aliases = set()
        for slot in groups_to_slots[group]:
            aliases.update(part[0].split(".")[-2] for part in PROJECTIONS[group][slot])
            if slot in FUSED_ALIAS[group]:
                aliases.add(FUSED_ALIAS[group][slot])
        names = "|".join(sorted(aliases))
        baseline["config_groups"][f"target_{group}_w8a8"] = {
            **scheme, "targets": [rf"re:^{prefix}\.layers\.(?:{ids})\.{branch}\.(?:{names})$"]}
    return baseline


def scale_name(weight):
    return weight.removesuffix(".weight") + ".weight_scale"


def check_entry(name, spec, dtype, shape, scalar_bytes):
    if (spec["dtype"] != dtype or tuple(spec["shape"]) != tuple(shape)
            or spec["data_offsets"][1] - spec["data_offsets"][0] != scalar_bytes):
        raise ValueError(f"unexpected dtype, shape or byte span: {name}")


def inspect(candidate):
    marker = json.loads((candidate / MANIFEST).read_text())
    if marker.get("version") == 2:
        return inspect_view(candidate, marker)
    return inspect_materialized(candidate, marker)


def inspect_materialized(candidate, marker):
    if marker["version"] != 1 or marker["base_revision"] != REVISION:
        raise ValueError("unrecognized projection-overlay manifest")
    index = (candidate / "model.safetensors.index.json").read_bytes()
    if sha256(index).hexdigest() != marker["base_index_sha256"]:
        raise ValueError("base index digest mismatch")
    names = selected(marker["layers"])
    overlay = marker["weights"]
    if set(names) != set(overlay):
        raise ValueError("overlay weight inventory is incomplete or out of scope")
    config = json.loads((candidate / "config.json").read_text())["quantization_config"]
    if config != delta_quant_config(quantization_config(list(range(64))), marker["layers"]):
        raise ValueError("overlay quantization configuration mismatch")
    by_file = defaultdict(set)
    for name, file in overlay.items():
        if not SHARD.fullmatch(file):
            raise ValueError("invalid overlay shard name")
        by_file[file].update((name, scale_name(name)))
    for file, keys in by_file.items():
        path = candidate / "overlay" / file
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing local overlay shard")
        header = read_header(path)
        if set(header) != keys:
            raise ValueError("wrong overlay shard inventory")
        for name in keys & names.keys():
            n, k = names[name]
            scale = scale_name(name)
            check_entry(name, header[name], "I8", (n, k), n * k)
            check_entry(scale, header[scale], "F32", (n, 1), 4 * n)
    return marker


def inspect_view(candidate, marker):
    parent = candidate / "base"
    delta = candidate / "overlay"
    if (not parent.is_symlink() or not delta.is_symlink()
            or delta.resolve(strict=True) != (parent / "overlay").resolve(strict=True)):
        raise ValueError("view requires links to the validated overlay and base")
    if any(candidate.glob("*.safetensors")) or any(candidate.glob("*.bin")):
        raise ValueError("view must not allow ordinary checkpoint loading")
    blob = (parent / MANIFEST).read_bytes()
    if sha256(blob).hexdigest() != marker["parent_manifest_sha256"]:
        raise ValueError("parent manifest digest mismatch")
    upstream = inspect_materialized(parent, json.loads(blob))
    if any(marker[k] != upstream[k] for k in ("base_revision", "base_index_sha256")):
        raise ValueError("view base provenance mismatch")
    digest = sha256((candidate / "model.safetensors.index.json").read_bytes()).hexdigest()
    if digest != marker["base_index_sha256"]:
        raise ValueError("base index digest mismatch")
    slots = marker.get("slots")
    names = selected(marker["layers"], slots)
    if not names.keys() <= upstream["weights"].keys():
        raise ValueError("view cannot introduce unprepared tensors")
    if marker["weights"] != {k: upstream["weights"][k] for k in names}:
        raise ValueError("view weight map diverges from parent")
    quant = json.loads((candidate / "config.json").read_text())["quantization_config"]
    if quant != delta_quant_config(quantization_config(list(range(64))), marker["layers"], slots):
        raise ValueError("view quantization configuration mismatch")
    return marker


def replaced_weights(base, overlay, tensors):
    """Replace a BF16 tensor exactly once, keep original key and order."""
    remaining = set(overlay)
    for name, weight in base:
        if name not in overlay:
            yield name, weight
            continue
        if name not in remaining:
            raise ValueError(f"duplicate base weight: {name}")
        remaining.remove(name)
        yield name, tensors[overlay[name]].get_tensor(name)
        scale = scale_name(name)
        yield scale, tensors[overlay[name]].get_tensor(scale)
    if remaining:
        raise ValueError(f"missing base weights: {sorted(remaining)}")


_registered = False


def register_vllm():
    """The only version adapter. Scope is an opt-in local safetensors loader."""
    global _registered
    if _registered:
        return
    from safetensors import safe_open
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    @register_model_loader(LOAD_FORMAT)
    class ProjectionOverlayLoader(DefaultModelLoader):
        def __init__(self, load_config):
            super().__init__(replace(load_config, load_format="safetensors"))

        def _prepare_weights(self, model_name_or_path, *args, **kwargs):
            # v0.28 adapter: keep tensor files out of vanilla loader's glob.
            path = Path(model_name_or_path)
            manifest = path / MANIFEST
            if manifest.is_file() and json.loads(manifest.read_text()).get("version") == 2:
                inspect(path)
                model_name_or_path = str((path / "base").resolve(strict=True))
            return super()._prepare_weights(model_name_or_path, *args, **kwargs)

        def load_model(self, vllm_config, model_config, prefix=""):
            result = super().load_model(vllm_config, model_config, prefix=prefix)
            norm = os.environ.get("C500_GEMMA_PREFILL_NORM")
            if norm in ("1", "exact", "wave") and type(result).__name__ != "Qwen3_5MTP":
                from c500_gemma_prefill import attach
                attach(result, vllm_config, model_config, norm)
            return result

        def get_all_weights(self, model_config, model):
            candidate = Path(model_config.model)
            marker = inspect(candidate)
            weights = marker["weights"]
            with ExitStack() as stack:
                overlay = {name: stack.enter_context(safe_open(candidate / "overlay" / name,
                                                               framework="pt", device="cpu"))
                           for name in sorted(set(weights.values()))}
                yield from replaced_weights(super().get_all_weights(model_config, model), weights, overlay)
            print(f"C500 projection overlay consumed {len(weights)} replacement weights", flush=True)

    _registered = True
