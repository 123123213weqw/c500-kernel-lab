"""离线生成 C500 投影增量或零拷贝视图，不依赖压测模块。"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil

from c500_projection_contract import METADATA, REVISION, SHARD, quantization_config, read_header
from w8a8_checkpoint import quantize_cpu
from w8a8_projection_overlay import (
    GROUPS, MANIFEST, check_entry, delta_quant_config, expected_layers, inspect,
    inspect_materialized, inspect_view, scale_name, selected, selection_slots,
)


def base_plan(base, layers):
    marker = json.loads((base / "C500_EXPERIMENT.json").read_text())
    if marker["base_revision"] != REVISION or marker["layers"] != list(range(64)):
        raise ValueError("unrecognized base manifest")
    names = selected(layers)
    config = json.loads((base / "config.json").read_text())
    layer_types = config["text_config"]["layer_types"]
    if len(layer_types) != 64 or any(layer_types[i] != kind for group, (_, kind) in GROUPS.items()
                                     for i in expected_layers(group)):
        raise ValueError("unexpected original attention schedule")
    config["quantization_config"] = delta_quant_config(config["quantization_config"], layers)
    index_path = base / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())["weight_map"]
    if any(not SHARD.fullmatch(p) for p in set(index.values())):
        raise ValueError("invalid base shard names")
    items = defaultdict(list)
    count_bytes = 0
    for name, (n, k) in sorted(names.items()):
        if scale_name(name) in index:
            raise ValueError(f"preexisting projection scale: {name}")
        items[index[name]].append(name)
        count_bytes += n * k + 4 * n
    for shard, keys in items.items():
        header = read_header(base / shard)
        for name in keys:
            n, k = names[name]
            check_entry(name, header[name], "BF16", (n, k), 2 * n * k)
    return config, sorted(set(index.values())), dict(sorted(items.items())), count_bytes


def prepare_view(parent, dest, layers, slots=None):
    if dest.exists() or dest.is_symlink() or dest == parent or parent in dest.parents:
        raise ValueError("view must be a fresh directory outside its parent")
    blob = (parent / MANIFEST).read_bytes()
    upstream = inspect_materialized(parent, json.loads(blob))
    names = selected(layers, slots)
    if not names.keys() <= upstream["weights"].keys():
        raise ValueError("requested projection was not materialized")
    marker = {
        "version": 2, "base_revision": upstream["base_revision"],
        "base_index_sha256": upstream["base_index_sha256"],
        "parent_manifest_sha256": sha256(blob).hexdigest(),
        "layers": layers, "weights": {k: upstream["weights"][k] for k in names},
        "payload_bytes": 0,
    }
    if slots is not None:
        marker["slots"] = {group: list(names) for group, names in selection_slots(layers, slots).items()}
    config = json.loads((parent / "config.json").read_text())
    config["quantization_config"] = delta_quant_config(quantization_config(list(range(64))), layers, slots)
    tmp = dest.with_name(dest.name + ".incomplete")
    tmp.mkdir(mode=0o700)
    for name in (*METADATA, "C500_EXPERIMENT.json", "model.safetensors.index.json"):
        (tmp / name).symlink_to((parent / name).resolve(strict=True))
    (tmp / "base").symlink_to(parent, target_is_directory=True)
    (tmp / "overlay").symlink_to(parent / "overlay", target_is_directory=True)
    (tmp / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (tmp / MANIFEST).write_text(json.dumps(marker, indent=2) + "\n")
    inspect_view(tmp, marker)
    if dest.exists() or dest.is_symlink():
        raise ValueError("destination appeared during view preparation")
    tmp.rename(dest)
    print(json.dumps({"view": dest.name, "weights": len(names), "payload_bytes": 0, "layers": layers}),
          flush=True)


def prepare(base, dest, layers, threads, reserve_gib, plan):
    config, source_shards, items, bytes_to_write = base_plan(base, layers)
    manifest = {"version": 1, "base_revision": REVISION, "layers": layers,
                "base_index_sha256": sha256((base / "model.safetensors.index.json").read_bytes()).hexdigest(),
                "payload_bytes": bytes_to_write,
                "weights": {weight: shard for shard, keys in items.items() for weight in keys}}
    print(json.dumps({k: v for k, v in manifest.items() if k != "weights"},
                     sort_keys=True), flush=True)
    if plan:
        return
    if dest.exists() or dest.is_symlink() or dest == base or base in dest.parents:
        raise ValueError("destination must be fresh and outside the base")
    if shutil.disk_usage(dest.parent).free < bytes_to_write + (reserve_gib + 1) * (1 << 30):
        raise ValueError("insufficient disk space with requested reserve")
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch.set_num_threads(threads)
    tmp = dest.with_name(dest.name + ".incomplete")
    tmp.mkdir(mode=0o700)
    (tmp / "overlay").mkdir()
    for name in (*METADATA, "C500_EXPERIMENT.json", "model.safetensors.index.json", *source_shards):
        (tmp / name).symlink_to((base / name).resolve(strict=True))
    for i, (shard, keys) in enumerate(items.items(), 1):
        with safe_open(base / shard, framework="pt", device="cpu") as src:
            tensors = {}
            with torch.inference_mode():
                for key in keys:
                    tensors[key], tensors[scale_name(key)] = quantize_cpu(src.get_tensor(key), torch)
            save_file(tensors, tmp / "overlay" / shard, metadata={"format": "pt"})
            del tensors
        print(f"wrote delta {i}/{len(items)}: {shard} ({len(keys)} weights)", flush=True)
    (tmp / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    inspect(tmp)
    if dest.exists() or dest.is_symlink():
        raise ValueError("destination appeared during conversion")
    tmp.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base", type=Path)
    mode.add_argument("--view-of", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--group", choices=("gdn", "attention", "both"), default="both")
    p.add_argument("--gdn-slot", choices=("out", "qkvz"),
                   help="only replace one whole merged GDN slot in a view")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--reserve-gib", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if not 1 <= a.threads <= 8 or a.reserve_gib < 8:
        p.error("require 1-8 CPU threads and at least 8 GiB reserve")
    groups = sorted(GROUPS) if a.group == "both" else [a.group]
    if a.gdn_slot and (not a.view_of or "gdn" not in groups):
        p.error("--gdn-slot requires --view-of and a GDN group")
    layers = {g: expected_layers(g)[:1] if a.smoke else expected_layers(g) for g in groups}
    out = a.out.parent.resolve(strict=True) / a.out.name
    if a.view_of:
        if a.plan:
            p.error("a view only writes validated links and configuration, not weights")
        prepare_view(a.view_of.resolve(strict=True), out, layers,
                     {"gdn": [a.gdn_slot]} if a.gdn_slot else None)
    else:
        prepare(a.base.resolve(strict=True), out, layers, a.threads, a.reserve_gib, a.plan)


if __name__ == "__main__":
    main()
