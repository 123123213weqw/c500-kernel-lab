"""离线构建指定 Qwen 27B 的原生 compressed-tensors W8A8 MLP 权重。"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
import time

from c500_projection_contract import METADATA, REVISION, SHARD, quantization_config, read_header


SOURCE_WEIGHT = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"
)


SHAPES = {"gate_proj": (17408, 5120), "up_proj": (17408, 5120),
          "down_proj": (5120, 17408)}


def layer_set(value):
    items = list(range(64)) if value == "all" else [int(x) for x in value.split(",")]
    if not items or len(items) != len(set(items)) or any(not 0 <= n < 64 for n in items):
        raise ValueError("layers must be all or distinct integers in [0, 63]")
    return sorted(items)


def select_weights(weight_map, layers):
    selected = {}
    for name, shard in weight_map.items():
        if not isinstance(shard, str) or not SHARD.fullmatch(shard):
            raise ValueError(f"unexpected shard name for {name}")
        match = SOURCE_WEIGHT.fullmatch(name)
        if match and int(match[1]) in layers:
            selected[name] = (shard, SHAPES[match[2]])
    expected = {f"model.language_model.layers.{n}.mlp.{slot}.weight"
                for n in layers for slot in SHAPES}
    if set(selected) != expected:
        raise ValueError(f"target weights missing: {sorted(expected - selected.keys())}")
    if any(name.removesuffix(".weight") + ".weight_scale" in weight_map for name in selected):
        raise ValueError("existing scales: checkpoint is not the unquantized input")
    return selected


def source_plan(source, layers):
    if (source / "VERIFIED").read_text().strip() != REVISION:
        raise ValueError("target revision or verification marker mismatch")
    config = json.loads((source / "config.json").read_text())
    text = config["text_config"]
    if (text.get("model_type"), text.get("num_hidden_layers"), text.get("hidden_size"),
            text.get("intermediate_size")) != ("qwen3_5_text", 64, 5120, 17408):
        raise ValueError("unexpected target model dimensions")
    if config.get("quantization_config") or text.get("quantization_config"):
        raise ValueError("source already has quantization config")
    index = json.loads((source / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    selected = select_weights(weight_map, layers)
    by_shard = defaultdict(set)
    for key, shard in weight_map.items():
        by_shard[shard].add(key)
    touched = {x[0] for x in selected.values()}
    sizes = {}
    shard_bytes = 0
    for shard, keys in sorted(by_shard.items()):
        header = read_header(source / shard)
        if set(header) != keys:
            raise ValueError(f"shard keys mismatch: {shard}")
        for name, spec in header.items():
            start, stop = spec["data_offsets"]
            num_bytes = stop - start
            if name in selected:
                n, k = selected[name][1]
                if spec["dtype"] != "BF16" or spec["shape"] != [n, k] or num_bytes != 2 * n * k:
                    raise ValueError(f"weight layout mismatch: {name}")
                num_bytes = n * k + n * 4
            sizes[name] = num_bytes
        if shard in touched:
            shard_bytes += sum(sizes[name] for name in keys)
    return config, index, by_shard, selected, sizes, shard_bytes


def quantize_cpu(weight, torch):
    n, k = weight.shape
    codes = torch.empty((n, k), dtype=torch.int8)
    scales = torch.empty((n, 1), dtype=torch.float32)
    for start in range(0, n, 2048):
        x = weight[start : start + 2048].float()
        scale = (x.abs().amax(dim=1, keepdim=True) / 127).clamp(min=1e-6)
        if not torch.isfinite(scale).all().item():
            raise ValueError("non-finite input weight")
        scales[start : start + len(x)] = scale
        codes[start : start + len(x)] = (x / scale).round().clamp(-127, 127).to(torch.int8)
    return codes, scales


def convert(source, output, layers, reserve_gib, threads, plan_only):
    config, index, by_shard, selected, sizes, shard_bytes = source_plan(source, layers)
    touched = {x[0] for x in selected.values()}
    info = {
        "scope": "experimental candidate, not verified for production",
        "base_revision": REVISION,
        "source_index_sha256": sha256((source / "model.safetensors.index.json").read_bytes()).hexdigest(),
        "layers": layers, "selected_weights": len(selected), "rewritten_shards": sorted(touched),
        "planned_payload_bytes_to_write": shard_bytes,
    }
    print(json.dumps(info, ensure_ascii=False), flush=True)
    if plan_only:
        return
    if output.exists() or output.is_symlink() or output == source or source in output.parents:
        raise ValueError("output must be a new path outside the source checkpoint")
    parent = output.parent
    if not parent.is_dir() or shutil.disk_usage(parent).free < shard_bytes + (reserve_gib + 1) * 2**30:
        raise ValueError("insufficient free bytes after reserving filesystem headroom")
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(threads)
    start = time.monotonic()
    staging = parent / (output.name + ".incomplete")
    staging.mkdir(mode=0o700)
    for name in METADATA:
        shutil.copyfile(source / name, staging / name)
    dest_map = dict(index["weight_map"])
    for i, (shard, keys) in enumerate(sorted(by_shard.items()), 1):
        dest = staging / shard
        if shard not in touched:
            # 不写源模型；未变化的 shard 仍依赖已验证原快照。
            dest.symlink_to((source / shard).resolve(strict=True))
            continue
        with safe_open(source / shard, framework="pt", device="cpu") as fh:
            tensors = {}
            for name in sorted(keys):
                w = fh.get_tensor(name)
                if name not in selected:
                    tensors[name] = w
                    continue
                q, scale = quantize_cpu(w, torch)
                tensors[name] = q
                scale_name = name.removesuffix(".weight") + ".weight_scale"
                tensors[scale_name] = scale
                dest_map[scale_name] = shard
            save_file(tensors, dest, metadata={"format": "pt"})
            del tensors
        if set(read_header(dest)) != {name for name, file in dest_map.items() if file == shard}:
            raise ValueError(f"written shard keys mismatch: {shard}")
        print(f"converted {i}/{len(by_shard)} {shard}", flush=True)
    config["quantization_config"] = quantization_config(layers)
    new_index = {**index, "weight_map": dest_map, "metadata": {
        **index.get("metadata", {}), "total_size": sum(sizes.values()),
    }}
    for name, body in (("config.json", config), ("model.safetensors.index.json", new_index),
                       ("C500_EXPERIMENT.json", {**info, "conversion_elapsed_s": time.monotonic() - start})):
        (staging / name).write_text(json.dumps(body, indent=2) + "\n")
    if output.exists() or output.is_symlink():
        raise ValueError("output appeared after starting the conversion")
    staging.rename(output)
    print(f"prepared candidate {output.name}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", required=True)
    p.add_argument("--reserve-gib", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    if a.reserve_gib < 8 or not 1 <= a.threads <= 8:
        p.error("reserve at least eight GiB and use one to eight CPU threads")
    source = a.source.resolve(strict=True)
    destination = a.out.parent.resolve() / a.out.name
    try:
        convert(source, destination, layer_set(a.layers), a.reserve_gib, a.threads, a.plan)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"candidate not prepared: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
