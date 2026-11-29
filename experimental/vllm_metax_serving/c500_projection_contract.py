"""CPU-only schema shared by C500 runtime validation and offline builders."""
import json
import re
import struct


REVISION = "6e218df9c23850fe143662112737b1fcb62ee880"


SHARD = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")


METADATA = ("chat_template.jinja", "generation_config.json", "merges.txt",
            "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
            "video_preprocessor_config.json", "vocab.json")


PROJECTIONS = {
    "mlp": {
        "gate_up": [("mlp.gate_proj.weight", (17408, 5120)),
                    ("mlp.up_proj.weight", (17408, 5120))],
        "down": [("mlp.down_proj.weight", (5120, 17408))],
    },
    "gdn": {
        "qkvz": [("linear_attn.in_proj_qkv.weight", (10240, 5120)),
                 ("linear_attn.in_proj_z.weight", (6144, 5120))],
        "out": [("linear_attn.out_proj.weight", (5120, 6144))],
    },
    "attention": {
        "qkv": [("self_attn.q_proj.weight", (12288, 5120)),
                ("self_attn.k_proj.weight", (1024, 5120)),
                ("self_attn.v_proj.weight", (1024, 5120))],
        "out": [("self_attn.o_proj.weight", (5120, 6144))],
    },
}


def quantization_config(layers):
    ids = "|".join(map(str, layers))
    # 文本构造器的路径，以及加载前后使用的目标模型别名；不匹配 mtp 或视觉分支。
    prefix = r"(?:language_model\.model|model\.language_model|model)"
    target = rf"re:^{prefix}\.layers\.(?:{ids})\.mlp\.(?:gate_proj|up_proj|gate_up_proj|down_proj)$"
    return {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "quantization_status": "compressed",
        "ignore": [],
        "config_groups": {
            "target_mlp_w8a8": {
                "targets": [target],
                "input_activations": {"num_bits": 8, "type": "int", "strategy": "token",
                                      "symmetric": True, "dynamic": True},
                "weights": {"num_bits": 8, "type": "int", "strategy": "channel",
                            "symmetric": True, "dynamic": False},
            },
        },
    }


def read_header(path):
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"truncated shard: {path.name}")
        size, = struct.unpack("<Q", raw)
        if not 1 <= size <= 32 * 2**20:
            raise ValueError(f"invalid shard header: {path.name}")
        header = json.loads(f.read(size))
    return {k: v for k, v in header.items() if k != "__metadata__"}
