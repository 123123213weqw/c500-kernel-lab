import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimental" / "vllm_metax_serving"))
from c500_projection_contract import METADATA, REVISION, quantization_config
from w8a8_projection_overlay_build import prepare_view
from w8a8_projection_overlay import (MANIFEST, delta_quant_config, inspect,
                                     replaced_weights, scale_name, selected)


class FakeShard:
    def get_tensor(self, name):
        return "delta:" + name


class TestProjectionOverlay(unittest.TestCase):
    def test_scope_and_fused_aliases(self):
        groups = {"gdn": [0], "attention": [3]}
        self.assertEqual(len(selected(groups)), 7)
        baseline = quantization_config(list(range(64)))
        modified = delta_quant_config(baseline, groups)
        self.assertEqual(set(baseline["config_groups"]), {"target_mlp_w8a8"})
        gdn, att = (re.compile(modified["config_groups"]["target_" + group + "_w8a8"]
                               ["targets"][0].removeprefix("re:")) for group in groups)
        for branch in ("in_proj_qkvz", "in_proj_qkv", "in_proj_z", "out_proj"):
            self.assertTrue(gdn.fullmatch(f"language_model.model.layers.0.linear_attn.{branch}"))
        for wrong in ("language_model.model.layers.0.linear_attn.in_proj_ba",
                      "language_model.model.layers.4.linear_attn.in_proj_qkvz",
                      "mtp.model.layers.0.linear_attn.in_proj_qkvz",
                      "visual.model.layers.0.linear_attn.in_proj_qkvz"):
            self.assertIsNone(gdn.fullmatch(wrong))
        self.assertTrue(att.fullmatch("model.layers.3.self_attn.qkv_proj"))
        with self.assertRaises(ValueError):
            selected({"attention": [0]})
        with self.assertRaises(ValueError):
            selected({"gdn": [0, 0]})

    def test_no_duplicate_or_silent_omission_of_tensor(self):
        model = [("b.weight", "still BF16"), ("a.weight", "replaced"),
                 ("c.weight", "identical")]
        overlay = {"a.weight": "source"}
        tensors = {"source": FakeShard()}
        self.assertEqual(list(replaced_weights(model, overlay, tensors)),
                         [model[0], ("a.weight", "delta:a.weight"),
                          ("a.weight_scale", "delta:a.weight_scale"), model[2]])
        for broken in (model[:1], model + model):
            with self.subTest(length=len(broken)), self.assertRaises(ValueError):
                list(replaced_weights(broken, overlay, tensors))

    def test_gdn_subgroup_never_selects_half_of_a_fused_projection(self):
        layers = {"gdn": [0], "attention": [3]}
        checkpoint = selected(layers, {"gdn": ["out"]})
        self.assertEqual(len(checkpoint), 5)
        self.assertIn("model.language_model.layers.0.linear_attn.out_proj.weight", checkpoint)
        qkvz = selected(layers, {"gdn": ["qkvz"]})
        self.assertEqual(len(qkvz), 6)
        self.assertIn("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", qkvz)
        self.assertIn("model.language_model.layers.0.linear_attn.in_proj_z.weight", qkvz)
        conf = delta_quant_config(quantization_config(list(range(64))), layers, {"gdn": ["out"]})
        gdn = re.compile(conf["config_groups"]["target_gdn_w8a8"]["targets"][0][3:])
        self.assertTrue(gdn.fullmatch("language_model.model.layers.0.linear_attn.out_proj"))
        self.assertFalse(gdn.fullmatch("language_model.model.layers.0.linear_attn.in_proj_qkvz"))
        with self.assertRaises(ValueError):
            selected(layers, {"gdn": ["in_proj_z"]})

    def test_inspect_refuses_bad_scale_dtype(self):
        from hashlib import sha256

        with tempfile.TemporaryDirectory() as path:
            model = Path(path)
            base_data = b"test-base-index"
            (model / "model.safetensors.index.json").write_bytes(base_data)
            groups = {"gdn": [0]}
            q = delta_quant_config(quantization_config(list(range(64))), groups)
            (model / "config.json").write_text(json.dumps({"quantization_config": q}))
            (model / "overlay").mkdir()
            file = "model-00001-of-00018.safetensors"
            name = model / "overlay" / file
            known = selected(groups)
            (model / MANIFEST).write_text(json.dumps({
                "version": 1, "base_revision": REVISION, "layers": groups,
                "base_index_sha256": sha256(base_data).hexdigest(),
                "weights": {key: file for key in known},
            }))
            header = {}
            pos = 0
            for k, (rows, cols) in known.items():
                header[k] = {"dtype": "I8", "shape": [rows, cols],
                             "data_offsets": [pos, pos + rows * cols]}
                pos += rows * cols
                s = scale_name(k)
                header[s] = {"dtype": "F32", "shape": [rows, 1],
                             "data_offsets": [pos, pos + rows * 4]}
                pos += rows * 4

            def write_header():
                data = json.dumps(header).encode()
                name.write_bytes(struct.pack("<Q", len(data)) + data)

            write_header()
            self.assertEqual(inspect(model)["layers"], groups)
            header[s]["dtype"] = "BF16"
            write_header()
            with self.assertRaisesRegex(ValueError, "dtype"):
                inspect(model)

    def test_view_is_zero_copy_and_closed_to_ordinary_loader(self):
        from hashlib import sha256

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent, child = root / "materialized", root / "view"
            (parent / "overlay").mkdir(parents=True)
            for name in (*METADATA, "C500_EXPERIMENT.json"):
                (parent / name).write_text("{}")
            index = b"sealed-base-index"
            (parent / "model.safetensors.index.json").write_bytes(index)
            groups = {"gdn": [0], "attention": [3]}
            (parent / "config.json").write_text(json.dumps({
                "quantization_config": delta_quant_config(quantization_config(list(range(64))), groups),
            }))
            weight_names = selected(groups)
            name = "model-00001-of-00018.safetensors"
            marker = {"version": 1, "base_revision": REVISION, "layers": groups,
                      "base_index_sha256": sha256(index).hexdigest(),
                      "weights": {k: name for k in weight_names}}
            path = parent / MANIFEST
            path.write_text(json.dumps(marker))
            header = {}
            pos = 0
            for weight, (n, k) in weight_names.items():
                for key, dtype, shape, size in (
                    (weight, "I8", [n,k], n*k), (scale_name(weight), "F32", [n,1], n*4),
                ):
                    header[key] = {"dtype":dtype, "shape":shape, "data_offsets":[pos,pos+size]}
                    pos += size
            packed = json.dumps(header).encode()
            physical = parent / "overlay" / name
            physical.write_bytes(struct.pack("<Q",len(packed)) + packed)
            prepare_view(parent, child, {"gdn": [0]})
            self.assertEqual(inspect(child)["payload_bytes"], 0)
            self.assertEqual(len(inspect(child)["weights"]), 3)
            self.assertEqual((child / "overlay" / name).stat().st_ino, physical.stat().st_ino)
            self.assertFalse(list(child.glob("*.safetensors")))
            unsafe = child / name
            unsafe.touch()
            with self.assertRaisesRegex(ValueError, "ordinary"):
                inspect(child)
            unsafe.unlink()
            path.write_text(json.dumps(marker) + "\n")
            with self.assertRaisesRegex(ValueError, "manifest digest"):
                inspect(child)
