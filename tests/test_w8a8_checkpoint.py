import importlib.util
from pathlib import Path
import re
import sys
import unittest


FILE = (
    Path(__file__).resolve().parents[1]
    / "experimental" / "vllm_metax_serving" / "w8a8_checkpoint.py"
)
sys.path.insert(0, str(FILE.parent))
SPEC = importlib.util.spec_from_file_location("w8a8_checkpoint", FILE)
candidate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(candidate)


class W8A8CheckpointTest(unittest.TestCase):
    def test_layer_list(self):
        self.assertEqual(candidate.layer_set("24,0"), [0, 24])
        self.assertEqual(candidate.layer_set("all"), list(range(64)))
        for invalid in ("64", "-1", "1,1", ""):
            with self.assertRaises(ValueError):
                candidate.layer_set(invalid)

    def test_only_target_layer_and_never_draft(self):
        scheme = candidate.quantization_config([0, 24])["config_groups"]["target_mlp_w8a8"]
        selector = re.compile(scheme["targets"][0].removeprefix("re:"))
        for name in ("language_model.model.layers.0.mlp.gate_up_proj",
                     "model.language_model.layers.24.mlp.down_proj",
                     "model.layers.0.mlp.up_proj"):
            self.assertIsNotNone(selector.search(name))
        for name in ("mtp.layers.0.mlp.gate_up_proj",
                     "model.language_model.layers.1.mlp.down_proj",
                     "language_model.model.layers.24.self_attn.o_proj",
                     "model.layers.0.mlp.gate_up_proj.other",
                     "visual.layers.0.mlp.gate_up_proj"):
            self.assertIsNone(selector.search(name))
        self.assertEqual(scheme["weights"]["strategy"], "channel")
        self.assertEqual(scheme["input_activations"]["strategy"], "token")
        self.assertTrue(scheme["input_activations"]["dynamic"])

    def test_index_selection_and_rejection(self):
        shard = "model-00001-of-00002.safetensors"
        weights = {f"model.language_model.layers.0.mlp.{part}.weight": shard
                   for part in candidate.SHAPES}
        weights["mtp.layers.0.mlp.gate_proj.weight"] = shard
        self.assertEqual(len(candidate.select_weights(weights, [0])), 3)
        with self.assertRaises(ValueError):
            candidate.select_weights(weights, [24])
        with self.assertRaises(ValueError):
            candidate.select_weights({**weights, "visual.other": "../other"}, [0])
        with self.assertRaises(ValueError):
            candidate.select_weights(
                {**weights, "model.language_model.layers.0.mlp.gate_proj.weight_scale": shard}, [0]
            )


if __name__ == "__main__":
    unittest.main()
