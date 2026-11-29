import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimental" / "vllm_metax_serving"))
from c500_gemma_prefill import decode_budget_eligible, select_target_names, shape_eligible


class TestGemmaPrefill(unittest.TestCase):
    def test_prefix_sites_exclude_non_target_norms(self):
        inventory = [(f"language_model.model.layers.{i}.{site}", object())
                     for i in range(64)
                     for site in ("input_layernorm", "post_attention_layernorm")]
        extras = [("mtp.layers.0.input_layernorm", object()), ("language_model.model.norm", object())]
        self.assertEqual(len(select_target_names(inventory + extras)), 128)
        with self.assertRaises(RuntimeError):
            select_target_names(inventory[1:] + extras)

    def test_shape_gate_excludes_all_pinned_decode_buckets(self):
        self.assertFalse(shape_eligible((144, 5120), 144))
        self.assertFalse(shape_eligible((255, 5120), 144))
        self.assertTrue(shape_eligible((256, 5120), 144))
        self.assertTrue(shape_eligible((4096, 5120), 144))
        self.assertFalse(shape_eligible((4097, 5120), 144))
        self.assertFalse(shape_eligible((256, 5120), 256))
        self.assertFalse(shape_eligible((256, 128), 144))
        self.assertFalse(shape_eligible((5120,), 144))

    def test_experimental_k9_keeps_the_decode_graph_out_of_the_wave_route(self):
        self.assertTrue(decode_budget_eligible("wave", 9, 16))
        self.assertFalse(shape_eligible((160, 5120), 160))
        self.assertFalse(decode_budget_eligible("wave", 9, 26))
        self.assertFalse(decode_budget_eligible("exact", 9, 16))
        self.assertFalse(decode_budget_eligible("wave", 10, 16))

    def test_experimental_ar_is_wave_only_and_cannot_touch_decode_graph_rows(self):
        self.assertTrue(decode_budget_eligible("wave", 0, 16))
        self.assertFalse(shape_eligible((16, 5120), 16))
        self.assertFalse(decode_budget_eligible("exact", 0, 16))
        self.assertFalse(decode_budget_eligible("wave", 0, 256))
