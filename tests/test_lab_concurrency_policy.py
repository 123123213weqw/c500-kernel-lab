from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1] / "experimental" / "vllm_metax_serving"
sys.path.insert(0, str(HERE))
from lab_concurrency_policy import ConcurrencyPolicy


class LabConcurrencyPolicy(unittest.TestCase):
    def test_matched_bucket_mapping_and_fixed_state_bound(self):
        ar = ConcurrencyPolicy(64, 0, True)
        short = ConcurrencyPolicy(64, 2, False)
        self.assertIsNone(ar.speculation)
        self.assertEqual(short.speculation["num_speculative_tokens"], 2)
        self.assertEqual([3 * n for n in ar.graph["cudagraph_capture_sizes"]],
                         short.graph["cudagraph_capture_sizes"])
        self.assertEqual((ar.align_state_page_bound, short.align_state_page_bound,
                          ConcurrencyPolicy(32, 8, False).align_state_page_bound),
                         (2, 4, 10))

    def test_never_relax_wave_guards(self):
        self.assertEqual(ConcurrencyPolicy(16, 8, True).graph["cudagraph_capture_sizes"][-1], 144)
        for slots, draft in ((32, 8), (64, 8), (32, 2), (32, 4)):
            with self.assertRaisesRegex(ValueError, "unqualified"):
                ConcurrencyPolicy(slots, draft, True)
