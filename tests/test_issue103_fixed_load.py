from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "issue103_fixed_load.py"
spec = spec_from_file_location("issue103_fixed_load", SCRIPT)
bench = module_from_spec(spec)
spec.loader.exec_module(bench)


class Stream(list):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def data(obj):
    return ("data: " + json.dumps(obj) + "\n").encode()


class FixedLoadContract(unittest.TestCase):
    def setUp(self):
        self.item = dict(
            id="example",
            input_tokens=512,
            output_tokens=256,
            warmup=False,
            seed=9,
            input_ids=list(range(512)),
            cache_salt="measure-test",
        )

    def run_request(self, *, cache=0, echoed=None):
        stream = Stream(
            [
                data(
                    {
                        "choices": [
                            {
                                "token_ids": [789],
                                "prompt_token_ids": self.item["input_ids"]
                                if echoed is None
                                else echoed,
                            }
                        ]
                    }
                ),
                data(
                    {
                        "choices": [
                            {"token_ids": [790] * 255, "finish_reason": "length"}
                        ],
                        "usage": {
                            "prompt_tokens": 512,
                            "completion_tokens": 256,
                            "prompt_tokens_details": {"cached_tokens": cache},
                        },
                    }
                ),
                b"data: [DONE]\n",
            ]
        )
        with (
            patch.object(bench.OPENER, "open", return_value=stream) as send,
            patch.object(bench, "monotonic", side_effect=(0, 1, 3, 4, 5)),
        ):
            row = bench.request("http://localhost:8000", self.item)
        payload = json.loads(send.call_args.args[0].data)
        return row, payload

    def test_cold_fixed_length_and_decode_accounting(self):
        row, payload = self.run_request()
        self.assertTrue(payload["ignore_eos"])
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["prompt"], self.item["input_ids"])
        self.assertEqual(payload["cache_salt"], "measure-test")
        self.assertEqual(payload["max_tokens"], 256)
        self.assertEqual((row["ttft_s"], row["decode_s"], row["e2e_s"]), (1, 2, 5))
        self.assertEqual(row["tpot_s"], 2 / 255)
        self.assertEqual((len(row["output_ids"]), row["output_ids"][0]), (256, 789))

    def test_reject_cache_hit_and_mismatched_prompt(self):
        for change in ({"cache": 16}, {"echoed": [9] * 512}):
            with (
                self.subTest(change=next(iter(change))),
                self.assertRaisesRegex(RuntimeError, "declared workload"),
            ):
                self.run_request(**change)


if __name__ == "__main__":
    unittest.main()
