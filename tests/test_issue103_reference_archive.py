from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import unittest


ROOT = (Path(__file__).resolve().parents[1] / "results" / "reference"
        / "issue103-c500-qwen38-bf16-ar-v1")


def table(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class ReferenceArchiveContract(unittest.TestCase):
    def test_sha256_and_coverage(self):
        files = {}
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split()
            files[name] = digest
        self.assertEqual(set(files), {"reference.json", "cells.csv", "request-token-digests.csv"})
        for name, digest in files.items():
            self.assertEqual(sha256((ROOT / name).read_bytes()).hexdigest(), digest)

        summary = json.loads((ROOT / "reference.json").read_bytes())
        cells, requests = table("cells.csv"), table("request-token-digests.csv")
        shapes = {(str(n), str(c), str(r)) for n in (512, 4096) for c in (1, 8, 32) for r in (1, 2, 3)}
        self.assertEqual(len(cells), 18)
        self.assertEqual({(r["input_tokens"], r["concurrency"], r["round"]) for r in cells}, shapes)
        self.assertEqual(len(requests), summary["measured_requests"])
        self.assertEqual(len({(x["cell"], x["request_id"]) for x in requests}), 2160)
        self.assertEqual(sum(int(r["ok"]) for r in cells), 2160)
        self.assertEqual(summary["measured_output_tokens"], 2160 * 256)

    def test_published_medians_and_triplicate_output_reproducibility(self):
        summary = json.loads((ROOT / "reference.json").read_bytes())
        cells = {r["cell"]: r for r in table("cells.csv")}
        by_cell = defaultdict(list)
        for row in table("request-token-digests.csv"):
            by_cell[row["cell"]].append(row)
        self.assertEqual(set(by_cell), set(cells))
        for group in summary["groups"]:
            tags = group["round_tags"]
            self.assertEqual(len(set(tags)), 3)
            for k, value in group["medians"].items():
                self.assertAlmostEqual(median(float(cells[t][k]) for t in tags), value)
            by_request = defaultdict(set)
            for t in tags:
                self.assertEqual(len(by_cell[t]), 120)
                for row in by_cell[t]:
                    identity = row["request_id"], row["seed"], row["input_sha256"]
                    by_request[identity].add(row["output_sha256"])
            self.assertEqual(len(by_request), 120)
            counts = group["exact_sequence_unique_value_counts_across_repeats"]
            self.assertEqual(sum(len(x) == 1 for x in by_request.values()), counts.get("1", 0))


if __name__ == "__main__":
    unittest.main()
