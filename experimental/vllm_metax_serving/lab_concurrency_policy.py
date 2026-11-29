"""Emit matched C500 serving presets; no monkey patches or private config access."""

import argparse
from dataclasses import dataclass
import json


BUCKETS = (1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64)
P1_BLOCK_TOKENS = 832


@dataclass(frozen=True)
class ConcurrencyPolicy:
    slots: int
    budget: int
    wave: bool

    def __post_init__(self):
        if type(self.slots) is not int or self.slots not in (16, 32, 64):
            raise ValueError("only explicit trial slot caps are supported")
        if type(self.budget) is not int or self.budget not in (0, 2, 4, 8):
            raise ValueError("only registered fixed draft budgets are supported")
        if type(self.wave) is not bool:
            raise ValueError("wave must be an explicit boolean")
        if self.wave and (self.budget not in (0, 8)
                          or self.slots * (self.budget + 1) >= 256):
            raise ValueError("unqualified prefill wave / draft combination")

    @property
    def graph(self):
        return {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [
                    n * (self.budget + 1) for n in BUCKETS if n <= self.slots
                ]}

    @property
    def speculation(self):
        if not self.budget:
            return None
        return {"method": "qwen3_5_mtp", "num_speculative_tokens": self.budget}

    @property
    def align_state_page_bound(self):
        # Pinned vLLM MambaSpec align maximum. Not measured KV occupancy or a
        # model-wide capacity prediction; attention and allocator/padding matter.
        return 2 + self.budget


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--wave", action="store_true")
    p.add_argument("--field", choices=("graph", "speculation"), required=True)
    args = p.parse_args()
    policy = ConcurrencyPolicy(args.slots, args.budget, args.wave)
    print(json.dumps(getattr(policy, args.field), separators=(",", ":")))


if __name__ == "__main__":
    main()
