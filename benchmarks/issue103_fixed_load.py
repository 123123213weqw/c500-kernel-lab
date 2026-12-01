"""Replay the #103 v1 cold-prefix HTTP matrix against a local vLLM instance.

This client does not start, stop, or lock the server. Its companion protocol
specifies the separate GPU isolation, model identity and serving options.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from ipaddress import IPv4Address
import json
from math import ceil
from pathlib import Path
import random
from statistics import median
from time import monotonic
import urllib.request

LENGTHS = (512, 4096)
OUT = 256
COUNT = 120
WARMUP = 32
PAIRS = ((512, 8), (4096, 8), (512, 32), (4096, 32), (512, 1), (4096, 1))
FIXTURE_SHA256 = "11992359eb34adecb0488b059225ecd242853cd3056768e0ef75a9a309df7d1d"
LOCAL_ADDRESS = str(IPv4Address(bytes((127, 0, 0, 1))))
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def save(p, payload):
    q = p.with_suffix(p.suffix + ".part")
    q.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    q.replace(p)


def make_fixture(target):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(target), trust_remote_code=False, local_files_only=True
    )
    out = []
    for n in LENGTHS:
        for index in range(COUNT + WARMUP):
            seed = 103000 + n * 17 + index
            rnd = random.Random(seed)
            nonce = sha256(f"{n}:{index}:i103".encode()).hexdigest()
            msg = [
                f"Benchmark record {nonce}. This is an inventory audit. Read the details and summarize the changes.\n"
            ]
            for j in range(530):
                msg.append(
                    f"Location {rnd.randrange(10, 99)}, aisle {rnd.randrange(1, 100)}, item {j}: "
                    f"count {rnd.randrange(500)}, dispatch batch {rnd.randrange(10000, 99999)}, "
                    f"status {rnd.choice(['ready', 'pending', 'verified', 'outbound', 'inbound'])}.\n"
                )
            ids = tok.encode("".join(msg), add_special_tokens=False)[:n]
            if len(ids) != n:
                raise RuntimeError("fixture shortened")
            out.append(
                {
                    "id": f"c1-p{n}-{index:02d}",
                    "input_tokens": n,
                    "output_tokens": OUT,
                    "warmup": index < WARMUP,
                    "seed": seed,
                    "input_ids": ids,
                }
            )
    if len({tuple(r["input_ids"][:64]) for r in out}) != len(out):
        raise RuntimeError("requests unexpectedly share a first block")
    return out


def request(base, item):
    data = json.dumps(
        {
            "model": "qwen27b-ar",
            "prompt": item["input_ids"],
            "max_tokens": OUT,
            "ignore_eos": True,
            "temperature": 0.0,
            "seed": item["seed"],
            "stream": True,
            "return_token_ids": True,
            "stream_options": {"include_usage": True},
            **({"cache_salt": item["cache_salt"]} if "cache_salt" in item else {}),
        }
    ).encode()
    q = urllib.request.Request(
        base + "/v1/completions",
        data,
        {"Content-Type": "application/json", "X-Request-Id": item["id"]},
    )
    ids = []
    spans = []
    tfirst = tlast = None
    usage = None
    finish = None
    done = False
    echoed = None
    t0 = monotonic()
    with OPENER.open(q, timeout=120) as resp:
        for line in resp:
            now = monotonic()
            if not line.startswith(b"data:"):
                continue
            b = line[5:].strip()
            if b == b"[DONE]":
                done = True
                break
            obj = json.loads(b)
            if "error" in obj:
                raise RuntimeError(f"server error: {obj['error']}")
            if obj.get("usage") is not None:
                usage = obj["usage"]
            for c in obj.get("choices") or ():
                x = c.get("token_ids") or []
                if c.get("prompt_token_ids") is not None:
                    echoed = c["prompt_token_ids"]
                if x:
                    if tfirst is None:
                        tfirst = now
                    if tlast is not None:
                        spans.append(now - tlast)
                    tlast = now
                    ids.extend(x)
                if c.get("finish_reason") is not None:
                    finish = c["finish_reason"]
    end = monotonic()
    if not (done and usage and tfirst is not None and tlast > tfirst):
        raise RuntimeError("incomplete SSE accounting")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if (
        usage["prompt_tokens"] != item["input_tokens"]
        or usage["completion_tokens"] != OUT
        or len(ids) != OUT
        or cached != 0
        or finish != "length"
        or echoed != item["input_ids"]
    ):
        raise RuntimeError(
            f"request {item['id']} not the declared workload "
            f"usage={usage}, ids={len(ids)}, cached={cached}, finish={finish}, exact_prompt_ids={echoed == item['input_ids']}"
        )
    row = {
        k: item[k] for k in ("id", "input_tokens", "output_tokens", "warmup", "seed")
    }
    return {
        **row,
        "status": "ok",
        "prompt_cache_hits": cached,
        "finish_reason": finish,
        "usage": usage,
        "ttft_s": tfirst - t0,
        "decode_s": tlast - tfirst,
        "e2e_s": end - t0,
        "tpot_s": (tlast - tfirst) / (OUT - 1),
        "e2e_with_last_token_s": tlast - t0,
        "output_ids": ids,
        "stream_gap_s": spans,
        "prompt_echoed": True,
    }


def q(a, p):
    return sorted(a)[ceil(p * len(a)) - 1]


def group(base, length, concurrency, rep, work, output_dir):
    eligible = [p for p in work if p["input_tokens"] == length]
    tag = f"r{rep}-p{length}-c{concurrency}"
    warm = [dict(p, cache_salt=f"i103-v1-{tag}-warm") for p in eligible if p["warmup"]][
        : max(concurrency, 2)
    ]
    reqs = [
        dict(p, cache_salt=f"i103-v1-{tag}-measure")
        for p in eligible
        if not p["warmup"]
    ]
    if len(reqs) != COUNT:
        raise ValueError(f"{tag}: fixture does not have {COUNT} measured requests")

    def one(item):
        try:
            return request(base, item)
        except Exception as exc:
            return {
                k: item[k]
                for k in ("id", "input_tokens", "output_tokens", "warmup", "seed")
            } | {
                "status": "failed",
                "failure_type": type(exc).__name__,
                "detail": str(exc),
            }

    print(f"CELL_BEGIN {tag}", flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        warm_rows = list(pool.map(one, warm))
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        start = monotonic()
        rows = list(pool.map(one, reqs))
        wall = monotonic() - start
    valid = [x for x in rows if x["status"] == "ok"]
    faults = [x for x in rows if x["status"] != "ok"]
    g = dict(
        round=rep,
        input_tokens=length,
        output_tokens=256,
        concurrency=concurrency,
        tag=tag,
        wall_s=wall,
        warmup=len(warm_rows),
        warmup_failures=sum(r["status"] != "ok" for r in warm_rows),
        ok=len(valid),
        total=len(rows),
        failures=len(faults),
        sanity_pass=len(valid) == 120 and all(r["status"] == "ok" for r in warm_rows),
    )
    if valid:
        tt = [r["ttft_s"] for r in valid]
        tp = [r["tpot_s"] for r in valid]
        gap = [x for r in valid for x in r["stream_gap_s"]]
        attained = sum(x["ttft_s"] < 5 and x["tpot_s"] < 0.05 for x in valid)
        g.update(
            output_tok_s=len(valid) * 256 / wall,
            decode_tok_s=len(valid) * 255 / sum(r["decode_s"] for r in valid),
            ttft_p50_ms=1000 * median(tt),
            ttft_p99_ms=1000 * q(tt, 0.99),
            tpot_p50_ms=1000 * median(tp),
            tpot_p99_ms=1000 * q(tp, 0.99),
            stream_gap_p99_ms=q(gap, 0.99) * 1000,
            goodput_req_s=attained / wall,
            attained_requests=attained,
        )
        g["both_latency_gates"] = (
            g["sanity_pass"] and g["ttft_p99_ms"] < 5000 and g["tpot_p99_ms"] < 50
        )
    save(
        output_dir / f"{tag}.json",
        {"summary": g, "warmup_rows": warm_rows, "rows": rows},
    )
    print(f"CELL_END {json.dumps(g)}", flush=True)
    return g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--model",
        type=Path,
        help="Local model snapshot used to regenerate the frozen fixture",
    )
    choice.add_argument(
        "--fixture",
        type=Path,
        help="Existing frozen fixture.json with the exact SHA-256",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="Loopback vLLM HTTP port; omit to export only the fixture",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--cell",
        choices=[f"r{r}-p{n}-c{c}" for r in (1, 2, 3) for n, c in PAIRS],
        help="Replay one cell only (not a formal three-round result)",
    )
    args = parser.parse_args()
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("invalid loopback port")
    if args.cell and args.port is None:
        parser.error("--cell requires --port")
    if args.out.exists():
        parser.error("output directory already exists")
    if args.fixture is None:
        fixture = (
            json.dumps(make_fixture(args.model), ensure_ascii=False, indent=2) + "\n"
        ).encode()
    else:
        fixture = args.fixture.read_bytes()
    if sha256(fixture).hexdigest() != FIXTURE_SHA256:
        parser.error(
            "fixture SHA-256 did not match; check model revision/tokenizer or use the frozen fixture"
        )
    args.out.mkdir(mode=0o700, parents=True)
    (args.out / "fixture.json").write_bytes(fixture)
    if args.port is None:
        return 0
    work = json.loads(fixture)
    base = f"http://{LOCAL_ADDRESS}:{args.port}"
    todo = [
        (r, n, c)
        for r in (1, 2, 3)
        for n, c in PAIRS
        if not args.cell or args.cell == f"r{r}-p{n}-c{c}"
    ]
    progress = {
        "fixture_sha256": FIXTURE_SHA256,
        "planned_cells": len(todo),
        "cells": [],
        "status": "running",
    }
    with OPENER.open(base + "/health", timeout=5) as resp:
        if resp.status != 200:
            raise RuntimeError("local server is not ready")
    save(args.out / "progress.json", progress)
    for rep, n, c in todo:
        row = group(base, n, c, rep, work, args.out)
        progress["cells"].append(row)
        save(args.out / "progress.json", progress)
        if row["ok"] == 0:
            break
    complete = len(todo) == len(progress["cells"]) and all(
        r["sanity_pass"] for r in progress["cells"]
    )
    progress["status"] = "completed" if complete else "completed_with_invalid_cells"
    save(args.out / "progress.json", progress)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
