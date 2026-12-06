"""Time one guard check at batch size 1, the way the proxy calls it (GuardScorer.score_one).

    python -m guard.timing --run-dir <runs>/qwen3-1.7b-intent-v1 --out latency/intent.json

The rows are the run's own format (content-only descriptions or intent-aware request-call
pairs) from its data.path, so an intent-aware guard is timed on the request, description
and call it reads. The rules follow baselines/latency_harness.py:

  * every row of --split (default validation) is timed --repeats times (default 2);
  * --warmup rows (default 10, seeded) from the train split run first and are not counted;
  * loading the model and the first call are recorded apart;
  * one check = score_one on one row: building the prompt, tokenizing, the forward pass and
    reading the two label logits back to the CPU, timed with time.perf_counter.

The JSON holds mean / p50 / p95 / p99 / max over all checks and per input-length bin (the
characters of the rendered input). --rows-csv also writes the per-check times (ids and
seconds only, no text). The test split is refused.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Any

from guard import data as guard_data
from guard.formats import build_input
from guard.predict import GuardScorer

BINS = (("lt300", 0, 300), ("300-999", 300, 1000), ("ge1000", 1000, 10**9))


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    k = (len(ordered) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": statistics.mean(values),
            "p50": percentile(values, 50), "p95": percentile(values, 95),
            "p99": percentile(values, 99), "max": max(values)}


def gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Time a guard at batch size 1")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data", help="JSONL (default: the run's data.path)")
    parser.add_argument("--split", default="validation", choices=("train", "validation"))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="summary JSON")
    parser.add_argument("--rows-csv", help="per-check times (id, rep, chars, seconds)")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    scorer = GuardScorer(args.run_dir, batch_size=1)
    load_s = time.perf_counter() - started
    fmt = scorer.cfg.data.format
    rows = guard_data.load_rows(args.data or scorer.cfg.data.path)
    measured = guard_data.select(rows, args.split, fmt)
    warm = guard_data.select(rows, "train", fmt) if args.split != "train" else measured
    warm = sorted(warm, key=lambda r: r.id)
    random.Random(args.seed).shuffle(warm)
    warm = warm[: args.warmup]

    first_call_s = None
    for i, row in enumerate(warm):
        t0 = time.perf_counter()
        scorer.score_one(row)
        if i == 0:
            first_call_s = time.perf_counter() - t0

    chars = {r.id: len(build_input(r, fmt)) for r in measured}
    times: list[dict[str, Any]] = []
    for rep in range(args.repeats):
        for row in measured:
            t0 = time.perf_counter()
            scorer.score_one(row)  # returns a Python float: the GPU work has finished
            times.append({"id": row.id, "rep": rep, "chars": chars[row.id],
                          "latency_s": time.perf_counter() - t0})
        print(f"pass {rep + 1}/{args.repeats}: {len(measured)} rows", flush=True)

    values = [t["latency_s"] for t in times]
    summary = {
        "run": Path(args.run_dir).name, "format": fmt, "model": scorer.cfg.model.name,
        "split": args.split, "rows": len(measured), "repeats": args.repeats,
        "warmup": len(warm), "batch_size": 1, "gpu": gpu_name(),
        "python": platform.python_version(), "load_s": load_s, "first_call_s": first_call_s,
        "overall": stats(values),
        "by_chars": {name: stats([t["latency_s"] for t in times if lo <= t["chars"] < hi])
                     for name, lo, hi in BINS},
        "mean_chars": statistics.mean(chars.values()) if chars else 0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.rows_csv:
        with open(args.rows_csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "rep", "chars", "latency_s"])
            writer.writeheader()
            writer.writerows(times)
    o = summary["overall"]
    print(f"{summary['run']} on {summary['gpu']}: p50 {o['p50']:.3f} s, p95 {o['p95']:.3f} s "
          f"over {o['n']} checks (load {load_s:.1f} s)")


if __name__ == "__main__":
    main()
