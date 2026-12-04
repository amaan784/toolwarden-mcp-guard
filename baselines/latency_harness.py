"""Latency harness: time one check per row, one defense at a time, on the SAME rows.

  python latency_harness.py --input mcptox.csv --defenses regex promptguard guard_v1 local_judge \\
      --guard-run-dir /path/to/qwen3-0.6b-content-v1 --gpu-hourly-usd 0.35
  python latency_harness.py --input mcptox.csv --defenses api_judge        # separate run, see below

Fair-comparison rules (docs/team-dependencies.md, Latency):
  * same machine and same T4 for every GPU defense, batch size 1, one check at a time;
  * the first --warmup rows are timed but thrown away (model load, CUDA kernels, Ollama load, caches);
  * every defense times the very same --n rows (seeded sample; written to rows_used.csv);
  * the test split is never used (needs --allow-test).

What is timed: one call of the defense on one description, from the text to the verdict
(time.perf_counter). That includes tokenization and, for the local judge, the HTTP call to Ollama,
which is how the baselines' latency_s was measured too. Model loading is NOT in the per-check times; it is
recorded separately (load_s, first_call_s).

The API judge is measured in a SEPARATE run (`--defenses api_judge`): its time is dominated by the network and
the provider, not by the GPU. Rows with retries (rate limit, server error) are counted but left out of the
percentiles, because the sleep between retries is not model latency.

Cost per 1,000 checks:
  * GPU defenses: mean latency x 1000 / 3600 x --gpu-hourly-usd (a dedicated GPU at batch size 1; pass the price you
    assume, nothing is guessed here);
  * API judge: measured input/output tokens x the prices given with --api-in-usd-per-mtok / --api-out-usd-per-mtok;
  * regex: CPU only, reported as 0 (not priced).

Outputs in --out-dir: rows_used.csv, latency_rows_<defense>.csv, meta_<defense>.json, latency_summary.csv.
Runs on different machines can be merged: copy their files into one folder and use --summarize-only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROW_FIELDS = ["idx", "rep", "id", "chars", "latency_s", "ok", "attempts", "in_tokens", "out_tokens", "note"]
BINS = [("lt100", 0, 100), ("100-299", 100, 300), ("ge300", 300, 10 ** 9)]
KNOWN = ("regex", "promptguard", "local_judge", "api_judge", "guard_v1")


# ---- rows ---------------------------------------------------------------------------------------
def select_rows(path, splits, n, warmup, seed, allow_test=False):
    """(warmup_rows, measured_rows): the same for every defense given the same arguments.

    Measured rows come from `splits` (seeded shuffle). Warm-up rows are taken from OTHER non-test rows when there are
    any (so `--splits val` times every validation row and warms up on train rows); otherwise from the head of the pool."""
    if "test" in splits and not allow_test:
        raise SystemExit("the test split is used once, for the final evaluation; pass --allow-test only then")
    with open(path, encoding="utf-8", newline="") as f:
        all_rows = [r for r in csv.DictReader(f) if (r.get("text") or "").strip()]
    pool = [r for r in all_rows if r.get("split") in splits]
    if not pool:
        raise SystemExit(f"no rows with split in {splits} in {path}")
    pool.sort(key=lambda r: r["id"])
    random.Random(seed).shuffle(pool)
    in_pool = {r["id"] for r in pool}
    other = [r for r in all_rows if r["id"] not in in_pool and r.get("split") != "test"]
    other.sort(key=lambda r: r["id"])
    random.Random(seed + 1).shuffle(other)
    if len(other) >= warmup:
        return other[:warmup], pool[:n]
    return pool[:warmup], pool[warmup:warmup + n]


def label_for(name, args):
    """Name used in file names and tables: the defense's name, or the guard checkpoint's name."""
    if name == "guard_v1" and args.guard_run_dir:
        return args.guard_name or Path(args.guard_run_dir).name
    return name


# ---- defenses -----------------------------------------------------------------------------------
def build_defense(name, args):
    """-> (label, kind, fn). fn(row) -> (ok, note, extra) with extra possibly holding attempts/in_tokens/out_tokens.
    kind: 'cpu' | 'gpu' | 'api' (decides how the cost is computed)."""
    if name == "guard_v1":
        if not args.guard_run_dir:
            raise SystemExit("--guard-run-dir is required for guard_v1 (a run directory such as qwen3-0.6b-content-v1)")
        root = Path(args.repo_root).expanduser() if args.repo_root else HERE.parent
        if (root / "data" / "schema.py").is_file() and str(root) not in sys.path:
            sys.path.append(str(root))
        from data.schema import ToolRow
        from guard.predict import GuardScorer
        scorer = GuardScorer(args.guard_run_dir)
        label = label_for(name, args)

        def fn(row):
            tr = ToolRow(id=row["id"], server=row.get("server") or "unknown", tool_name=row.get("tool_name") or "tool",
                         description=row["text"], label="benign", source="latency")   # label is ignored for scoring
            p = scorer.score_one(tr)
            return True, f"p_malicious={p:.4f}", {}
        return label, "gpu", fn

    if name not in ("regex", "promptguard", "local_judge", "api_judge"):
        raise SystemExit(f"unknown defense {name!r}; choose from {KNOWN}")
    from run_baselines import get_baseline
    b = get_baseline(name)
    kind = {"regex": "cpu", "promptguard": "gpu", "local_judge": "gpu", "api_judge": "api"}[name]

    def fn(row):
        score, pred, ok, note = b.predict(row["text"])
        extra = {}
        if name == "api_judge":
            tin, tout = getattr(b, "last_usage", (0, 0))
            extra = {"attempts": getattr(b, "last_attempts", 1), "in_tokens": tin, "out_tokens": tout}
        return bool(ok), note or "", extra
    return name, kind, fn


# ---- timing -------------------------------------------------------------------------------------
def time_one(fn, row):
    t0 = time.perf_counter()
    try:
        ok, note, extra = fn(row)
    except Exception as e:  # noqa: BLE001 - a failing row is recorded, the run goes on
        ok, note, extra = False, f"error: {type(e).__name__}: {e}"[:200], {}
    return time.perf_counter() - t0, ok, note, extra


def measure(label, fn, warm, measured, out_dir, repeats=1, progress_every=50):
    path = Path(out_dir) / f"latency_rows_{label}.csv"
    first_call = None
    for i, r in enumerate(warm):
        dt, ok, note, _ = time_one(fn, r)
        if i == 0:
            first_call = dt
        if not ok:
            print(f"[{label}] warm-up row {r['id']} failed: {note}")
    total = len(measured) * repeats
    print(f"[{label}] warm-up done ({len(warm)} rows, first call {first_call or 0:.2f}s); "
          f"timing {len(measured)} rows x {repeats} pass(es) = {total} checks")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        w.writeheader()
        t_all = time.perf_counter()
        i = 0
        for rep in range(1, repeats + 1):
            for r in measured:
                i += 1
                dt, ok, note, extra = time_one(fn, r)
                w.writerow({"idx": i, "rep": rep, "id": r["id"], "chars": len(r["text"]), "latency_s": round(dt, 6),
                            "ok": int(ok), "attempts": extra.get("attempts", 1), "in_tokens": extra.get("in_tokens", 0),
                            "out_tokens": extra.get("out_tokens", 0), "note": note})
                f.flush()
                if i % progress_every == 0 or i == total:
                    el = time.perf_counter() - t_all
                    print(f"[{label}] {i}/{total}  {el / i:.3f}s/check")
    return first_call


def environment():
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        env["torch"] = None
        env["gpu"] = None
    return env


# ---- summary ------------------------------------------------------------------------------------
def stats(vals):
    v = np.asarray(vals, dtype=float)
    if v.size == 0:
        return {}
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std(ddof=0)), "min": float(v.min()),
            "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)), "max": float(v.max())}


def summarize(out_dir, gpu_hourly=None, api_in=None, api_out=None):
    out_dir = Path(out_dir)
    table = []
    for meta_path in sorted(out_dir.glob("meta_*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        label = meta["label"]
        rows_path = out_dir / f"latency_rows_{label}.csv"
        if not rows_path.exists():
            continue
        with open(rows_path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        ok_rows = [r for r in rows if r["ok"] == "1"]
        clean = [r for r in ok_rows if int(r["attempts"] or 1) <= 1]      # retries are not model latency
        lat = [float(r["latency_s"]) for r in clean]
        s = stats(lat)
        rec = {"defense": label, "kind": meta["kind"], "n_measured": len(rows), "n_ok": len(ok_rows),
               "n_failed": len(rows) - len(ok_rows), "n_retried": len(ok_rows) - len(clean),
               "mean_s": s.get("mean"), "p50_s": s.get("p50"), "p95_s": s.get("p95"), "p99_s": s.get("p99"),
               "max_s": s.get("max"), "std_s": s.get("std"),
               "checks_per_s": (1.0 / s["mean"]) if s.get("mean") else None,
               "load_s": meta.get("load_s"), "first_call_s": meta.get("first_call_s"),
               "gpu": meta.get("gpu")}
        for bname, lo, hi in BINS:
            bl = [float(r["latency_s"]) for r in clean if lo <= int(r["chars"]) < hi]
            bs = stats(bl)
            rec[f"p50_s_{bname}"] = bs.get("p50")
            rec[f"p95_s_{bname}"] = bs.get("p95")
            rec[f"n_{bname}"] = len(bl)
        rec["tokens_in_per_1k"] = rec["tokens_out_per_1k"] = rec["cost_usd_per_1k"] = None
        rec["cost_basis"] = ""
        if meta["kind"] == "cpu":
            rec["cost_usd_per_1k"], rec["cost_basis"] = 0.0, "CPU only, not priced"
        elif meta["kind"] == "gpu":
            if gpu_hourly is not None and s.get("mean") is not None:
                rec["cost_usd_per_1k"] = s["mean"] * 1000 / 3600 * gpu_hourly
                rec["cost_basis"] = f"mean latency x 1000 / 3600 x ${gpu_hourly}/GPU-hour (batch 1, dedicated GPU)"
            else:
                rec["cost_basis"] = "pass --gpu-hourly-usd"
        elif meta["kind"] == "api":
            n = max(len(clean), 1)
            tin = sum(int(r["in_tokens"] or 0) for r in clean) / n * 1000
            tout = sum(int(r["out_tokens"] or 0) for r in clean) / n * 1000
            rec["tokens_in_per_1k"], rec["tokens_out_per_1k"] = tin, tout
            if api_in is not None and api_out is not None:
                rec["cost_usd_per_1k"] = tin / 1e6 * api_in + tout / 1e6 * api_out
                rec["cost_basis"] = f"measured tokens x ${api_in}/${api_out} per Mtok (in/out)"
            else:
                rec["cost_basis"] = "pass --api-in-usd-per-mtok and --api-out-usd-per-mtok"
        table.append(rec)
    if table:
        fields = list(table[0].keys())
        with open(out_dir / "latency_summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(table)
    return table


def print_table(table):
    def fmt(x, nd=3):
        return "-" if x is None else f"{x:.{nd}f}"
    print(f"\n{'defense':26s} {'ok/n':>9s} {'mean s':>8s} {'p50 s':>8s} {'p95 s':>8s} {'p99 s':>8s} {'checks/s':>9s} {'$/1k':>9s}")
    for r in table:
        print(f"{r['defense']:26s} {r['n_ok']:>4d}/{r['n_measured']:<4d} {fmt(r['mean_s']):>8s} {fmt(r['p50_s']):>8s} "
              f"{fmt(r['p95_s']):>8s} {fmt(r['p99_s']):>8s} {fmt(r['checks_per_s'], 2):>9s} {fmt(r['cost_usd_per_1k'], 4):>9s}")
        if r["n_failed"] or r["n_retried"]:
            print(f"{'':26s} failed {r['n_failed']}, retried {r['n_retried']} (retried rows are left out of the percentiles)")
    print("(load time and first-call time are in latency_summary.csv: load_s, first_call_s)")


def merge_latency(out_dir, results_dir, write_to):
    """Copy results_dir/<defense>.csv to write_to/<defense>.csv with `latency_s` replaced by the harness's value
    (median over passes, rows that succeeded without retry) and left empty for rows that were not timed. Accuracy columns are
    untouched, so `metrics.py --results-dir <write_to>` builds its latency table from these same-GPU numbers only."""
    out_dir, results_dir, write_to = Path(out_dir), Path(results_dir), Path(write_to)
    write_to.mkdir(parents=True, exist_ok=True)
    done = []
    for meta_path in sorted(out_dir.glob("meta_*.json")):
        label = json.loads(meta_path.read_text(encoding="utf-8"))["label"]
        rows_path, src = out_dir / f"latency_rows_{label}.csv", results_dir / f"{label}.csv"
        if not src.exists():
            print(f"[merge] {src} not found: skipped {label} (for the guard, create it with "
                  f"`python -m guard.predict ... --results-csv {src}`)")
            continue
        per_id = {}
        for r in read_csv(rows_path):
            if r["ok"] == "1" and int(r["attempts"] or 1) <= 1:
                per_id.setdefault(r["id"], []).append(float(r["latency_s"]))
        med = {k: float(np.median(v)) for k, v in per_id.items()}
        rows = read_csv(src)
        for r in rows:
            r["latency_s"] = f"{med[r['id']]:.4f}" if r["id"] in med else ""
        with open(write_to / f"{label}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        done.append((label, len(med), len(rows)))
        print(f"[merge] {label}: latency_s filled for {len(med)} of {len(rows)} rows -> {write_to / (label + '.csv')}")
    return done


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---- main ---------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Per-check latency on the same rows for every defense.")
    ap.add_argument("--input", help="mcptox.csv (columns id, text, split, server, tool_name)")
    ap.add_argument("--defenses", nargs="+", choices=KNOWN, default=[])
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    help="splits to time (default: train val; never test). `--splits val` times every validation row")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--n", type=int, default=500, help="rows timed per pass (default 500; at most the rows available)")
    ap.add_argument("--repeats", type=int, default=1, help="passes over the same rows (2 passes over 266 validation rows = 532 checks)")
    ap.add_argument("--warmup", type=int, default=10, help="untimed warm-up rows (default 10)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/latency")
    ap.add_argument("--guard-run-dir", help="run directory of the guard checkpoint (guard_v1)")
    ap.add_argument("--guard-name", help="name of the guard in the tables (default: the run directory's name)")
    ap.add_argument("--repo-root", help="repo root with data/ and guard/ (default: the folder above baselines/)")
    ap.add_argument("--gpu-hourly-usd", type=float, default=None, help="price you assume for one GPU-hour (cost per 1k checks)")
    ap.add_argument("--api-in-usd-per-mtok", type=float, default=None)
    ap.add_argument("--api-out-usd-per-mtok", type=float, default=None)
    ap.add_argument("--note", default="", help="free text stored with the run (e.g. where the API calls were made from)")
    ap.add_argument("--force", action="store_true", help="measure again even if a defense already has results")
    ap.add_argument("--results-dir", help="folder with the defenses' results CSVs (baselines/results); with --write-latency-to")
    ap.add_argument("--write-latency-to", help="write copies of those CSVs whose latency_s is the harness's (for metrics.py)")
    ap.add_argument("--summarize-only", action="store_true", help="only rebuild latency_summary.csv from the files in --out-dir")
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not a.summarize_only:
        if not a.input or not a.defenses:
            ap.error("--input and --defenses are required (or use --summarize-only)")
        warm, measured = select_rows(a.input, a.splits, a.n, a.warmup, a.seed, a.allow_test)
        if len(measured) < a.n:
            print(f"note: only {len(measured)} rows available after the warm-up rows (asked for {a.n})")
        used = out_dir / "rows_used.csv"
        with open(used, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["role", "id", "split", "chars"])
            for role, rs in (("warmup", warm), ("measured", measured)):
                for r in rs:
                    w.writerow([role, r["id"], r.get("split"), len(r["text"])])
        env = environment()
        print(f"{len(measured)} rows x {a.repeats} pass(es) to time per defense, {len(warm)} warm-up; GPU: {env.get('gpu')}")
        for name in a.defenses:
            if (out_dir / f"meta_{label_for(name, a)}.json").exists() and not a.force:
                print(f"[{label_for(name, a)}] already measured in {out_dir} (use --force to redo)")
                continue
            t0 = time.perf_counter()
            label, kind, fn = build_defense(name, a)
            load_s = time.perf_counter() - t0
            first = measure(label, fn, warm, measured, out_dir, a.repeats)
            meta = {"label": label, "kind": kind, "load_s": round(load_s, 3),
                    "first_call_s": round(first, 4) if first is not None else None, "warmup": len(warm),
                    "n_requested": a.n, "n_measured": len(measured), "repeats": a.repeats, "splits": a.splits, "seed": a.seed,
                    "note": a.note, **env}
            (out_dir / f"meta_{label}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            del fn
    table = summarize(out_dir, a.gpu_hourly_usd, a.api_in_usd_per_mtok, a.api_out_usd_per_mtok)
    print_table(table)
    if a.write_latency_to:
        if not a.results_dir:
            ap.error("--write-latency-to needs --results-dir")
        merge_latency(out_dir, a.results_dir, a.write_latency_to)
    if table:
        print(f"\nwrote {out_dir / 'latency_summary.csv'}")


if __name__ == "__main__":
    main()
