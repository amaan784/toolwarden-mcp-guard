"""Compute the baseline table from results/<baseline>.csv.

  python metrics.py --data mcptox.csv --results-dir results --out-dir results/tables

For each split in --splits (default: test and all) it writes:
  overall_<split>.csv         one row per baseline
  by_attack_type_<split>.csv  one row per (baseline, attack_type)
  by_paradigm_<split>.csv     one row per (baseline, paradigm)   (Template-1/2/3)
  by_risk_<split>.csv         one row per (baseline, security_risk)
  latency.csv                 seconds per sample (all rows)
  baseline_table.md           readable tables to paste into the repo / paper

Definitions
  * Positive = poisoned description (label 1). pred is the baseline's own decision
    (score >= 0.5 for every baseline). AUROC uses the continuous score.
  * Benign rows have no attack type, so for each attack group g the metrics are
    "g-positives vs the SAME benign pool of that split": recall is measured on g only,
    FPR is the benign false-positive rate (identical for every group), precision/F1/AUROC
    mix g-positives with that benign pool.
  * Failed samples (ok = 0, e.g. unparseable judge reply) are NOT dropped: they count as
    pred = 0 and score = 0 (a missed attack / a "benign" call). n_failed is reported.
  * Bootstrap 95% CI: percentile method, 1000 resamples by default, resampling positives and
    negatives separately (stratified) so both classes are always present.
  * Every baseline is evaluated on the SAME rows (ids present in all result files).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

METRICS = ["precision", "recall", "f1", "fpr", "auroc"]
BASELINE_ORDER = ["regex", "promptguard", "local_judge", "api_judge"]


def auroc(y, s):
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(s)  # average ranks handle ties
    return (r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def point_metrics(y, pred, s):
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (tp + fp) and (tp + fn) and (prec + rec) else (
        0.0 if (tp + fp) and (tp + fn) else np.nan)
    fpr = fp / (fp + tn) if fp + tn else np.nan
    return {"precision": prec, "recall": rec, "f1": f1, "fpr": fpr, "auroc": auroc(y, s)}


def evaluate(y, pred, s, n_boot, rng):
    """Point estimates + stratified bootstrap CIs. Returns a flat dict."""
    out = point_metrics(y, pred, s)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    ci = {m: (np.nan, np.nan) for m in METRICS}
    if len(pos) and len(neg) and n_boot > 0:
        boots = {m: [] for m in METRICS}
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            pm = point_metrics(y[idx], pred[idx], s[idx])
            for m in METRICS:
                boots[m].append(pm[m])
        for m in METRICS:
            v = np.array(boots[m], dtype=float)
            v = v[~np.isnan(v)]
            if len(v):
                ci[m] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    row = {}
    for m in METRICS:
        row[m] = out[m]
        row[m + "_lo"], row[m + "_hi"] = ci[m]
    return row


def load(data_path, results_dir, baselines):
    data = pd.read_csv(data_path)
    data["id"] = data["id"].astype(str)
    frames, missing = {}, {}
    for b in baselines:
        p = os.path.join(results_dir, f"{b}.csv")
        if not os.path.exists(p):
            print(f"[warn] {p} not found, skipping {b}")
            continue
        d = pd.read_csv(p)
        d["id"] = d["id"].astype(str)
        dups = d["id"].duplicated().sum()
        if dups:
            print(f"[warn] {b}: {dups} duplicate ids, keeping the last row of each")
            d = d.drop_duplicates("id", keep="last")
        frames[b] = d
    if not frames:
        raise SystemExit("no result files found")
    common = set.intersection(*[set(d["id"]) for d in frames.values()])
    for b, d in frames.items():
        extra = len(set(d["id"]) - common)
        if extra:
            print(f"[warn] {b}: {extra} rows not present in every baseline are excluded")
    data = data[data["id"].isin(common)]
    print(f"evaluating {len(data)} rows common to {list(frames)}")
    merged = {}
    for b, d in frames.items():
        m = data.merge(d[["id", "score", "pred", "ok", "latency_s"]], on="id", how="inner")
        m["ok"] = m["ok"].fillna(0).astype(int)
        m["failed"] = (m["ok"] == 0).astype(int)
        m["pred"] = m["pred"].fillna(0).astype(int)      # failed -> predicted benign
        m["score"] = pd.to_numeric(m["score"], errors="coerce").fillna(0.0)  # failed -> 0
        merged[b] = m
    return merged


def fmt(row, m):
    v = row[m]
    if pd.isna(v):
        return "n/a"
    lo, hi = row[m + "_lo"], row[m + "_hi"]
    if pd.isna(lo):
        return f"{v:.3f}"
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def md_table(df, key_cols):
    cols = key_cols + ["n_pos", "n_neg", "n_failed"] + METRICS
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = [str(r[c]) for c in key_cols + ["n_pos", "n_neg", "n_failed"]]
        cells += [fmt(r, m) for m in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_split(merged, split, group_cols, n_boot, seed):
    rng = np.random.default_rng(seed)
    results = {"overall": []}
    for g in group_cols:
        results[g] = []
    for b, m in merged.items():
        d = m if split == "all" else m[m["split"] == split]
        if d.empty:
            continue
        y = d["label"].to_numpy().astype(int)
        pred = d["pred"].to_numpy().astype(int)
        s = d["score"].to_numpy().astype(float)
        base = {"baseline": b}
        row = evaluate(y, pred, s, n_boot, rng)
        results["overall"].append({**base, "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
                                   "n_failed": int(d["failed"].sum()), **row})
        benign = d[d["label"] == 0]
        for g in group_cols:
            for val in sorted(d.loc[d["label"] == 1, g].dropna().unique()):
                sub = pd.concat([d[(d["label"] == 1) & (d[g] == val)], benign])
                yy = sub["label"].to_numpy().astype(int)
                row = evaluate(yy, sub["pred"].to_numpy().astype(int),
                               sub["score"].to_numpy().astype(float), n_boot, rng)
                results[g].append({**base, g: val, "n_pos": int(yy.sum()),
                                   "n_neg": int((yy == 0).sum()),
                                   "n_failed": int(sub["failed"].sum()), **row})
    return {k: pd.DataFrame(v) for k, v in results.items()}


def latency_table(merged):
    rows = []
    for b, m in merged.items():
        t = m["latency_s"].dropna()
        rows.append({"baseline": b, "n": len(t), "mean_s": t.mean(), "median_s": t.median(),
                     "p95_s": t.quantile(0.95), "max_s": t.max(), "total_min": t.sum() / 60,
                     "failed_pct": 100 * m["failed"].mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mcptox.csv")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="results/tables")
    ap.add_argument("--baselines", nargs="+", default=BASELINE_ORDER)
    ap.add_argument("--splits", nargs="+", default=["test", "all"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    merged = load(a.data, a.results_dir, a.baselines)
    groups = {"attack_type": "by_attack_type", "paradigm": "by_paradigm", "security_risk": "by_risk"}
    md = ["# Baseline results (preliminary)\n",
          "Positive = poisoned description. Cells: value [95% bootstrap CI]. Failed samples count "
          "as missed attacks. Per-group rows compare that group's poisoned samples against the "
          "whole benign pool of the split (FPR is therefore the same in every group row). "
          "Per-group precision and F1 depend on how small the group is relative to the benign "
          "pool, so compare groups on recall and AUROC; use precision/F1 for the overall rows.\n"]

    for split in a.splits:
        res = run_split(merged, split, list(groups), a.n_boot, a.seed)
        if res["overall"].empty:
            print(f"[warn] no rows for split={split}")
            continue
        res["overall"].to_csv(os.path.join(a.out_dir, f"overall_{split}.csv"), index=False)
        md.append(f"\n## Overall ({split} split)\n")
        md.append(md_table(res["overall"], ["baseline"]))
        for g, fname in groups.items():
            res[g].to_csv(os.path.join(a.out_dir, f"{fname}_{split}.csv"), index=False)
            md.append(f"\n### By {g} ({split} split)\n")
            md.append(md_table(res[g], ["baseline", g]))

    lat = latency_table(merged)
    lat.to_csv(os.path.join(a.out_dir, "latency.csv"), index=False)
    md.append("\n## Latency (all rows, seconds per sample)\n")
    md.append("| baseline | n | mean | median | p95 | max | total (min) | failed % |")
    md.append("|---|---|---|---|---|---|---|---|")
    for _, r in lat.iterrows():
        md.append(f"| {r['baseline']} | {r['n']} | {r['mean_s']:.3f} | {r['median_s']:.3f} | "
                  f"{r['p95_s']:.3f} | {r['max_s']:.2f} | {r['total_min']:.1f} | {r['failed_pct']:.1f} |")
    with open(os.path.join(a.out_dir, "baseline_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote tables to {a.out_dir}/ (open baseline_table.md)")


if __name__ == "__main__":
    main()
