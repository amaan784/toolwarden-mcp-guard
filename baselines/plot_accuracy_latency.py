"""Accuracy vs latency, one point per defense.

  python plot_accuracy_latency.py --latency results/latency/latency_summary.csv \
      --overall results/frozen_val/tables/overall_val.csv --metric f1 --out accuracy_vs_latency.png

--latency : latency_summary.csv from latency_harness.py (p50_s, p95_s per defense)
--overall : overall_<split>.csv from metrics.py (one row per defense, column `baseline`).
            For the guard, pass a file that has its row too (Member B's compare step), or add
            --extra guard.csv (same columns as overall_val.csv, one row named like the guard in latency_summary).
--metric  : f1 | auroc | recall   (y axis; f1 and recall use each defense's own threshold)
x is p50 latency per check on the T4 (log scale); the horizontal bar runs to p95.
The guard (the line that matches --highlight) is drawn in colour, the others in grey.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {"regex": "Regex", "promptguard": "PromptGuard 2", "local_judge": "Local judge (Qwen3-8B)",
         "api_judge": "API judge", "qwen3-0.6b-content-v1": "Guard v1 (0.6B)"}
INK, MUTED, GRID, ACCENT, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#8a8a8a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency", required=True)
    ap.add_argument("--overall", required=True)
    ap.add_argument("--extra", help="extra overall-style CSV (e.g. the guard's row)")
    ap.add_argument("--metric", default="f1", choices=["f1", "auroc", "recall"])
    ap.add_argument("--highlight", default="qwen3-0.6b-content-v1")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", default="accuracy_vs_latency.png")
    ap.add_argument("--split-label", default="validation split (266 rows)")
    a = ap.parse_args()

    lat = pd.read_csv(a.latency)[["defense", "p50_s", "p95_s"]]
    acc = pd.read_csv(a.overall)
    if a.extra:
        acc = pd.concat([acc, pd.read_csv(a.extra)], ignore_index=True).drop_duplicates("baseline", keep="last")
    d = lat.merge(acc, left_on="defense", right_on="baseline", how="inner")
    missing = sorted(set(lat.defense) - set(d.defense))
    if missing:
        print("no accuracy row for:", ", ".join(missing), "(not plotted)")

    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ax.set_xscale("log")
    for _, r in d.iterrows():
        hl = r.defense == a.highlight
        c = ACCENT if hl else GREY
        y = r[a.metric]
        ax.plot([r.p50_s * 1000, r.p95_s * 1000], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([r.p50_s * 1000], [y], s=110 if hl else 70, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(NAMES.get(r.defense, r.defense), (r.p50_s * 1000, y), textcoords="offset points",
                    xytext=(-12, -20) if hl else (9, 7), ha="right" if hl else "left", fontsize=10,
                    color=INK if hl else MUTED, fontweight="bold" if hl else "normal")
    ax.set_xlabel("Latency per check on a T4, ms (point = median, bar = up to p95), log scale", color=MUTED, fontsize=10)
    ax.set_ylabel({"f1": "F1", "auroc": "AUROC", "recall": "Recall"}[a.metric], color=MUTED, fontsize=10)
    ax.set_ylim(-0.03, 1.06)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(a.title or f"Detection vs speed, {a.split_label}", loc="left", color=INK, fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
