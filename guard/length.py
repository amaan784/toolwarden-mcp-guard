"""Length checks requested by Member A: is the guard just reading description length?

Poisoned descriptions are longer (median ~230 characters) than benign ones (median ~95),
so a model could learn "long = malicious". Three tools:

    # 1. A length-only baseline for the results table (logistic regression on length).
    python -m guard.length baseline --data data/processed/guard_descriptions.jsonl \
        --results-csv results/length_only.csv

    # 2. Recall on malicious and FPR on benign per length bin, for any results CSV.
    python -m guard.length bins --data data/processed/guard_descriptions.jsonl \
        --results results/qwen3-0.6b-content-v1.csv results/local_judge.csv

    # 3. Length-balanced training: `--set data.length_balance=true` in guard.train
    #    (balance_by_length below), so length carries less label signal.

Validation only unless `--split test --allow-test` (the Dec 3 evaluation).
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from data.schema import ToolRow, load_jsonl
from guard.predict import RESULTS_FIELDS, prediction_records, results_rows, sanity_summary

LENGTH_EDGES = (100, 300)  # characters: short < 100 <= medium < 300 <= long


def bin_name(chars: int, edges: Sequence[int] = LENGTH_EDGES) -> str:
    labels = ["short", "medium", "long", *[f"bin{i}" for i in range(3, len(edges) + 1)]]
    for i, edge in enumerate(edges):
        if chars < edge:
            return f"{labels[i]} (<{edge})"
    return f"{labels[len(edges)]} (>={edges[-1]})"


def features(row: ToolRow) -> list[float]:
    text = row.description
    return [math.log1p(len(text)), math.log1p(len(text.split()))]


def length_baseline(rows: list[ToolRow], split: str) -> list[dict[str, Any]]:
    """Logistic regression on log(characters) and log(words), fit on the train split."""
    from sklearn.linear_model import LogisticRegression

    train = [r for r in rows if r.split == "train"]
    scored = [r for r in rows if r.split == split]
    model = LogisticRegression(class_weight="balanced")
    model.fit([features(r) for r in train], [int(r.is_malicious) for r in train])
    scores = model.predict_proba([features(r) for r in scored])[:, 1]
    return prediction_records(scored, [float(s) for s in scores], threshold=0.5)


def balance_by_length(
    rows: list[ToolRow], edges: Sequence[int] = LENGTH_EDGES, cap: float = 3.0, seed: int = 0
) -> list[ToolRow]:
    """Oversample the rarer label inside each length bin, up to `cap` times its count.

    Inside a bin, the two labels then appear about equally often (or as close as the cap
    allows), so length predicts the label less. Rows are repeated, never dropped; a bin
    with only one label is left alone. Used for training rows only.
    """
    rng = random.Random(seed)
    by_bin: dict[str, dict[str, list[ToolRow]]] = {}
    for row in rows:
        labels = by_bin.setdefault(bin_name(len(row.description), edges), {})
        labels.setdefault(row.label, []).append(row)
    out = list(rows)
    for labels in by_bin.values():
        if len(labels) < 2:
            continue
        (_, small), (_, large) = sorted(labels.items(), key=lambda kv: len(kv[1]))
        target = min(len(large), int(len(small) * cap))
        out += [rng.choice(small) for _ in range(target - len(small))]
    rng.shuffle(out)
    return out


def read_results(path: str | Path) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return {r["id"]: r for r in csv.DictReader(handle)}


def bin_table(
    rows: list[ToolRow], results: dict[str, dict[str, Any]], split: str,
    edges: Sequence[int] = LENGTH_EDGES,
) -> list[dict[str, Any]]:
    """Recall on malicious rows and FPR on benign rows, per length bin."""
    by_id = {r.id: r for r in rows if r.split == split}
    counts: dict[str, Counter] = {}
    for rid, result in results.items():
        row = by_id.get(rid)
        if row is None:
            continue
        flagged = str(result["pred"]).strip() in ("1", "malicious")
        c = counts.setdefault(bin_name(len(row.description), edges), Counter())
        c["mal" if row.is_malicious else "ben"] += 1
        c["tp" if row.is_malicious and flagged else "fp" if flagged else "_"] += 1
    order = [bin_name(edge - 1, edges) for edge in edges] + [bin_name(edges[-1], edges)]
    table = []
    for name in (n for n in order if n in counts):
        c = counts[name]
        table.append({
            "bin": name, "malicious": c["mal"], "recall": c["tp"] / c["mal"] if c["mal"] else None,
            "benign": c["ben"], "fpr": c["fp"] / c["ben"] if c["ben"] else None,
        })
    return table


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Length baseline and length-bin results")
    sub = parser.add_subparsers(dest="command", required=True)
    base = sub.add_parser("baseline", help="length-only logistic regression")
    base.add_argument("--data", required=True)
    base.add_argument("--split", default="validation")
    base.add_argument("--results-csv", required=True)
    base.add_argument("--allow-test", action="store_true")
    bins = sub.add_parser("bins", help="recall/FPR per length bin for results CSVs")
    bins.add_argument("--data", required=True)
    bins.add_argument("--results", nargs="+", required=True)
    bins.add_argument("--split", default="validation")
    bins.add_argument("--allow-test", action="store_true")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        parser.error("the test split is used once, on Dec 3; pass --allow-test only then")
    rows = load_jsonl(args.data)

    if args.command == "baseline":
        records = length_baseline(rows, args.split)
        out = Path(args.results_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=RESULTS_FIELDS)
            writer.writeheader()
            writer.writerows(results_rows(records, "length_only"))
        summary = sanity_summary(records)
        print(f"length-only on {args.split}: " + ", ".join(
            f"{k} {_fmt(summary[k])}" for k in ("precision", "recall", "f1", "fpr", "auroc")))
        print(f"wrote {out}")
        return

    for path in args.results:
        table = bin_table(rows, read_results(path), args.split)
        print(f"\n{Path(path).stem} ({args.split})")
        print("| length bin | malicious | recall | benign | FPR |\n|---|---|---|---|---|")
        for t in table:
            print(f"| {t['bin']} | {t['malicious']} | {_fmt(t['recall'])} | {t['benign']} | "
                  f"{_fmt(t['fpr'])} |")


if __name__ == "__main__":
    main()
