"""McNemar tests: does a guard differ from a baseline beyond chance, on the same rows?

    python -m guard.significance --a results/qwen3-0.6b-content-v1.csv \
        --b results/local_judge.csv results/api_judge.csv results/regex.csv

Reads results CSVs in the baselines' layout (`id, label, pred, ...`), pairs rows by id
and counts the disagreements: rows only A gets right (`a_only`) and rows only B gets
right (`b_only`). The exact two-sided binomial test on those counts is McNemar's test.
Bootstrap confidence intervals come from baselines/metrics.py; this adds the paired
test the Dec 3 final evaluation needs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def read(path: str | Path) -> dict[str, tuple[int, int]]:
    """id -> (label, pred) with 1 = malicious."""
    with open(path, encoding="utf-8", newline="") as handle:
        return {
            r["id"]: (int(float(r["label"])), int(float(r["pred"] or 0)))
            for r in csv.DictReader(handle)
        }


def mcnemar(a: dict[str, tuple[int, int]], b: dict[str, tuple[int, int]]) -> dict[str, Any]:
    from scipy.stats import binomtest

    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("the two result files share no row ids")
    if any(a[i][0] != b[i][0] for i in common):
        raise ValueError("the two result files disagree on labels for the same ids")
    a_right = [a[i][1] == a[i][0] for i in common]
    b_right = [b[i][1] == b[i][0] for i in common]
    a_only = sum(x and not y for x, y in zip(a_right, b_right, strict=True))
    b_only = sum(y and not x for x, y in zip(a_right, b_right, strict=True))
    n_discordant = a_only + b_only
    p_value = binomtest(min(a_only, b_only), n_discordant, 0.5).pvalue if n_discordant else 1.0
    return {
        "n": len(common), "a_accuracy": sum(a_right) / len(common),
        "b_accuracy": sum(b_right) / len(common), "a_only": a_only, "b_only": b_only,
        "p_value": p_value,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="McNemar test of one defense vs others")
    parser.add_argument("--a", required=True, help="results CSV of the guard")
    parser.add_argument("--b", required=True, nargs="+", help="results CSVs to compare with")
    args = parser.parse_args(argv)
    a = read(args.a)
    print(f"A = {Path(args.a).stem}")
    print("| B | rows | A accuracy | B accuracy | only A right | only B right | p-value |")
    print("|---|---|---|---|---|---|---|")
    for path in args.b:
        r = mcnemar(a, read(path))
        print(f"| {Path(path).stem} | {r['n']} | {r['a_accuracy']:.3f} | {r['b_accuracy']:.3f} "
              f"| {r['a_only']} | {r['b_only']} | {r['p_value']:.4f} |")


if __name__ == "__main__":
    main()
