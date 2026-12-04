"""Pick each guard's decision threshold on validation (Dec 2 milestone).

    python -m guard.tune --run-dir <output_dir>/<run_name> [--max-fpr 0.05]

Reads `<run_dir>/predictions_validation.jsonl` (written by guard.predict) and finds the
decisions with the highest F1 whose validation false-positive rate is at most
`--max-fpr` (5% in the proposal), preferring the lower FPR on a tie. Every threshold
between two neighbouring scores gives the same decisions, so the threshold is placed in
the middle of that gap: guards often score near 0 or 1, and a threshold right at the
lowest flagged score would miss an attack scoring a hair lower on test.

The F1 rule is the team's rule (chosen Dec 4, on validation only): on all 15 runs it is
at least as good as the highest-recall rule, which can drag a threshold to near zero to
catch one hard attack (0.0002 on two Qwen3-1.7B seeds) at the cost of false positives.
`--objective recall` keeps that rule as a sensitivity check.

Writes `<run_dir>/threshold.json` (F1 rule; read by the final evaluation and the proxy) or
`threshold_recall.json`. Never looks at the test split.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from guard.predict import RESULTS_FIELDS, results_rows, sanity_summary

THRESHOLD_FILE = "threshold.json"
DEFAULT_OBJECTIVE = "f1"  # the team's rule; "recall" is the sensitivity check
OBJECTIVES = {"f1": THRESHOLD_FILE, "recall": "threshold_recall.json"}
DEFAULT_MAX_FPR = 0.05


def read_predictions(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def with_threshold(records: Sequence[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    """The same predictions re-labelled at another threshold."""
    return [
        {**r, "pred": "malicious" if r["score"] >= threshold else "benign", "threshold": threshold}
        for r in records
    ]


def pick_threshold(
    records: Sequence[dict[str, Any]],
    max_fpr: float = DEFAULT_MAX_FPR,
    objective: str = DEFAULT_OBJECTIVE,
) -> dict[str, Any]:
    """Best decisions with FPR <= max_fpr (lower FPR on a tie), mid-gap threshold.

    `objective` is "f1" (highest F1, the team's rule) or "recall" (highest recall).

    Decisions only change at observed scores, so the candidates are the scores plus one
    just above the maximum (flag nothing, FPR 0, so a choice always exists). The chosen
    candidate `t` gives the same decisions as any threshold in (previous score, t], and
    the returned threshold is the middle of that gap.
    """
    if not records:
        raise ValueError("no predictions to tune on")
    scores = sorted({float(r["score"]) for r in records})
    candidates = [*scores, scores[-1] + 1e-9]
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {tuple(OBJECTIVES)}")
    best: tuple[float, float, int] | None = None  # (objective, -fpr, candidate index)
    for i, threshold in enumerate(candidates):
        summary = sanity_summary(with_threshold(records, threshold))
        if summary["fpr"] > max_fpr:
            continue
        key = (summary[objective], -summary["fpr"], i)
        if best is None or key[:2] > best[:2]:
            best = key
    i = best[2]
    threshold = (candidates[i - 1] + candidates[i]) / 2 if i > 0 else candidates[i] / 2
    return {
        "threshold": threshold,
        "max_fpr": max_fpr,
        "objective": objective,
        "metrics": sanity_summary(with_threshold(records, threshold)),
    }


def tune(
    run_dir: str | Path, max_fpr: float = DEFAULT_MAX_FPR, objective: str = DEFAULT_OBJECTIVE
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    path = run_dir / "predictions_validation.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run `python -m guard.predict --run-dir {run_dir}` first"
        )
    choice = {"split": "validation", **pick_threshold(read_predictions(path), max_fpr, objective)}
    (run_dir / OBJECTIVES[objective]).write_text(json.dumps(choice, indent=2), encoding="utf-8")
    return choice


def load_threshold(run_dir: str | Path) -> float | None:
    path = Path(run_dir) / THRESHOLD_FILE
    if not path.exists():
        return None
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pick a guard's threshold on validation")
    parser.add_argument("--run-dir", required=True, nargs="+", help="one or more run dirs")
    parser.add_argument("--max-fpr", type=float, default=DEFAULT_MAX_FPR)
    parser.add_argument("--objective", choices=tuple(OBJECTIVES), default=DEFAULT_OBJECTIVE)
    parser.add_argument(
        "--results-dir",
        help="also write <run_name>-tuned.csv here in the baselines' results layout",
    )
    args = parser.parse_args(argv)
    for run_dir in map(Path, args.run_dir):
        choice = tune(run_dir, args.max_fpr, args.objective)
        m = choice["metrics"]
        print(
            f"{run_dir.name}: threshold {choice['threshold']:.4f} -> recall {m['recall']:.3f}, "
            f"FPR {m['fpr']:.3f}, F1 {m['f1']:.3f}, precision {m['precision']:.3f}"
        )
        if args.results_dir:
            records = with_threshold(
                read_predictions(run_dir / "predictions_validation.jsonl"), choice["threshold"]
            )
            suffix = "tuned" if args.objective == DEFAULT_OBJECTIVE else f"tuned-{args.objective}"
            out = Path(args.results_dir) / f"{run_dir.name}-{suffix}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=RESULTS_FIELDS)
                writer.writeheader()
                writer.writerows(results_rows(records, out.stem))


if __name__ == "__main__":
    main()
