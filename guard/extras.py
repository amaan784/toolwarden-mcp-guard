"""Tables for the extra analyses, from prediction files (guard.predict JSONL).

    python -m guard.extras zeroshot --pair qwen3-0.6b-content-v1
        <zeroshot>/qwen3-0.6b-content-v1.jsonl
        <runs>/qwen3-0.6b-content-v1/predictions_validation.jsonl
    python -m guard.extras holdout --poisoned data/processed/mcptox_poisoned.jsonl
        --paradigm Template-3 --full <full model validation predictions ...>
        --heldout <held-out model validation predictions ...>
        --heldout-train <held-out model train-split predictions ...>

zeroshot: the base model without its adapter next to the fine-tuned guard on validation:
          AUROC, F1 and FPR at 0.5, and F1 / recall / FPR at the threshold the team's rule
          (best F1 with FPR <= 5%) picks on these same rows (in-sample, so optimistic for
          both, and the same for both).
holdout:  recall on one MCPTox template's malicious rows for guards trained with and
          without it. Each guard's threshold is picked by the same rule on the validation
          rows WITHOUT that template, so no threshold sees it; FPR is on the benign
          validation rows. The held-out guards' scores on that template's training rows
          (which they never saw) give a larger second sample.

Prints markdown; --out also writes it to a file.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from guard.predict import DEFAULT_THRESHOLD, sanity_summary
from guard.tune import pick_threshold, read_predictions, with_threshold


def fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def zeroshot_rows(name: str, zeroshot: Path, finetuned: Path) -> list[dict[str, Any]]:
    rows = []
    for version, path in (("zero-shot", zeroshot), ("fine-tuned", finetuned)):
        records = read_predictions(path)
        at_half = sanity_summary(with_threshold(records, DEFAULT_THRESHOLD))
        tuned = pick_threshold(records)
        rows.append({"run": name, "version": version, "n": len(records),
                     "auroc": at_half["auroc"], "f1_05": at_half["f1"],
                     "fpr_05": at_half["fpr"], "threshold": tuned["threshold"],
                     "f1_rule": tuned["metrics"]["f1"], "recall_rule": tuned["metrics"]["recall"],
                     "fpr_rule": tuned["metrics"]["fpr"]})
    return rows


def zeroshot_table(rows: Sequence[dict[str, Any]]) -> str:
    lines = ["| run | version | AUROC | F1 at 0.5 | FPR at 0.5 | threshold (rule) | "
             "F1 (rule) | recall (rule) | FPR (rule) |", "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['run']} | {r['version']} | {fmt(r['auroc'])} | {fmt(r['f1_05'])} | "
              f"{fmt(r['fpr_05'])} | {r['threshold']:.4g} | {fmt(r['f1_rule'])} | "
              f"{fmt(r['recall_rule'])} | {fmt(r['fpr_rule'])} |" for r in rows]
    return "\n".join(lines)


def paradigms(path: Path) -> dict[str, str]:
    """Description id -> MCPTox template, from Member A's poisoned file."""
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {r["id"]: r["paradigm"] for r in rows if r.get("paradigm")}


def holdout_row(
    name: str, validation: Path, paradigm: str, of: dict[str, str], train: Path | None = None
) -> dict[str, Any]:
    records = read_predictions(validation)
    held = [r for r in records if of.get(r["id"]) == paradigm]
    rest = [r for r in records if of.get(r["id"]) != paradigm]
    threshold = pick_threshold(rest)["threshold"]

    def recall(rows: list[dict[str, Any]], t: float) -> tuple[int, int]:
        positives = [r for r in rows if r["label"] == "malicious"]
        return sum(r["score"] >= t for r in positives), len(positives)

    benign = [r for r in records if r["label"] == "benign"]
    row: dict[str, Any] = {
        "run": name, "threshold": threshold,
        "val_caught": recall(held, threshold), "val_caught_05": recall(held, DEFAULT_THRESHOLD),
        "other_caught": recall(rest, threshold),
        "fpr": sum(r["score"] >= threshold for r in benign) / max(1, len(benign)),
    }
    if train is not None:
        unseen = [r for r in read_predictions(train) if of.get(r["id"]) == paradigm]
        row["train_caught"] = recall(unseen, threshold)
    return row


def holdout_table(rows: Sequence[dict[str, Any]], paradigm: str) -> str:
    def frac(pair: tuple[int, int]) -> str:
        return f"{pair[0]}/{pair[1]} ({pair[0] / pair[1]:.3f})" if pair[1] else "n/a"

    lines = [f"| run | threshold | {paradigm} validation | at 0.5 | {paradigm} train rows "
             "(unseen) | other templates | FPR |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        train = frac(r["train_caught"]) if "train_caught" in r else "(trained on them)"
        lines.append(f"| {r['run']} | {r['threshold']:.4g} | {frac(r['val_caught'])} | "
                     f"{frac(r['val_caught_05'])} | {train} | {frac(r['other_caught'])} | "
                     f"{r['fpr']:.3f} |")
    return "\n".join(lines)


def mean_recall(rows: Sequence[dict[str, Any]], key: str) -> str:
    values = [r[key][0] / r[key][1] for r in rows if key in r and r[key][1]]
    if not values:
        return "n/a"
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.3f} ± {spread:.3f} over {len(values)} seeds"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tables for the extra analyses")
    sub = parser.add_subparsers(dest="kind", required=True)
    z = sub.add_parser("zeroshot")
    z.add_argument("--pair", nargs=3, action="append", required=True,
                   metavar=("NAME", "ZEROSHOT_JSONL", "FINETUNED_JSONL"))
    h = sub.add_parser("holdout")
    h.add_argument("--poisoned", required=True, help="Member A's mcptox_poisoned.jsonl")
    h.add_argument("--paradigm", required=True)
    h.add_argument("--full", nargs="+", required=True, help="validation predictions")
    h.add_argument("--heldout", nargs="+", required=True, help="validation predictions")
    h.add_argument("--heldout-train", nargs="*", default=[],
                   help="train-split predictions, in the order of --heldout")
    for p in (z, h):
        p.add_argument("--out")
    args = parser.parse_args(argv)

    if args.kind == "zeroshot":
        rows = [r for name, zs, ft in args.pair for r in zeroshot_rows(name, Path(zs), Path(ft))]
        text = zeroshot_table(rows)
    else:
        of = paradigms(Path(args.poisoned))
        full = [holdout_row(Path(p).stem, Path(p), args.paradigm, of) for p in args.full]
        trains = [Path(p) for p in args.heldout_train] or [None] * len(args.heldout)
        held = [holdout_row(Path(p).stem, Path(p), args.paradigm, of, t)
                for p, t in zip(args.heldout, trains, strict=True)]
        text = "\n\n".join([
            holdout_table([*full, *held], args.paradigm),
            f"Mean recall on {args.paradigm} validation rows: trained on it "
            f"{mean_recall(full, 'val_caught')}; held out {mean_recall(held, 'val_caught')}; "
            f"held out, on its training rows {mean_recall(held, 'train_caught')}.",
        ])
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
