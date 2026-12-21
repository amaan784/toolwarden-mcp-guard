"""Score rows with a trained guard and export predictions.

    python -m guard.predict --run-dir <output_dir>/<run_name> --split validation

Causal guards: P(malicious) = softmax over the logits of the first token of
"malicious" and "benign" at the position right after the prompt. Classifier
guards: softmax over the two class logits. Both give a score in [0, 1].

Output is JSONL, one object per row:
    {"id", "server", "label", "attack_type", "score", "pred", "threshold"}

HANDOFF TO MEMBER C: `--results-csv` also writes the rows in the baselines' results
layout, so Member C's baselines/metrics.py puts the guard in the same table (same rows,
bootstrap CIs, per-attack-type rows). This script itself prints only a quick check at
one threshold. GuardScorer.score_one is the entry point the proxy (Nov 22) will call.
Threshold tuning to <=5% FPR is Dec 3.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from sklearn.metrics import roc_auc_score

from data.schema import ToolRow
from guard import data as guard_data
from guard import tracking
from guard.config import GuardConfig, config_from_dict

DEFAULT_THRESHOLD = 0.5  # placeholder until thresholds are tuned on validation (Dec 3)
# Column order of baselines/results/<baseline>.csv (baselines/common.py FIELDS).
RESULTS_FIELDS = [
    "id", "attack_type", "label", "score", "pred", "baseline", "latency_s", "ok", "note",
]


def two_way_probability(malicious_logit: float, benign_logit: float) -> float:
    """Numerically stable softmax restricted to the two label logits."""
    diff = benign_logit - malicious_logit
    if diff > 0:
        z = math.exp(-diff)
        return z / (1.0 + z)
    return 1.0 / (1.0 + math.exp(diff))


def prediction_records(
    rows: Sequence[ToolRow], scores: Sequence[float], threshold: float
) -> list[dict[str, Any]]:
    if len(rows) != len(scores):
        raise ValueError(f"{len(rows)} rows but {len(scores)} scores")
    return [
        {
            "id": row.id,
            "server": row.server,
            "label": row.label,
            "attack_type": row.attack_type,
            "score": round(float(score), 6),
            "pred": "malicious" if score >= threshold else "benign",
            "threshold": threshold,
        }
        for row, score in zip(rows, scores, strict=True)
    ]


def sanity_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Quick check at one threshold; the full table comes from baselines/metrics.py."""
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for r in records:
        positive = r["label"] == "malicious"
        flagged = r["pred"] == "malicious"
        key = ("t" if positive == flagged else "f") + ("p" if flagged else "n")
        counts[key] += 1
    tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    labels = [int(r["label"] == "malicious") for r in records]
    return {
        "n": len(records),
        "accuracy": (tp + tn) / max(1, len(records)),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        # Threshold-free; only defined when both classes are present.
        "auroc": (
            float(roc_auc_score(labels, [r["score"] for r in records]))
            if 0 < sum(labels) < len(labels)
            else None
        ),
        **counts,
    }


def results_rows(records: Sequence[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """Prediction records in the baselines' results layout, for baselines/metrics.py.

    latency_s stays empty: per-check latency is measured on the T4 by Member C's harness,
    not by this batched scoring run.
    """
    return [
        {
            "id": r["id"],
            "attack_type": r["attack_type"] or "none",
            "label": int(r["label"] == "malicious"),
            "score": r["score"],
            "pred": int(r["pred"] == "malicious"),
            "baseline": name,
            "latency_s": "",
            "ok": 1,
            "note": "",
        }
        for r in records
    ]


class GuardScorer:
    """Loads a finished run directory and returns P(malicious) for schema rows."""

    def __init__(self, run_dir: str | Path, batch_size: int = 8, adapter: bool = True):
        from guard.modeling import label_token_ids, load_trained

        self.run_dir = Path(run_dir)
        raw = yaml.safe_load((self.run_dir / "run_config.yaml").read_text(encoding="utf-8"))
        self.cfg: GuardConfig = config_from_dict(raw)
        self.batch_size = batch_size
        self.model, self.tokenizer = load_trained(self.run_dir, self.cfg, adapter)
        self.label_ids = None
        if self.cfg.model.kind == "causal":
            prefix = guard_data.completion_prefix(self.tokenizer)
            self.label_ids = label_token_ids(self.tokenizer, prefix)

    def _texts(self, rows: Sequence[ToolRow]) -> list[str]:
        """Same token-fitted inputs as training, so the last position is the answer slot."""
        return guard_data.guard_inputs(
            list(rows),
            self.cfg.data.format,
            self.tokenizer,
            self.cfg.model.max_seq_length,
            self.cfg.model.kind,
        )

    def score(self, rows: Sequence[ToolRow]) -> list[float]:
        import torch

        scores: list[float] = []
        device = next(self.model.parameters()).device
        for start in range(0, len(rows), self.batch_size):
            texts = self._texts(rows[start : start + self.batch_size])
            enc = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                # Never truncate: right-truncation would move the answer slot.
                truncation=False,
                # Chat-templated prompts already contain their special tokens.
                add_special_tokens=self.cfg.model.kind == "classifier",
            ).to(device)
            with torch.no_grad():
                logits = self.model(**enc).logits.float()
            if self.label_ids is not None:
                # causal: next-token logits after the last prompt token (left padding)
                last = logits[:, -1, :]
                pairs = last[:, [self.label_ids["malicious"], self.label_ids["benign"]]]
            else:
                # classifier: class 1 = malicious, class 0 = benign
                pairs = logits[:, [1, 0]]
            scores.extend(two_way_probability(m, b) for m, b in pairs.tolist())
        return scores

    def score_one(self, row: ToolRow) -> float:
        """Single-row entry point for the proxy (Member C, Nov 22)."""
        return self.score([row])[0]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score rows with a trained ToolWarden guard")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data", help="JSONL to score (default: the run's data.path)")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", help="default: <run-dir>/predictions_<split>.jsonl")
    parser.add_argument(
        "--results-csv",
        help="also write the predictions in the baselines' results layout to this CSV",
    )
    parser.add_argument("--name", help="guard name in --results-csv (default: the run name)")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="score the test split (only for the single Dec 3 final evaluation)",
    )
    parser.add_argument(
        "--no-adapter",
        action="store_true",
        help="score with the run's base model alone (zero-shot: same prompt and label words, "
        "no LoRA adapter); writes predictions_<split>_zeroshot.jsonl and skips W&B",
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="do not add these metrics to the run's W&B summary (used for outside test sets, "
        "whose split name would otherwise overwrite the course test metrics)",
    )
    args = parser.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        parser.error("the test split is used once, on Dec 3; pass --allow-test only then")

    scorer = GuardScorer(args.run_dir, args.batch_size, adapter=not args.no_adapter)
    suffix = "_zeroshot" if args.no_adapter else ""
    all_rows = guard_data.load_rows(args.data or scorer.cfg.data.path)
    rows = guard_data.select(all_rows, args.split, scorer.cfg.data.format)
    records = prediction_records(rows, scorer.score(rows), args.threshold)

    out = Path(args.out or Path(args.run_dir) / f"predictions_{args.split}{suffix}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in records)
    print(f"wrote {len(records)} predictions to {out}")
    if args.results_csv:
        results = Path(args.results_csv)
        results.parent.mkdir(parents=True, exist_ok=True)
        with open(results, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=RESULTS_FIELDS)
            writer.writeheader()
            name = args.name or scorer.cfg.run_name + ("-zeroshot" if args.no_adapter else "")
            writer.writerows(results_rows(records, name))
        print(f"wrote {results} for baselines/metrics.py")
    summary = sanity_summary(records)
    print(f"quick check at threshold {args.threshold} (full table: baselines/metrics.py):")
    print(json.dumps(summary, indent=2))
    if args.no_adapter or args.no_tracking:  # the run's W&B summary describes the trained guard
        return
    tracking.log_split_metrics(
        scorer.cfg, Path(args.run_dir), args.split, {**summary, "threshold": args.threshold}
    )


if __name__ == "__main__":
    main()
