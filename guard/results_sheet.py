"""Results sheet: one row per guard run, plus a seed summary (Nov 21 milestone).

    python -m guard.results_sheet --runs-dir <output_dir> [--out results_sheet.csv]

Scans every run directory under `--runs-dir` (those with a `run_config.yaml`) and
collects its config, code version, training time, eval loss and validation metrics at
the default threshold and, if `guard.tune` has run, at the tuned threshold. Runs that
differ only by seed are averaged in a second table (`<out>` with `_seeds` appended).
Works without W&B; with W&B on, the same numbers are also in the W&B runs table.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

import yaml

from guard.predict import sanity_summary
from guard.tracking import RUN_FILE as WANDB_RUN_FILE
from guard.tune import THRESHOLD_FILE, read_predictions

METRICS = ("precision", "recall", "f1", "fpr", "auroc")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run_row(run_dir: Path) -> dict[str, Any]:
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    info = _read_json(run_dir / "run_info.json")
    trained = _read_json(run_dir / "train_metrics.json")
    row: dict[str, Any] = {
        "run": run_dir.name,
        "group": re.sub(r"-s\d+$", "", run_dir.name),
        "model": cfg["model"]["name"].split("/")[-1],
        "format": cfg["data"]["format"],
        "seed": cfg["seed"],
        "commit": info.get("git_commit", ""),
        "train_minutes": round(trained.get("train", {}).get("train_runtime", 0) / 60, 1),
        "eval_loss": trained.get("eval", {}).get("eval_loss"),
        # Written by guard/tracking.py when the run logged to W&B.
        "wandb": _read_json(run_dir / WANDB_RUN_FILE).get("url") or "",
    }
    predictions = run_dir / "predictions_validation.jsonl"
    if predictions.exists():
        records = read_predictions(predictions)
        summary = sanity_summary(records)
        row["n_val"] = summary["n"]
        row.update({f"{m}@0.5": summary[m] for m in METRICS})
    tuned = _read_json(run_dir / THRESHOLD_FILE)
    if tuned:
        row["threshold"] = tuned["threshold"]
        row.update({f"{m}@tuned": tuned["metrics"][m] for m in METRICS})
    return row


def collect(runs_dir: str | Path) -> list[dict[str, Any]]:
    runs = sorted(p.parent for p in Path(runs_dir).glob("*/run_config.yaml"))
    return [run_row(run) for run in runs if not run.name.startswith("smoke")]


def seed_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean and standard deviation over the seeds of each run group."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    out = []
    for group, members in sorted(groups.items()):
        summary: dict[str, Any] = {
            "group": group, "model": members[0]["model"], "format": members[0]["format"],
            "seeds": " ".join(str(m["seed"]) for m in members),
        }
        for column in [f"{m}@{t}" for t in ("0.5", "tuned") for m in METRICS]:
            values = [m[column] for m in members if m.get(column) is not None]
            if values:
                summary[f"{column}_mean"] = round(statistics.mean(values), 4)
                summary[f"{column}_std"] = (
                    round(statistics.stdev(values), 4) if len(values) > 1 else 0.0
                )
        out.append(summary)
    return out


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    columns: list[str] = []
    for row in rows:
        columns += [c for c in row if c not in columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows: list[dict[str, Any]], columns: list[str]) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.3f}"
        return "" if value is None else str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(r.get(c)) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect every guard run into one sheet")
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--out", default="results_sheet.csv")
    args = parser.parse_args(argv)
    rows = collect(args.runs_dir)
    if not rows:
        raise SystemExit(f"no runs with run_config.yaml under {args.runs_dir}")
    out = Path(args.out)
    write_csv(rows, out)
    seeds = seed_summary(rows)
    write_csv(seeds, out.with_name(out.stem + "_seeds" + out.suffix))
    print(markdown(rows, ["run", "format", "seed", "train_minutes", "f1@0.5", "fpr@0.5",
                          "auroc@0.5", "threshold", "f1@tuned", "fpr@tuned"]))
    print()
    print(markdown(seeds, ["group", "seeds", "f1@0.5_mean", "f1@0.5_std", "auroc@0.5_mean",
                           "f1@tuned_mean", "fpr@tuned_mean"]))
    print(f"\nwrote {out} and {out.with_name(out.stem + '_seeds' + out.suffix)}")


if __name__ == "__main__":
    main()
