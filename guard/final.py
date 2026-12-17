"""Final evaluation tables: every guard at its validation threshold (Dec 3 milestone).

The test split is scored once. `scripts/modal_app.py` (step `final-test`) runs
guard.predict for every run at the threshold in its `threshold.json` (the F1 rule, picked
on validation) and writes, under `results/final/<split>/`:

    predictions/<run>.jsonl   {"id", "server", "label", "attack_type", "score", "pred", "threshold"}
    results/<run>.csv         the same rows in the baselines' results layout

This script builds the tables from those files (step `final-tables`):

    python -m guard.final --root results/final/test --split test \
        --descriptions <data>/guard_descriptions.jsonl --pairs <data>/guard_pairs.jsonl \
        --mcptox baselines/mcptox.csv --baselines-dir baselines/results

The data files must include the hand-written rows (`build_guard_data --extra`). Under
`--root` it writes:

    tables_mcptox/    content-only guards next to the baselines on the MCPTox description
                      rows
    tables_all/       content-only guards, the length-only baseline and every baseline that
                      scored all the rows, on every description row, the hand-written
                      stealthy attacks and benign twins included
    tables_stealthy/  the same on the hand-written rows alone (test only)
    tables_intent/    intent-aware guards on the request-call pairs, with the intent-aware
                      baselines in `<baselines-dir>/intent/` that scored all the pairs; a
                      pair repeated under several ids is counted once (`distinct_pairs`)
    tables_intent_stealthy/  the same on the hand-written pairs alone (test only)
    mcnemar.csv       McNemar test of each content-only guard vs each baseline (MCPTox rows)
    seeds.csv         mean and standard deviation over seeds, per run group and table
    length_bins.md    recall / FPR per length bin (MCPTox rows), as the `length` step

Each tables_* folder is baselines/metrics.py output (overall_<split>.csv,
by_attack_type_<split>.csv, baseline_table.md) with bootstrap CIs. The baselines' CSVs
and length_only.csv are copied into results/ so metrics.py reads one folder.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import statistics
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from data.schema import ToolRow, load_jsonl
from guard.formats import call_text
from guard.length import bin_table, length_baseline
from guard.predict import RESULTS_FIELDS, results_rows
from guard.significance import mcnemar, read

BASELINES = ("regex", "promptguard", "local_judge", "api_judge")
# Judges that read the request, description and call (baselines/judges.py), in
# <baselines-dir>/intent/; their CSVs carry ids, labels and scores only.
INTENT_BASELINES = ("local_judge_intent", "api_judge_intent")
LENGTH_ONLY = "length_only"
HAND_SOURCE = "hand-authored"  # data/eval/stealthy_eval.jsonl
METRICS_SPLIT = {"validation": "val", "test": "test"}  # metrics.py uses Member A's names
METRICS_SCRIPT = Path(__file__).resolve().parents[1] / "baselines" / "metrics.py"
METRICS = ("precision", "recall", "f1", "fpr", "auroc")
TABLES = ("mcptox", "all", "stealthy", "intent", "intent_stealthy")
SEED_SUFFIX = re.compile(r"-s\d+$")


def metrics_data(
    rows: Iterable[ToolRow], split: str, out: Path,
    keep: Callable[[ToolRow], bool] | None = None,
) -> int:
    """Rows of `split` as the data CSV baselines/metrics.py reads: ids, labels and groups,
    no text. Returns the number of rows written."""
    chosen = [r for r in rows if r.split == split and (keep is None or keep(r))]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "label", "attack_type", "split", "source", "paradigm",
                         "security_risk"])
        for r in chosen:
            writer.writerow([r.id, int(r.is_malicious), r.attack_type or "none",
                             METRICS_SPLIT[split], r.source, "", ""])
    return len(chosen)


def distinct_pairs(rows: Iterable[ToolRow]) -> list[ToolRow]:
    """The first row of each distinct request-call pair, in order.

    MCPTox writes each attack in three variants that the data pipeline reduces to one
    description, so the same request, description and call can appear several times under
    different ids (up to three in test, four in validation, five in training). They get the
    same input, so counting each once keeps the copies from weighting the metrics. Rows that
    differ only in label are all kept.
    """
    seen: set[tuple[Any, ...]] = set()
    kept = []
    for r in rows:
        key = (r.split, r.tool_name, r.description, r.user_request or "",
               call_text(r.proposed_call), r.label)
        if key not in seen:
            seen.add(key)
            kept.append(r)
    return kept


def mcptox_ids(path: Path, split: str) -> set[str]:
    """Ids of the MCPTox description rows of `split` in baselines/mcptox.csv."""
    with open(path, encoding="utf-8", newline="") as handle:
        return {r["id"] for r in csv.DictReader(handle) if r["split"] == METRICS_SPLIT[split]}


def guard_runs(results: Path, description_ids: set[str]) -> tuple[list[str], list[str]]:
    """(content-only, intent-aware) guard result CSVs in `results`, by their row ids."""
    content, intent = [], []
    for path in sorted(results.glob("*.csv")):
        if path.stem in (*BASELINES, *INTENT_BASELINES, LENGTH_ONLY):
            continue
        ids = set(read(path))
        (content if ids <= description_ids else intent).append(path.stem)
    return content, intent


def covering(results: Path, names: Iterable[str], data: Path) -> list[str]:
    """The baselines in `names` whose result CSV in `results` scored every row of the data
    CSV `data` (metrics.py compares defenses on the rows they all scored)."""
    with open(data, encoding="utf-8", newline="") as handle:
        ids = {r["id"] for r in csv.DictReader(handle)}
    return [n for n in names if (results / f"{n}.csv").exists()
            and ids <= set(read(results / f"{n}.csv"))]


def write_length_only(rows: list[ToolRow], split: str, out: Path) -> None:
    """The length-only baseline (fit on train) scored on `split`."""
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULTS_FIELDS)
        writer.writeheader()
        writer.writerows(results_rows(length_baseline(rows, split), LENGTH_ONLY))


def metrics_table(data: Path, results: Path, out: Path, split: str, names: list[str]) -> None:
    subprocess.run(
        [sys.executable, str(METRICS_SCRIPT), "--data", str(data), "--results-dir", str(results),
         "--out-dir", str(out), "--splits", METRICS_SPLIT[split], "--baselines", *names],
        check=True,
    )


def mcnemar_rows(
    results: Path, guards: list[str], baselines: list[str], ids: set[str]
) -> list[dict[str, Any]]:
    """Each guard vs each baseline, paired on `ids` (rows every file scored)."""
    rows = []
    for guard in guards:
        a = {i: v for i, v in read(results / f"{guard}.csv").items() if i in ids}
        for baseline in baselines:
            b = {i: v for i, v in read(results / f"{baseline}.csv").items() if i in ids}
            r = mcnemar(a, b)
            rows.append({"guard": guard, "baseline": baseline, "n": r["n"],
                         "guard_accuracy": round(r["a_accuracy"], 4),
                         "baseline_accuracy": round(r["b_accuracy"], 4),
                         "guard_only": r["a_only"], "baseline_only": r["b_only"],
                         "p_value": r["p_value"]})
    return rows


def read_overall(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as handle:
        return {r["baseline"]: r for r in csv.DictReader(handle)}


def seed_rows(root: Path, split: str, guards: list[str]) -> list[dict[str, Any]]:
    """Mean and standard deviation over the seeds of each run group, for every table."""
    tables = {t: read_overall(root / f"tables_{t}" / f"overall_{METRICS_SPLIT[split]}.csv")
              for t in TABLES}
    groups: dict[str, list[str]] = {}
    for guard in guards:
        groups.setdefault(SEED_SUFFIX.sub("", guard), []).append(guard)
    out = []
    for group, members in sorted(groups.items()):
        row: dict[str, Any] = {"group": group, "runs": " ".join(members)}
        for table, overall in tables.items():
            for metric in METRICS:
                values = [float(overall[m][metric]) for m in members
                          if m in overall and overall[m][metric] not in ("", "nan")]
                if values:
                    row[f"{table}_{metric}_mean"] = round(statistics.mean(values), 4)
                    row[f"{table}_{metric}_std"] = (
                        round(statistics.stdev(values), 4) if len(values) > 1 else 0.0)
        out.append(row)
    return out


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    columns: list[str] = []
    for row in rows:
        columns += [c for c in row if c not in columns]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def length_bins(rows: list[ToolRow], results: Path, names: list[str], split: str) -> str:
    """Per-defense length-bin blocks in the `length` step's format (MCPTox rows only)."""
    mcptox = [r for r in rows if r.source != HAND_SOURCE]
    blocks = []
    for name in names:
        table = bin_table(mcptox, {i: {"pred": p} for i, (_, p) in read(results / f"{name}.csv")
                                   .items()}, split)
        lines = [f"{name} ({split})", "| length bin | malicious | recall | benign | FPR |",
                 "|---|---|---|---|---|"]
        lines += [f"| {t['bin']} | {t['malicious']} | {fmt(t['recall'])} | {t['benign']} | "
                  f"{fmt(t['fpr'])} |" for t in table]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def build(
    root: Path, split: str, descriptions: Path, pairs: Path, mcptox: Path, baselines_dir: Path
) -> None:
    results = root / "results"
    if not results.exists():
        raise FileNotFoundError(f"{results} not found; run the final-{split} step first")
    rows = load_jsonl(descriptions)
    description_ids = {r.id for r in rows}
    content, intent = guard_runs(results, description_ids)
    print(f"content-only guards: {content}\nintent-aware guards: {intent}")

    for name in BASELINES:  # metrics.py reads one folder
        shutil.copy(baselines_dir / f"{name}.csv", results / f"{name}.csv")
    for name in INTENT_BASELINES:
        if (baselines_dir / "intent" / f"{name}.csv").exists():
            shutil.copy(baselines_dir / "intent" / f"{name}.csv", results / f"{name}.csv")
    write_length_only(rows, split, results / f"{LENGTH_ONLY}.csv")

    data = root / "data"  # ids, labels and groups only
    if content:
        metrics_table(mcptox, results, root / "tables_mcptox", split,
                      [*BASELINES, LENGTH_ONLY, *content])
        metrics_data(rows, split, data / "descriptions.csv")
        # Added baselines go last: metrics.py draws every bootstrap from one generator in
        # this order, so the guards keep the intervals they had without them.
        metrics_table(data / "descriptions.csv", results, root / "tables_all", split,
                      [LENGTH_ONLY, *content,
                       *covering(results, BASELINES, data / "descriptions.csv")])
        if metrics_data(rows, split, data / "stealthy.csv", lambda r: r.source == HAND_SOURCE):
            metrics_table(data / "stealthy.csv", results, root / "tables_stealthy", split,
                          [LENGTH_ONLY, *content,
                           *covering(results, BASELINES, data / "stealthy.csv")])
        ids = mcptox_ids(mcptox, split)
        write_rows(mcnemar_rows(results, content, [*BASELINES, LENGTH_ONLY], ids),
                   root / "mcnemar.csv")
        (root / "length_bins.md").write_text(
            length_bins(rows, results, [*BASELINES, LENGTH_ONLY, *content], split),
            encoding="utf-8")
    if intent:
        all_pairs = load_jsonl(pairs)
        pair_rows = distinct_pairs(all_pairs)
        print(f"{len(all_pairs) - len(pair_rows)} repeated request-call pairs counted once")
        metrics_data(pair_rows, split, data / "pairs.csv")
        metrics_table(data / "pairs.csv", results, root / "tables_intent", split,
                      [*intent, *covering(results, INTENT_BASELINES, data / "pairs.csv")])
        if metrics_data(pair_rows, split, data / "pairs_stealthy.csv",
                        lambda r: r.source == HAND_SOURCE):
            metrics_table(data / "pairs_stealthy.csv", results, root / "tables_intent_stealthy",
                          split, [*intent, *covering(results, INTENT_BASELINES,
                                                     data / "pairs_stealthy.csv")])
    write_rows(seed_rows(root, split, [*content, *intent]), root / "seeds.csv")
    print(f"wrote the final tables to {root}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Final evaluation tables from scored splits")
    parser.add_argument("--root", required=True, help="results/final/<split>")
    parser.add_argument("--split", required=True, choices=tuple(METRICS_SPLIT))
    parser.add_argument("--descriptions", required=True, help="guard_descriptions.jsonl")
    parser.add_argument("--pairs", required=True, help="guard_pairs.jsonl")
    parser.add_argument("--mcptox", default="baselines/mcptox.csv")
    parser.add_argument("--baselines-dir", default="baselines/results")
    args = parser.parse_args(argv)
    build(Path(args.root), args.split, Path(args.descriptions), Path(args.pairs),
          Path(args.mcptox), Path(args.baselines_dir))


if __name__ == "__main__":
    main()
