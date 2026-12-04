"""Build docs/results.md from the run outputs, so the results page is never edited by hand.

    mkdir modal-outputs        # the download needs an existing folder
    python -m modal volume get toolwarden-outputs results ./modal-outputs
    python scripts/results_doc.py --results modal-outputs/results --out docs/results.md

Reads what the Modal runner's CPU steps write into `results/`:
  tables_val/overall_val.csv, tables_val/by_attack_type_val.csv   (compare, threshold 0.5)
  tables_val_tuned/overall_val.csv                                (compare, F1-rule thresholds)
  tables_val_tuned_recall/overall_val.csv                         (compare, recall-rule check)
  sheet/results_sheet.csv, sheet/results_sheet_seeds.csv          (sheet)
  length_bins.md                                                  (length)
Missing pieces are skipped with a note, so the page can be rebuilt after any run.
Validation split only: the test split is used once, on Dec 3.
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

BASELINES = {
    "regex": "Regex", "promptguard": "PromptGuard 2", "length_only": "Length only",
    "local_judge": "Local judge (Qwen3-8B)", "api_judge": "API judge (Claude Haiku)",
}
SEED_SUFFIX = re.compile(r"-s\d+$")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def num(value: str | None, digits: int = 3) -> str:
    if value in (None, "", "nan"):
        return "n/a"
    return f"{float(value):.{digits}f}"


def pct(value: str | None) -> str:
    return "n/a" if value in (None, "", "nan") else f"{100 * float(value):.1f}%"


def with_ci(row: dict[str, str], metric: str) -> str:
    lo, hi = row.get(f"{metric}_lo"), row.get(f"{metric}_hi")
    if lo in (None, "", "nan"):
        return num(row.get(metric))
    return f"{num(row[metric])} [{num(lo)}, {num(hi)}]"


def base_name(name: str) -> str:
    """Run name without the tuned-results suffix (`-tuned`, `-tuned-recall`, `-tuned-f1`)."""
    return re.sub(r"-tuned(-f1|-recall)?$", "", name)


def label(name: str) -> str:
    return BASELINES.get(name, f"**{base_name(name)}**")


def order(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Baselines first (in a fixed order), then guard runs by name."""
    rank = {name: i for i, name in enumerate(BASELINES)}
    return sorted(rows, key=lambda r: (rank.get(r["baseline"], len(rank)), r["baseline"]))


def overall_table(rows: list[dict[str, str]], keep_seeds: bool = False) -> list[str]:
    lines = ["| Defense | Precision | Recall | F1 [95% CI] | FPR [95% CI] | AUROC |",
             "|---|---|---|---|---|---|"]
    for r in order(rows):
        if not keep_seeds and SEED_SUFFIX.search(base_name(r["baseline"])):
            continue
        lines.append(f"| {label(r['baseline'])} | {num(r['precision'])} | {num(r['recall'])} | "
                     f"{with_ci(r, 'f1')} | {with_ci(r, 'fpr')} | {num(r['auroc'])} |")
    return lines


def attack_type_table(rows: list[dict[str, str]]) -> list[str]:
    types = sorted({r["attack_type"] for r in rows})
    by_defense: dict[str, dict[str, dict[str, str]]] = {}
    for r in rows:
        if not SEED_SUFFIX.search(r["baseline"]):
            by_defense.setdefault(r["baseline"], {})[r["attack_type"]] = r
    head = " | ".join(f"{t} recall (n)" for t in types)
    lines = [f"| Defense | {head} |", "|---|" + "---|" * len(types)]
    for name in [r["baseline"] for r in order([{"baseline": d} for d in by_defense])]:
        cells = []
        for t in types:
            r = by_defense[name].get(t)
            cells.append(f"{num(r['recall'])} ({r['n_pos']})" if r else "n/a")
        lines.append(f"| {label(name)} | " + " | ".join(cells) + " |")
    return lines


def seeds_table(rows: list[dict[str, str]]) -> list[str]:
    lines = ["| Run group | Format | Seeds | F1 @ 0.5 | FPR @ 0.5 | AUROC | F1 tuned | FPR tuned |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['group']} | {r['format']} | {r['seeds']} | {mean_std(r, 'f1@0.5')} | "
            f"{mean_std(r, 'fpr@0.5', True)} | {mean_std(r, 'auroc@0.5')} | "
            f"{mean_std(r, 'f1@tuned')} | {mean_std(r, 'fpr@tuned', True)} |")
    return lines


def mean_std(row: dict[str, str], column: str, as_pct: bool = False) -> str:
    """`mean ± std` over seeds; just the value when the group has a single seed."""
    mean, std = row.get(f"{column}_mean"), row.get(f"{column}_std")
    if mean in (None, ""):
        return "n/a"
    fmt = pct if as_pct else num
    return fmt(mean) if len(row["seeds"].split()) == 1 else f"{fmt(mean)} ± {fmt(std)}"


def runs_table(rows: list[dict[str, str]], fmt: str) -> list[str]:
    lines = ["| Run | Seed | Train (min) | F1 @ 0.5 | FPR @ 0.5 | AUROC | Threshold | F1 tuned "
             "| FPR tuned | W&B |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["format"] != fmt:
            continue
        wandb = f"[run]({r['wandb']})" if r.get("wandb") else ""
        lines.append(
            f"| {r['run']} | {r['seed']} | {r['train_minutes']} | {num(r.get('f1@0.5'))} | "
            f"{pct(r.get('fpr@0.5'))} | {num(r.get('auroc@0.5'))} | "
            f"{num(r.get('threshold'), 4)} | {num(r.get('f1@tuned'))} | "
            f"{pct(r.get('fpr@tuned'))} | {wandb} |")
    return lines


def wandb_project(rows: list[dict[str, str]]) -> str | None:
    """The W&B project URL, from any run's W&B link (…/<project>/runs/<id>)."""
    for r in rows:
        if r.get("wandb") and "/runs/" in r["wandb"]:
            return r["wandb"].split("/runs/")[0]
    return None


def length_table(markdown: str) -> list[str]:
    """One row per defense from guard.length's per-defense blocks: recall / FPR per bin."""
    blocks: dict[str, dict[str, tuple[str, str, str, str]]] = {}
    name = None
    for line in markdown.splitlines():
        header = re.match(r"^(\S+) \((validation|test)\)$", line.strip())
        if header:
            name = header.group(1)
            blocks[name] = {}
        elif name and line.startswith("| ") and not line.startswith("| length bin"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            blocks[name][cells[0]] = (cells[1], cells[2], cells[3], cells[4])
    bins = list(dict.fromkeys(b for rows in blocks.values() for b in rows))
    if not bins:
        return ["_Not available yet._"]
    any_block = next(iter(blocks.values()))
    head = " | ".join(f"{b}: {any_block[b][0]} mal. / {any_block[b][2]} ben." for b in bins)
    lines = [f"| Defense | {head} |", "|---|" + "---|" * len(bins),
             "| | " + " | ".join("recall / FPR" for _ in bins) + " |"]
    for defense in [r["baseline"] for r in order([{"baseline": d} for d in blocks])]:
        cells = []
        for b in bins:
            _, recall, _, fpr = blocks[defense].get(b, ("", "n/a", "", "n/a"))
            recall = "n/a" if recall == "n/a" else num(recall, 2)
            cells.append(f"{recall} / {'n/a' if fpr == 'n/a' else pct(fpr)}")
        lines.append(f"| {label(defense)} | " + " | ".join(cells) + " |")
    return lines


def build(results: Path) -> str:
    out = [
        "# Results",
        "",
        f"Generated by `scripts/results_doc.py` on {time.strftime('%Y-%m-%d')} from the run "
        "outputs; do not edit by hand. Regenerate with:",
        "",
        "```bash",
        "mkdir modal-outputs",
        "python -m modal volume get toolwarden-outputs results ./modal-outputs",
        "python scripts/results_doc.py --results modal-outputs/results --out docs/results.md",
        "```",
        "",
        "All numbers are on the **validation** split: 266 descriptions (74 malicious, 192 "
        "benign) for content-only guards, 1,069 request-call pairs for intent-aware guards. "
        "The test split, including the 30 hand-written stealthy attacks, is used once, on "
        "Dec 3. 95% confidence intervals are stratified bootstrap (1,000 resamples) from "
        "`baselines/metrics.py`; every defense is scored on the same rows.",
        "",
        "Run names: `<model>-<format>-v1` (Member A's frozen v1.0 data), `-lenbal` = trained "
        "with length balancing (`data.length_balance=true`), `-s1`/`-s2` = extra seeds "
        "(seed 42 has no suffix).",
        "",
    ]
    sheet = read_csv(results / "sheet" / "results_sheet.csv")
    project = wandb_project(sheet)
    if project:
        out += [f"Training curves and per-run metrics: **[W&B project]({project})** (private; "
                "ask Member B for access). Each run's own link is in the last table.", ""]
    overall = read_csv(results / "tables_val" / "overall_val.csv")
    out += ["## Content-only guards vs baselines (threshold 0.5, seed 42)", ""]
    out += overall_table(overall) if overall else ["_Not available yet (run the `compare` step)._"]
    out.append("")

    tuned = read_csv(results / "tables_val_tuned" / "overall_val.csv")
    out += ["## At tuned thresholds (validation FPR ≤ 5%)", "",
            "Each guard's threshold is picked on validation by `guard.tune`: the highest F1 "
            "with FPR ≤ 5%, placed mid-gap between scores (the team's rule; these thresholds "
            "are in each run's `threshold.json` and are the ones used on test). Baselines keep "
            "their own decision rule.", ""]
    out += overall_table(tuned) if tuned else ["_Not available yet (run `tune`, then `compare`)._"]
    out.append("")

    tuned_recall = read_csv(results / "tables_val_tuned_recall" / "overall_val.csv")
    if tuned_recall:
        out += ["### Sensitivity check: highest recall at FPR ≤ 5%", "",
                "The other rule considered. It can lower a threshold to near zero to catch one "
                "hard attack (0.0002 on two Qwen3-1.7B seeds), at the cost of extra false "
                "positives; on no run does it give a higher F1 than the rule above "
                "(`guard.tune --objective recall`).", ""]
        out += overall_table(tuned_recall)
        out.append("")

    seeds = read_csv(results / "sheet" / "results_sheet_seeds.csv")
    out += ["## Seeds (mean ± standard deviation)", ""]
    out += seeds_table(seeds) if seeds else ["_Not available yet (run the `sheet` step)._"]
    out.append("")

    by_type = read_csv(results / "tables_val" / "by_attack_type_val.csv")
    out += ["## Recall by attack type (seed 42)", "",
            "Per-type rows compare that type's attacks with the whole benign pool, so recall "
            "and AUROC are comparable across types; precision and F1 are not.", ""]
    out += attack_type_table(by_type) if by_type else ["_Not available yet._"]
    out.append("")

    bins = results / "length_bins.md"
    out += ["## Length bins (Member A's length check)", "",
            "Recall on malicious and FPR on benign descriptions per length bin (characters). "
            "A defense that only reads length flags long benign descriptions and misses short "
            "attacks.", ""]
    out += length_table(bins.read_text(encoding="utf-8")) if bins.exists() else [
        "_Not available yet (run the `length` step)._"]
    out.append("")

    out += ["## Every run", "", "### Content-only", ""]
    out += runs_table(sheet, "content-only") if sheet else ["_Not available yet._"]
    out += ["", "### Intent-aware", ""]
    intent = runs_table(sheet, "intent-aware")
    out += intent if len(intent) > 2 else ["_Not run yet (Nov 29 milestone)._"]
    out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build docs/results.md from run outputs")
    parser.add_argument("--results", required=True, help="downloaded results/ folder")
    parser.add_argument("--out", default="docs/results.md")
    args = parser.parse_args(argv)
    page = build(Path(args.results))
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
