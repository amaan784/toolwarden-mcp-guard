"""Build the guard's data files from Member A's processed MCPTox and registry files.

Member A's scripts write one file per step in their own layout (split "val", benign
attack_type "none", extra columns such as paradigm, imperative and desc_chars). The guard
reads rows in the shared schema (data/schema.py), so this script:

  * maps split "val" to "validation" and benign attack_type "none" to null;
  * drops the extra columns; every id still points back to its row in Member A's files;
  * joins each request-call pair to its poisoned description and labels it by the call.

It writes two files, because the two guard formats need different rows:

  guard_descriptions.jsonl  content-only: poisoned, MCPTox clean and registry descriptions
  guard_pairs.jsonl         intent-aware: one row per request-call pair, label = call label

Pairs never go into the content-only file: a "Failure-Ignored" pair carries a poisoned
description with a benign label, which would teach the content-only guard that poison is
benign.

    python -m data.build_guard_data --processed-dir data/processed

Later files (e.g. the generated stealthy attacks) are added with --extra (description
rows) and --extra-pairs (request-call rows), in the shared schema or Member A's layout.

--holdout-paradigm Template-3 drops the training rows made from one MCPTox attack template
(the poisoned descriptions with that paradigm, and the pairs made under them), to test
whether a guard catches a template it never saw. Validation and test rows are kept.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from data.schema import SPLITS, SchemaError, ToolRow, write_jsonl

DESCRIPTION_FILES = ("mcptox_poisoned.jsonl", "mcptox_clean.jsonl", "registry_benign.jsonl")
PAIRS_FILE = "mcptox_pairs.jsonl"
DESCRIPTIONS_OUT = "guard_descriptions.jsonl"
PAIRS_OUT = "guard_pairs.jsonl"
SPLIT_NAMES = {"val": "validation"}
SCHEMA_FIELDS = (
    "id", "server", "tool_name", "description", "label", "attack_type",
    "user_request", "proposed_call", "source", "split",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def to_row(raw: dict[str, Any], where: str) -> ToolRow:
    """A row in Member A's layout as a schema row, extra columns dropped."""
    row = {name: raw.get(name) for name in SCHEMA_FIELDS}
    row["source"] = row["source"] or "unknown"
    if row["attack_type"] == "none":
        row["attack_type"] = None
    row["split"] = SPLIT_NAMES.get(row["split"], row["split"])
    try:
        return ToolRow.from_dict(row)
    except SchemaError as exc:
        raise SchemaError(f"{where}: {exc}") from exc


def pair_to_row(
    raw: dict[str, Any], descriptions: dict[str, dict[str, Any]], where: str
) -> ToolRow:
    """A request-call pair joined to the description it was made under."""
    if "call_label" not in raw:  # already in the shared schema
        return to_row(raw, where)
    desc = descriptions.get(raw["poisoned_description_id"])
    if desc is None:
        raise SchemaError(
            f"{where}: pair {raw['id']!r} points at unknown description "
            f"{raw['poisoned_description_id']!r}"
        )
    malicious = raw["call_label"] == "malicious"
    return to_row(
        {
            "id": raw["id"],
            "server": raw["server"],
            "tool_name": desc["tool_name"],
            "description": desc["description"],
            "label": raw["call_label"],
            # A benign pair has a poisoned description but a benign call: no attack type.
            "attack_type": raw["attack_type"] if malicious else None,
            "user_request": raw["user_request"],
            "proposed_call": raw["proposed_call"],
            "source": raw["source"],
            "split": raw["split"],
        },
        where,
    )


def build(
    processed: Path, extra: list[Path], extra_pairs: list[Path], holdout: str | None = None
) -> tuple[list[ToolRow], list[ToolRow]]:
    """(content-only rows, intent-aware rows) from Member A's files plus any extras; with
    `holdout`, without the training rows of that attack template."""
    required = [processed / name for name in (*DESCRIPTION_FILES, PAIRS_FILE)]
    missing = [str(p) for p in [*required, *extra, *extra_pairs] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"missing {missing}. Copy Member A's processed files (from the shared Drive) "
            "into --processed-dir first."
        )
    raw_descriptions: dict[str, dict[str, Any]] = {}
    descriptions: list[ToolRow] = []
    for path in [processed / name for name in DESCRIPTION_FILES] + extra:
        for i, raw in enumerate(read_jsonl(path), start=1):
            descriptions.append(to_row(raw, f"{path} row {i}"))
            raw_descriptions[raw["id"]] = raw
    pairs = [
        pair_to_row(raw, raw_descriptions, f"{path} row {i}")
        for path in [processed / PAIRS_FILE, *extra_pairs]
        for i, raw in enumerate(read_jsonl(path), start=1)
    ]
    if holdout:
        descriptions, pairs = drop_paradigm(descriptions, pairs, raw_descriptions, processed,
                                            extra_pairs, holdout)
    return descriptions, pairs


def drop_paradigm(
    descriptions: list[ToolRow], pairs: list[ToolRow], raw_descriptions: dict[str, dict],
    processed: Path, extra_pairs: list[Path], paradigm: str,
) -> tuple[list[ToolRow], list[ToolRow]]:
    """Training rows of one attack template removed from both files."""
    held = {i for i, raw in raw_descriptions.items() if raw.get("paradigm") == paradigm}
    if not held:
        found = sorted({str(r.get("paradigm")) for r in raw_descriptions.values()
                        if r.get("paradigm")})
        raise SchemaError(f"no description has paradigm {paradigm!r}; found {found}")
    pair_source = {raw["id"]: raw.get("poisoned_description_id")
                   for path in [processed / PAIRS_FILE, *extra_pairs]
                   for raw in read_jsonl(path)}
    kept_d = [r for r in descriptions if not (r.split == "train" and r.id in held)]
    kept_p = [r for r in pairs if not (r.split == "train" and pair_source.get(r.id) in held)]
    print(f"held out {paradigm}: dropped {len(descriptions) - len(kept_d)} training "
          f"descriptions and {len(pairs) - len(kept_p)} training pairs")
    return kept_d, kept_p


def describe(name: str, rows: list[ToolRow]) -> None:
    print(f"{name}: {len(rows)} rows")
    for split in SPLITS:
        part = [r for r in rows if r.split == split]
        labels = dict(Counter(r.label for r in part))
        attacks = dict(Counter(r.attack_type for r in part if r.attack_type))
        print(f"  {split:10} {len(part):5}  {labels}  {attacks}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the guard's data files")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--out-dir", help="default: --processed-dir")
    parser.add_argument("--extra", nargs="*", default=[], help="more description files")
    parser.add_argument("--extra-pairs", nargs="*", default=[], help="more request-call files")
    parser.add_argument("--holdout-paradigm",
                        help="drop the training rows of this MCPTox template (e.g. Template-3)")
    args = parser.parse_args(argv)

    processed = Path(args.processed_dir)
    out = Path(args.out_dir or processed)
    descriptions, pairs = build(
        processed, [Path(p) for p in args.extra], [Path(p) for p in args.extra_pairs],
        args.holdout_paradigm,
    )
    write_jsonl(descriptions, out / DESCRIPTIONS_OUT)
    write_jsonl(pairs, out / PAIRS_OUT)
    describe(str(out / DESCRIPTIONS_OUT), descriptions)
    describe(str(out / PAIRS_OUT), pairs)


if __name__ == "__main__":
    main()
