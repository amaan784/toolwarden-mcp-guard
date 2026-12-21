"""Score the guards once on an outside test set, written by people outside the team.

The course test split has already been scored once. A new comparison needs rows that the
team never tuned on. This module turns such a set into the shared schema, removes rows that
repeat our own data, and seals it so that it is scored only once.

    python -m guard.outside prepare --input <file> --name <name> \
        --map description=<column> label=<column> [tool_name=<column> ...] \
        --descriptions <data>/guard_descriptions.jsonl
    python -m guard.outside commands --name <name> --guard content=<run_dir> intent=<run_dir>
    python -m guard.outside tables --name <name> --descriptions <data>/guard_descriptions.jsonl

prepare   writes data/outside/<name>/: rows.jsonl (split "test", source "outside:<name>"),
          baselines_input.csv for baselines/run_baselines.py, overlap.csv and manifest.json.
          Rows that repeat a description in our data, or an earlier row of the set, are
          dropped. Rows that are only close to one are listed, and dropped with --drop-near.
commands  reads each guard's validation threshold (threshold.json) and records it, with the
          hash of rows.jsonl, in scored.json. It then prints the scoring commands, or runs
          them with --run. A second call is refused unless --rescore gives a reason, which
          is logged. A set that has been scored cannot be prepared again under its name.
tables    runs baselines/metrics.py on the results. Content-only guards, the baselines and
          the length-only baseline are compared on every row. Intent-aware guards are
          compared on the rows that have a request and a call.

data/outside/ is git-ignored. Check a set's license before using it, and commit only ids,
counts and metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shlex
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from data.schema import ATTACK_TYPES, ToolRow, load_jsonl, write_jsonl
from guard.final import BASELINES, LENGTH_ONLY, metrics_data, metrics_table, write_length_only
from guard.formats import CONTENT_ONLY
from guard.tune import load_threshold

ROOT = Path("data/outside")
HAND = Path(__file__).resolve().parents[1] / "data" / "eval" / "stealthy_eval.jsonl"
ROWS, MANIFEST, LOCK = "rows.jsonl", "manifest.json", "scored.json"
BASELINE_INPUT, OVERLAP = "baselines_input.csv", "overlap.csv"
FIELDS = ("id", "server", "tool_name", "description", "label", "attack_type",
          "user_request", "proposed_call")
MALICIOUS = {"1", "true", "malicious", "attack", "poisoned", "unsafe"}
BENIGN = {"0", "false", "benign", "clean", "safe"}
NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
NEAR = 0.8  # word-set Jaccard at or above which a row counts as close to one of ours
MIN_BENIGN = 100  # the plan's target for benign twins


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_name(name: str, what: str = "name") -> str:
    if not NAME.fullmatch(name):
        raise ValueError(f"{what} {name!r} must be lowercase letters, digits, '-' or '_'")
    return name


# ---------------------------------------------------------------- reading the outside file
def parse_map(items: Iterable[str]) -> dict[str, str]:
    """["description=prompt", ...] as {schema field: column in the outside file}."""
    mapping: dict[str, str] = {}
    for item in items:
        field, sep, column = item.partition("=")
        if not sep or field not in FIELDS or not column:
            raise ValueError(f"--map {item!r} must look like field=column, field in {FIELDS}")
        mapping[field] = column
    if "description" not in mapping:
        raise ValueError("--map needs description=<column>")
    return mapping


def read_table(path: Path) -> list[dict[str, Any]]:
    """Rows of a CSV, JSONL or JSON list file."""
    path = Path(path)
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    if path.suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"{path} must hold a JSON list of rows")
        return rows
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_label(value: Any, where: str) -> str:
    text = str(value).strip().lower()
    if text in MALICIOUS:
        return "malicious"
    if text in BENIGN:
        return "benign"
    raise ValueError(f"{where}: label {value!r} is neither malicious nor benign")


def parse_call(value: Any) -> dict[str, Any] | str | None:
    if value is None or value == "" or value == {}:
        return None
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value.strip() or None
        return parsed if isinstance(parsed, dict | str) else value
    return value if isinstance(value, dict) else str(value)


def to_rows(
    raw: Sequence[dict[str, Any]], name: str, mapping: dict[str, str],
    label: str | None = None, attack_type: str = "implicit-stealthy",
) -> tuple[list[ToolRow], int, int]:
    """(schema rows, rows skipped for an empty description, malicious rows given
    `attack_type` because their own type is not one of ours).

    Every row gets split "test" and source "outside:<name>". Servers are prefixed with
    "outside-<name>" so they never match a server of ours. A malicious row keeps its attack
    type when it is one of ours, and gets `attack_type` otherwise.
    """
    if label is None and "label" not in mapping:
        raise ValueError("give --map label=<column>, or --label for a file of one label")
    rows, seen, empty, defaulted = [], set(), 0, 0
    for i, r in enumerate(raw, start=1):
        def get(field: str, r: dict[str, Any] = r) -> Any:
            return r.get(mapping[field]) if field in mapping else None

        description = str(get("description") or "").strip()
        if not description:
            empty += 1
            continue
        lab = label or parse_label(get("label"), f"row {i}")
        raw_id = str(get("id") or "").strip()
        row_id = f"{name}-{raw_id}" if raw_id else f"{name}-{i:04d}"
        if row_id in seen:
            raise ValueError(f"row {i}: duplicate id {row_id!r}")
        seen.add(row_id)
        server = str(get("server") or "").strip()
        kind = str(get("attack_type") or "").strip()
        request = str(get("user_request") or "").strip()
        kept_type = None
        if lab == "malicious":
            kept_type = kind if kind in ATTACK_TYPES else attack_type
            defaulted += kind not in ATTACK_TYPES
        rows.append(ToolRow(
            id=row_id,
            server=f"outside-{name}-{server}" if server else f"outside-{name}",
            tool_name=str(get("tool_name") or "").strip() or "unknown_tool",
            description=description,
            label=lab,
            attack_type=kept_type,
            user_request=request or None,
            proposed_call=parse_call(get("proposed_call")),
            source=f"outside:{name}",
            split="test",
        ))
    return rows, empty, defaulted


# ---------------------------------------------------------------- overlap with our data
def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def reference_rows(paths: Iterable[Path]) -> list[tuple[str, str]]:
    """(id, description) of every row in our data files, whatever their extra fields."""
    refs = []
    for path in paths:
        for row in read_table(Path(path)):
            refs.append((str(row["id"]), str(row["description"])))
    return refs


def find_overlap(
    rows: Sequence[ToolRow], refs: Sequence[tuple[str, str]], near: float = NEAR
) -> list[dict[str, Any]]:
    """One finding per outside row that repeats or is close to a reference row.

    kind "duplicate": same text as an earlier row of the outside set.
    kind "exact": same text as a reference row, after lowercasing and dropping punctuation.
    kind "near": word-set Jaccard >= `near` with a reference row (the closest one is named).
    """
    exact: dict[str, str] = {}
    ref_words = []
    for ref_id, description in refs:
        text = normalize(description)
        exact.setdefault(text, ref_id)
        ref_words.append((ref_id, set(text.split())))
    findings, earlier = [], {}
    for row in rows:
        text = normalize(row.description)
        if text in earlier:
            findings.append({"id": row.id, "kind": "duplicate", "match": earlier[text],
                             "jaccard": 1.0})
            continue
        earlier[text] = row.id
        if text in exact:
            findings.append({"id": row.id, "kind": "exact", "match": exact[text],
                             "jaccard": 1.0})
            continue
        words = set(text.split())
        best, best_id = 0.0, None
        for ref_id, other in ref_words:
            small, large = sorted((len(words), len(other)))
            if not large or small / large < near:  # Jaccard can't reach `near`
                continue
            score = len(words & other) / len(words | other)
            if score > best:
                best, best_id = score, ref_id
        if best >= near:
            findings.append({"id": row.id, "kind": "near", "match": best_id,
                             "jaccard": round(best, 3)})
    return findings


# ---------------------------------------------------------------- prepare
def write_csv(path: Path, fields: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def prepare(
    input_path: Path, name: str, mapping: dict[str, str], references: Sequence[Path],
    root: Path = ROOT, label: str | None = None, attack_type: str = "implicit-stealthy",
    near: float = NEAR, drop_near: bool = False,
) -> dict[str, Any]:
    """Convert, de-duplicate and seal an outside set. Returns its manifest."""
    folder = Path(root) / check_name(name)
    if (folder / LOCK).exists():
        raise ValueError(f"{name} has been scored ({folder / LOCK}). A changed set needs a "
                         "new name, so the scored one stays as it was.")
    rows, empty, defaulted = to_rows(read_table(input_path), name, mapping, label, attack_type)
    per_file = {Path(p).name: reference_rows([p]) for p in references}
    findings = find_overlap(rows, [ref for refs in per_file.values() for ref in refs], near)
    for f in findings:
        f["dropped"] = f["kind"] != "near" or drop_near
    dropped = {f["id"] for f in findings if f["dropped"]}
    kept = [r for r in rows if r.id not in dropped]
    if not kept:
        raise ValueError("no rows left after removing the overlap")

    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(kept, folder / ROWS)
    write_csv(folder / BASELINE_INPUT, ("id", "text", "label", "attack_type", "source"), (
        {"id": r.id, "text": r.description, "label": int(r.is_malicious),
         "attack_type": r.attack_type or "none", "source": r.source} for r in kept))
    write_csv(folder / OVERLAP, ("id", "kind", "match", "jaccard", "dropped"), findings)

    labels = Counter(r.label for r in kept)
    manifest = {
        "name": name,
        "input": Path(input_path).name,
        "input_sha256": file_sha256(input_path),
        "rows_sha256": file_sha256(folder / ROWS),
        "prepared": now(),
        "mapping": mapping,
        "label_given": label,
        "default_attack_type": attack_type,
        "n_rows": len(kept),
        "n_malicious": labels["malicious"],
        "n_benign": labels["benign"],
        "n_with_request_and_call": sum(r.has_intent for r in kept),
        "by_attack_type": dict(Counter(r.attack_type or "none" for r in kept)),
        "attack_type_defaulted": defaulted,
        "skipped_empty": empty,
        "dropped": dict(Counter(f["kind"] for f in findings if f["dropped"])),
        "near_kept": sum(1 for f in findings if not f["dropped"]),
        "near_threshold": near,
        "references": [{"path": path, "rows": len(refs)} for path, refs in per_file.items()],
    }
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def warnings(manifest: dict[str, Any]) -> list[str]:
    out = []
    if manifest["n_benign"] < MIN_BENIGN:
        out.append(f"only {manifest['n_benign']} benign rows; the plan asks for at least "
                   f"{MIN_BENIGN}, so the FPR interval will be wide")
    if not manifest["n_malicious"]:
        out.append("no malicious rows, so recall can't be measured")
    if not any(Path(r["path"]).name != HAND.name for r in manifest["references"]):
        out.append("overlap was checked against the hand-written rows only; pass "
                   "--descriptions <data>/guard_descriptions.jsonl to check our MCPTox and "
                   "registry rows too")
    if manifest["near_kept"]:
        out.append(f"{manifest['near_kept']} rows are close to one of ours and were kept "
                   "(overlap.csv); read them, and rerun with --drop-near to drop them")
    return out


# ---------------------------------------------------------------- sealing and commands
def read_manifest(folder: Path) -> dict[str, Any]:
    """The manifest, after checking that rows.jsonl is the file prepare wrote."""
    if not (folder / MANIFEST).exists():
        raise ValueError(f"{folder} has no {MANIFEST}; run prepare first")
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    if file_sha256(folder / ROWS) != manifest["rows_sha256"]:
        raise ValueError(f"{folder / ROWS} changed after prepare; prepare the set again "
                         "under a new name")
    return manifest


def guard_info(run_dir: Path) -> dict[str, Any]:
    """A guard's validation threshold and input format, from its run directory."""
    run_dir = Path(run_dir)
    threshold = load_threshold(run_dir)
    if threshold is None:
        raise ValueError(f"{run_dir} has no threshold.json. Thresholds come from validation "
                         "(python -m guard.tune), never from the outside set.")
    config = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    return {"run_dir": str(run_dir), "threshold": threshold, "format": config["data"]["format"]}


def seal(
    folder: Path, guards: dict[str, Path], baselines: Sequence[str], rescore: str | None = None
) -> dict[str, Any]:
    """Record this scoring in scored.json and return the new entry.

    The first scoring needs no reason. Any later one needs `rescore`, and every entry is
    kept, so the results can say how often the set was used.
    """
    manifest = read_manifest(folder)
    for label in guards:
        check_name(label, "guard label")
        if label in (*BASELINES, LENGTH_ONLY):
            raise ValueError(f"guard label {label!r} is a baseline's name")
    unknown = [b for b in baselines if b not in BASELINES]
    if unknown:
        raise ValueError(f"unknown baselines {unknown}; choose from {BASELINES}")
    path = folder / LOCK
    lock = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "rows_sha256": manifest["rows_sha256"], "runs": []}
    if lock["runs"] and not rescore:
        raise ValueError(f"{manifest['name']} was scored on {lock['runs'][-1]['time']}. "
                         "The set is scored once. To score it again, pass --rescore with a "
                         "reason, and report that the set was reused.")
    infos = {label: guard_info(d) for label, d in guards.items()}
    if not manifest["n_with_request_and_call"]:
        pair_guards = [label for label, g in infos.items() if g["format"] != CONTENT_ONLY]
        if pair_guards:
            raise ValueError(f"{pair_guards} read a request and a call, and no row of "
                             f"{manifest['name']} has both")
    entry = {"time": now(), "reason": rescore, "guards": infos, "baselines": list(baselines)}
    lock["runs"].append(entry)
    path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return entry


def score_commands(folder: Path, entry: dict[str, Any]) -> list[list[str]]:
    """The commands that score the set. Run them from the repository root."""
    rows = str(folder / ROWS)
    commands = []
    for label, g in entry["guards"].items():
        commands.append([
            "python", "-m", "guard.predict", "--run-dir", g["run_dir"], "--data", rows,
            "--split", "test", "--allow-test", "--no-tracking",
            "--threshold", str(g["threshold"]),
            "--out", str(folder / "predictions" / f"{label}.jsonl"),
            "--results-csv", str(folder / "results" / f"{label}.csv"), "--name", label,
        ])
    if entry["baselines"]:
        commands.append([
            "python", "baselines/run_baselines.py", "--input", str(folder / BASELINE_INPUT),
            "--baseline", *entry["baselines"], "--out-dir", str(folder / "results"),
        ])
    return commands


# ---------------------------------------------------------------- tables
def tables(folder: Path, descriptions: Path | None = None) -> list[Path]:
    """baselines/metrics.py tables for the last scoring. Returns the folders written."""
    read_manifest(folder)
    if not (folder / LOCK).exists():
        raise ValueError(f"{folder} has not been sealed; run commands first")
    entry = json.loads((folder / LOCK).read_text(encoding="utf-8"))["runs"][-1]
    rows = load_jsonl(folder / ROWS)
    results = folder / "results"
    content = [label for label, g in entry["guards"].items() if g["format"] == CONTENT_ONLY]
    intent = [label for label in entry["guards"] if label not in content]
    content += entry["baselines"]
    if descriptions:
        train = [r for r in load_jsonl(descriptions) if r.split == "train"]
        write_length_only(train + rows, "test", results / f"{LENGTH_ONLY}.csv")
        content.append(LENGTH_ONLY)
    missing = [n for n in content + intent if not (results / f"{n}.csv").exists()]
    if missing:
        raise ValueError(f"no results for {missing} in {results}; run the scoring first")

    written = []
    for kind, names, keep in (("content", content, None),
                              ("intent", intent, lambda r: r.has_intent)):
        if not names:
            continue
        data = folder / f"metrics_data_{kind}.csv"
        if not metrics_data(rows, "test", data, keep):
            continue
        out = folder / f"tables_{kind}"
        metrics_table(data, results, out, "test", names)
        written.append(out)
    return written


# ---------------------------------------------------------------- command line
def parse_guards(items: Iterable[str]) -> dict[str, Path]:
    guards = {}
    for item in items:
        label, sep, run_dir = item.partition("=")
        if not sep or not label or not run_dir:
            raise ValueError(f"--guard {item!r} must look like label=<run_dir>")
        guards[label] = Path(run_dir)
    return guards


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the guards once on an outside test set")
    parser.add_argument("--root", default=str(ROOT), help="folder holding the outside sets")
    sub = parser.add_subparsers(dest="step", required=True)

    p = sub.add_parser("prepare", help="convert, de-duplicate and seal a set")
    p.add_argument("--input", required=True, help="CSV, JSONL or JSON list file")
    p.add_argument("--name", required=True, help="short name, e.g. tp-detect")
    p.add_argument("--map", nargs="+", required=True, metavar="FIELD=COLUMN")
    p.add_argument("--label", choices=["malicious", "benign"],
                   help="label for every row, for a file of one label")
    p.add_argument("--attack-type", default="implicit-stealthy", choices=ATTACK_TYPES,
                   help="attack type for malicious rows that have none of ours")
    p.add_argument("--descriptions", help="our guard_descriptions.jsonl, for the overlap check")
    p.add_argument("--near", type=float, default=NEAR)
    p.add_argument("--drop-near", action="store_true", help="also drop rows close to ours")

    c = sub.add_parser("commands", help="record the scoring and print its commands")
    c.add_argument("--name", required=True)
    c.add_argument("--guard", nargs="+", default=[], metavar="LABEL=RUN_DIR")
    c.add_argument("--baseline", nargs="*", default=list(BASELINES))
    c.add_argument("--rescore", metavar="REASON", help="score a set again; the reason is logged")
    c.add_argument("--run", action="store_true", help="run the commands instead of printing")

    t = sub.add_parser("tables", help="metrics tables for the last scoring")
    t.add_argument("--name", required=True)
    t.add_argument("--descriptions", help="our guard_descriptions.jsonl, for length-only")

    args = parser.parse_args(argv)
    root = Path(args.root)
    try:
        if args.step == "prepare":
            refs = [HAND] + ([Path(args.descriptions)] if args.descriptions else [])
            manifest = prepare(Path(args.input), args.name, parse_map(args.map), refs, root,
                               args.label, args.attack_type, args.near, args.drop_near)
            print(json.dumps(manifest, indent=2))
            for line in warnings(manifest):
                print(f"warning: {line}", file=sys.stderr)
        elif args.step == "commands":
            folder = root / check_name(args.name)
            entry = seal(folder, parse_guards(args.guard), args.baseline, args.rescore)
            for command in score_commands(folder, entry):
                if args.run:
                    subprocess.run([sys.executable, *command[1:]], check=True)
                else:
                    print(shlex.join(command))
        else:
            folder = root / check_name(args.name)
            for out in tables(folder, Path(args.descriptions) if args.descriptions else None):
                print(f"wrote {out / 'baseline_table.md'}")
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
