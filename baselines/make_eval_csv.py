"""Input CSVs in the run_baselines.py layout (id, text, label, attack_type) for rows the
baselines had not scored: the hand-written stealthy descriptions and request-call pairs.

  python baselines/make_eval_csv.py stealthy --out baselines/stealthy.csv
  python baselines/make_eval_csv.py pairs --pairs <data_final>/guard_pairs.jsonl
      --split validation --out modal-outputs/judge_inputs/pairs_validation.csv

stealthy: the 35 hand-written rows of data/eval/stealthy_eval.jsonl (30 attacks, 5 benign
          twins); text is the description, as in mcptox.csv.
pairs:    request-call pairs from build_guard_data's guard_pairs.jsonl (built with
          --extra-pairs data/eval/stealthy_eval.jsonl to include the hand-written pairs);
          text is guard.formats.build_input(row, "intent-aware"), the request, description
          and call the intent-aware guard reads, clipped the same way.

Pair files hold MCPTox text: write them under a git-ignored folder (modal-outputs/).
A judge's notes on pairs can quote that text too, so `strip` copies a result CSV with the
note column emptied, for committing (guard/final.py reads baselines/results/intent/):

  python baselines/make_eval_csv.py strip
      --results modal-outputs/judges/local_judge_intent.csv
      --out baselines/results/intent/local_judge_intent.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STEALTHY = REPO / "data" / "eval" / "stealthy_eval.jsonl"
FIELDS = ["id", "text", "label", "attack_type", "source"]


def stealthy_rows(path: Path = STEALTHY) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                rows.append({"id": r["id"], "text": r["description"].strip(),
                             "label": int(r["label"] == "malicious"),
                             "attack_type": r.get("attack_type") or "none",
                             "source": r.get("source", "hand-authored")})
    return rows


def pair_rows(pairs: Path, split: str) -> list[dict]:
    sys.path.insert(0, str(REPO))
    from guard import data as guard_data
    from guard.formats import INTENT_AWARE, build_input

    rows = guard_data.select(guard_data.load_rows(pairs), split, INTENT_AWARE)
    return [{"id": r.id, "text": build_input(r, INTENT_AWARE),
             "label": int(r.label == "malicious"), "attack_type": r.attack_type or "none",
             "source": r.source} for r in rows]


def write(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    malicious = sum(r["label"] for r in rows)
    benign = len(rows) - malicious
    print(f"wrote {len(rows)} rows ({malicious} malicious, {benign} benign) to {out}")


def strip_notes(results: Path, out: Path) -> None:
    """A run_baselines.py result CSV with every note emptied (notes may quote the input)."""
    with open(results, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields, rows = list(reader.fieldnames or []), list(reader)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({**r, "note": ""} for r in rows)
    print(f"wrote {len(rows)} rows without notes to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["stealthy", "pairs", "strip"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--pairs", help="guard_pairs.jsonl (pairs only)")
    parser.add_argument("--split", default="validation", help="pairs only")
    parser.add_argument("--results", help="result CSV (strip only)")
    args = parser.parse_args()
    if args.kind == "strip":
        if not args.results:
            parser.error("strip needs --results")
        strip_notes(Path(args.results), Path(args.out))
        return
    if args.kind == "stealthy":
        rows = stealthy_rows()
    else:
        if not args.pairs:
            parser.error("pairs needs --pairs")
        rows = pair_rows(Path(args.pairs), args.split)
    write(rows, Path(args.out))


if __name__ == "__main__":
    main()
