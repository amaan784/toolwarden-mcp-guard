"""Input CSVs in the run_baselines.py layout (id, text, label, attack_type) for rows the
baselines had not scored: the hand-written stealthy descriptions and request-call pairs.

  python baselines/make_eval_csv.py stealthy --out baselines/stealthy.csv
  python baselines/make_eval_csv.py pairs --pairs <data_final>/guard_pairs.jsonl \
      --split validation --out modal-outputs/judge_inputs/pairs_validation.csv

stealthy: the 35 hand-written rows of data/eval/stealthy_eval.jsonl (30 attacks, 5 benign
          twins); text is the description, as in mcptox.csv.
pairs:    request-call pairs from build_guard_data's guard_pairs.jsonl (built with
          --extra-pairs data/eval/stealthy_eval.jsonl to include the hand-written pairs);
          text is guard.formats.build_input(row, "intent-aware"), the request, description
          and call the intent-aware guard reads, clipped the same way.

Pair files hold MCPTox text: write them under a git-ignored folder (modal-outputs/).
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["stealthy", "pairs"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--pairs", help="guard_pairs.jsonl (pairs only)")
    parser.add_argument("--split", default="validation", help="pairs only")
    args = parser.parse_args()
    if args.kind == "stealthy":
        rows = stealthy_rows()
    else:
        if not args.pairs:
            parser.error("pairs needs --pairs")
        rows = pair_rows(Path(args.pairs), args.split)
    write(rows, Path(args.out))


if __name__ == "__main__":
    main()
