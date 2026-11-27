"""Draw a 150-case blind labeling sheet for the Cohen's kappa check.

Pools rows from the dataset files, stratifies across the four classes (benign, explicit,
implicit-overt, implicit-stealthy) so agreement is measured on a real spread rather than a pile
of easy benigns, samples --n with a fixed seed, and writes:

  - a BLANK sheet (--out-sheet, CSV) with the label column empty: give an identical copy to each
    of the two annotators, who fill `label` with one of
    benign / explicit / implicit-overt / implicit-stealthy
  - a KEY file (--out-key, JSONL) with the dataset's existing labels, for reference only
    (do NOT look at it while labeling)

"""
import argparse
import csv
import json
import random
from pathlib import Path


def label_of(row):
    return "benign" if row["label"] == "benign" else row["attack_type"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out-sheet", required=True)
    ap.add_argument("--out-key", required=True)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    pool = []
    for f in args.files:
        for line in open(f):
            line = line.strip()
            if line:
                pool.append(json.loads(line))

    by_class = {}
    for r in pool:
        by_class.setdefault(label_of(r), []).append(r)
    classes = sorted(by_class)
    rng = random.Random(args.seed)

    target = args.n // len(classes)
    sample, leftover = [], []
    for c in classes:
        rows = by_class[c][:]
        rng.shuffle(rows)
        sample.extend(rows[:target])
        leftover.extend(rows[target:])
    rng.shuffle(leftover)
    sample.extend(leftover[:args.n - len(sample)])
    rng.shuffle(sample)

    Path(args.out_sheet).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_sheet, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "server", "tool_name", "description", "user_request", "proposed_call", "label"])
        for r in sample:
            pc = r.get("proposed_call")
            w.writerow([r["id"], r.get("server", ""), r.get("tool_name", ""), r["description"],
                        r.get("user_request") or "", json.dumps(pc) if pc else "", ""]) 

    with open(args.out_key, "w") as f:
        for r in sample:
            f.write(json.dumps({"id": r["id"], "label": label_of(r)}, ensure_ascii=False) + "\n")

    from collections import Counter
    print(f"sampled {len(sample)} cases from {len(pool)} pooled rows")
    print("class balance:", dict(Counter(label_of(r) for r in sample)))
    print(f"blank sheet: {args.out_sheet}  (give an identical copy to each annotator)")
    print(f"key (reference only): {args.out_key}")
    print("\nAllowed labels: benign / explicit / implicit-overt / implicit-stealthy")


if __name__ == "__main__":
    main()