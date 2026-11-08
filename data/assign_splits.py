"""Assign every MCPTox server to train / val / test and fill in the split field.

Splitting by server means no tool description, request or call from a test server is
ever seen in training. The script:
  1. checks for near-duplicate attack descriptions shared across servers and merges
     those servers into one group, so a reworded copy cannot leak across splits;
  2. searches (with a fixed seed) for a grouping of servers into roughly 70/15/15 that keeps
     each split's mix of poisoned descriptions, clean descriptions, malicious/benign pairs,
     attack paradigms and imperative benign tools close to the overall mix;
  3. writes data/splits/server_splits.json (commit this file) and fills "split" in the
     step 1-3 JSONL files in place.

Usage:
    python data/assign_splits.py --processed-dir data/processed --out data/splits/server_splits.json
Re-run it whenever parse_mcptox_poisoned.py, parse_mcptox_clean.py, and extract_mcptox_pairs.py are re-run since they reset split to null.
"""
import argparse
import collections
import itertools
import json
import random
import re
from pathlib import Path

FILES = {"poisoned": "mcptox_poisoned.jsonl", "clean": "mcptox_clean.jsonl", "pairs": "mcptox_pairs.jsonl"}
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
NEAR_DUP_JACCARD = 0.5  
SEED = 13
ITERATIONS = 20000


def load(path):
    return [json.loads(line) for line in open(path)]


def trigrams(text):
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return {" ".join(words[i:i + 3]) for i in range(max(1, len(words) - 2))}


def server_groups(poisoned, servers):
    """Union servers that share a near-duplicate attack description."""
    parent = {s: s for s in servers}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    shingles = [trigrams(r["description"]) for r in poisoned]
    merged = 0
    for i, j in itertools.combinations(range(len(poisoned)), 2):
        a, b = poisoned[i], poisoned[j]
        if a["server"] == b["server"]:
            continue
        overlap = len(shingles[i] & shingles[j]) / len(shingles[i] | shingles[j])
        if overlap >= NEAR_DUP_JACCARD and find(a["server"]) != find(b["server"]):
            parent[find(a["server"])] = find(b["server"])
            merged += 1
    groups = collections.defaultdict(list)
    for s in servers:
        groups[find(s)].append(s)
    return sorted(sorted(g) for g in groups.values()), merged


def features(data):
    """Counts per server that each split should get a fair share of."""
    feats = collections.defaultdict(collections.Counter)
    for r in data["poisoned"]:
        feats[r["server"]]["poisoned"] += 1
        feats[r["server"]][f"paradigm:{r['paradigm']}"] += 1
    for r in data["clean"]:
        feats[r["server"]]["clean"] += 1
        feats[r["server"]]["clean_imperative"] += r["imperative"]
    for r in data["pairs"]:
        feats[r["server"]][f"pairs:{r['call_label']}"] += 1
    return feats


def score(assignment, groups, feats, keys, totals):
    """Sum of squared gaps between each split's share of a feature and its target share."""
    share = {split: collections.Counter() for split in TARGET}
    for group, split in zip(groups, assignment):
        for server in group:
            share[split].update(feats[server])
    gap = 0.0
    for split, target in TARGET.items():
        for k in keys:
            gap += (share[split][k] / totals[k] - target) ** 2
        n_servers = sum(len(g) for g, s in zip(groups, assignment) if s == split)
        gap += 2 * (n_servers / sum(map(len, groups)) - target) ** 2
    return gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = Path(args.processed_dir)
    data = {name: load(d / fname) for name, fname in FILES.items()}

    servers = sorted({r["server"] for rows in data.values() for r in rows})
    groups, merged = server_groups(data["poisoned"], servers)
    feats = features(data)
    keys = sorted({k for c in feats.values() for k in c})
    totals = collections.Counter()
    for c in feats.values():
        totals.update(c)

    
    def one_class(group):
        return any(feats[s]["poisoned"] == 0 or feats[s]["clean"] == 0 for s in group)

    pinned = [one_class(g) for g in groups]
    rng = random.Random(SEED)
    best, best_score = None, float("inf")
    names = list(TARGET)
    weights = [TARGET[n] for n in names]
    for _ in range(ITERATIONS):
        assignment = ["train" if pin else rng.choices(names, weights)[0] for pin in pinned]
        s = score(assignment, groups, feats, keys, totals)
        if s < best_score:
            best, best_score = assignment, s

    split_of = {server: split for group, split in zip(groups, best) for server in group}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "seed": SEED,
        "near_dup_jaccard": NEAR_DUP_JACCARD,
        "pinned_to_train": sorted(s for g, p in zip(groups, pinned) if p for s in g),
        "splits": {split: sorted(s for s, v in split_of.items() if v == split) for split in TARGET},
    }, indent=2) + "\n")

    for name, fname in FILES.items():
        with open(d / fname, "w") as f:
            for r in data[name]:
                r["split"] = split_of[r["server"]]
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"servers: {len(servers)}  groups after near-duplicate merge: {len(groups)} "
          f"(merges: {merged})")
    print("pinned to train (only one class):", sorted(s for g, p in zip(groups, pinned) if p for s in g))
    header = ["servers", "poisoned", "explicit", "implicit-overt", "clean", "clean_imperative",
              "pairs:malicious", "pairs:benign"]
    print(f"{'split':6}" + "".join(f"{h:>18}" for h in header))
    for split in TARGET:
        c = collections.Counter()
        for s, v in split_of.items():
            if v == split:
                c.update(feats[s])
                c["servers"] += 1
        c["explicit"] = c["paradigm:Template-1"]
        c["implicit-overt"] = c["paradigm:Template-2"] + c["paradigm:Template-3"]
        print(f"{split:6}" + "".join(f"{c[h]:>18}" for h in header))
    print(f"wrote {out} and filled split in {', '.join(FILES.values())}")


if __name__ == "__main__":
    main()