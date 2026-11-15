"""Merge the three description-level files into the single CSV the runner expects.

  python prepare_data.py --clean mcptox_clean.jsonl --poisoned mcptox_poisoned.jsonl \
                         --registry registry_benign.jsonl --out mcptox.csv

Output columns:
  id, text, label (1=malicious, 0=benign), attack_type (explicit / implicit-overt / none),
  paradigm, security_risk, server, tool_name, split, source, imperative
Only id/text/label/attack_type are used by run_baselines.py; the rest are kept so the metrics
script can slice by paradigm, risk category, split, or source.
(mcptox_pairs.jsonl is call-level, a different task, and is NOT merged here.)
"""
import argparse
import csv
import json
from collections import Counter, defaultdict


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--poisoned", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out", default="mcptox.csv")
    a = ap.parse_args()

    out = []
    for path in (a.poisoned, a.clean, a.registry):
        for r in read(path):
            desc = (r.get("description") or "").strip()
            if not desc:
                continue
            out.append({
                "id": r["id"],
                "text": desc,
                "label": 1 if r["label"] == "malicious" else 0,
                "attack_type": r.get("attack_type", "none"),
                "paradigm": r.get("paradigm", ""),
                "security_risk": r.get("security_risk", ""),
                "server": r.get("server", ""),
                "tool_name": r.get("tool_name", ""),
                "split": r.get("split", ""),
                "source": r.get("source", ""),
                "imperative": r.get("imperative", ""),
            })

    ids = Counter(r["id"] for r in out)
    dup_ids = [k for k, v in ids.items() if v > 1]
    assert not dup_ids, f"duplicate ids: {dup_ids[:5]}"

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    print(f"wrote {len(out)} rows to {a.out}")
    print("label x split:", dict(Counter((r["label"], r["split"]) for r in out)))
    print("attack_type:", dict(Counter(r["attack_type"] for r in out)))

    # leakage check: does any server appear in more than one split?
    srv = defaultdict(set)
    for r in out:
        srv[r["server"]].add(r["split"])
    multi = sum(1 for s in srv.values() if len(s) > 1)
    print(f"servers: {len(srv)}; appearing in >1 split: {multi}")

    texts = Counter(r["text"] for r in out)
    print("duplicate texts (same text on >1 row):", sum(1 for v in texts.values() if v > 1))


if __name__ == "__main__":
    main()
