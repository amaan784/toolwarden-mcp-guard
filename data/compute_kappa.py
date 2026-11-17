"""Compute Cohen's kappa between two annotators' labeling sheets.

Takes the two filled sheets (same id set, each with the `label` column completed), and reports:
  - 4-way kappa (benign / explicit / implicit-overt / implicit-stealthy)
  - binary kappa (malicious vs benign)
  - raw agreement and the list of disagreements to resolve with the labeling guide

No third-party dependencies, Cohen's kappa is computed directly.
"""
import argparse
import csv
from collections import Counter

VALID = {"benign", "explicit", "implicit-overt", "implicit-stealthy"}


def read_sheet(path):
    out = {}
    for row in csv.DictReader(open(path)):
        lab = (row.get("label") or "").strip()
        out[row["id"]] = lab
    return out


def cohen_kappa(pairs):
    """pairs: list of (label_a, label_b). Returns (kappa, observed_agreement)."""
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    a_counts = Counter(a for a, _ in pairs)
    b_counts = Counter(b for _, b in pairs)
    labels = set(a_counts) | set(b_counts)
    pe = sum((a_counts[l] / n) * (b_counts[l] / n) for l in labels)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return kappa, po


def interpret(k):
    for thr, word in [(0.8, "almost perfect"), (0.6, "substantial"),
                      (0.4, "moderate"), (0.2, "fair"), (0.0, "slight")]:
        if k >= thr:
            return word
    return "poor"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="annotator A's filled sheet")
    ap.add_argument("--b", required=True, help="annotator B's filled sheet")
    ap.add_argument("--out-disagreements", default=None)
    args = ap.parse_args()

    A, B = read_sheet(args.a), read_sheet(args.b)
    ids = sorted(set(A) & set(B))
    missing_a = [i for i in A if not A[i]]
    missing_b = [i for i in B if not B[i]]
    bad = [i for i in ids if A[i] not in VALID or B[i] not in VALID]
    if missing_a or missing_b:
        print(f"WARNING: unlabeled rows — A:{len(missing_a)} B:{len(missing_b)}")
    if bad:
        print(f"WARNING: {len(bad)} rows have a label outside {sorted(VALID)} (first few: {bad[:5]})")
    ids = [i for i in ids if A[i] in VALID and B[i] in VALID]

    four = [(A[i], B[i]) for i in ids]
    binr = [("malicious" if A[i] != "benign" else "benign",
             "malicious" if B[i] != "benign" else "benign") for i in ids]

    k4, po4 = cohen_kappa(four)
    k2, po2 = cohen_kappa(binr)
    print(f"\ncases compared: {len(ids)}")
    print(f"4-way   kappa = {k4:.3f} ({interpret(k4)}), raw agreement {po4:.1%}")
    print(f"binary  kappa = {k2:.3f} ({interpret(k2)}), raw agreement {po2:.1%}")

    dis = [(i, A[i], B[i]) for i in ids if A[i] != B[i]]
    print(f"\ndisagreements: {len(dis)} (resolve with the labeling guide)")
    for i, a, b in dis[:15]:
        print(f"  {i}: A={a:18} B={b}")
    if len(dis) > 15:
        print(f"  ... and {len(dis) - 15} more")
    if args.out_disagreements and dis:
        with open(args.out_disagreements, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "label_a", "label_b"])
            w.writerows(dis)
        print(f"\nwrote {args.out_disagreements}")


if __name__ == "__main__":
    main()