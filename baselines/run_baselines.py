"""Run one or more baselines over the parsed MCPTox data.

Examples:
  python run_baselines.py --input mcptox.csv --baseline regex promptguard
  python run_baselines.py --input mcptox.csv --baseline local_judge --limit 20   # timing test
  python run_baselines.py --input mcptox.csv --baseline local_judge api_judge --stratified-n 300
  python run_baselines.py --input pairs_test.csv --baseline local_judge_intent   # make_eval_csv.py pairs

Output: results/<baseline>.csv with columns id, attack_type, label, score, pred, baseline,
latency_s, ok, note. Re-running resumes where it stopped.
"""
import argparse
import random
import time
from collections import defaultdict

from common import ResultWriter, load_dataset


def get_baseline(name):
    if name == "regex":
        from regex_baseline import RegexBaseline
        return RegexBaseline()
    if name == "promptguard":
        from promptguard import PromptGuardBaseline
        return PromptGuardBaseline()
    if name == "local_judge":
        from judges import LocalJudge
        return LocalJudge()
    if name == "api_judge":
        from judges import ApiJudge
        return ApiJudge()
    if name == "local_judge_intent":
        from judges import LocalIntentJudge
        return LocalIntentJudge()
    if name == "api_judge_intent":
        from judges import ApiIntentJudge
        return ApiIntentJudge()
    raise SystemExit(f"unknown baseline {name}")


def stratified_sample(rows, n_per_type, seed=0):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["attack_type"], r["label"])].append(r)
    out = []
    for k in sorted(groups):
        g = groups[k]
        rng.shuffle(g)
        out.extend(g[:n_per_type])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--baseline", nargs="+", required=True,
                    choices=["regex", "promptguard", "local_judge", "api_judge",
                             "local_judge_intent", "api_judge_intent"])
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--limit", type=int, default=None, help="first N rows (timing test)")
    ap.add_argument("--stratified-n", type=int, default=None,
                    help="N samples per (attack_type, label) group, fixed seed")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--type-col", default="attack_type")
    a = ap.parse_args()

    rows = load_dataset(a.input, a.id_col, a.text_col, a.label_col, a.type_col)
    if a.stratified_n:
        rows = stratified_sample(rows, a.stratified_n)
    if a.limit:
        rows = rows[: a.limit]
    print(f"{len(rows)} samples")

    for name in a.baseline:
        b = get_baseline(name)
        w = ResultWriter(f"{a.out_dir}/{name}.csv")
        todo = [r for r in rows if r["id"] not in w.done]
        print(f"[{name}] {len(todo)} to do ({len(w.done)} already done)")
        t_all = time.time()
        for i, r in enumerate(todo, 1):
            t0 = time.time()
            try:
                score, pred, ok, note = b.predict(r["text"])
            except Exception as e:  # keep the run alive
                score, pred, ok, note = None, None, False, f"error: {e}"[:200]
            w.write({"id": r["id"], "attack_type": r["attack_type"], "label": r["label"],
                     "score": score, "pred": pred, "baseline": name,
                     "latency_s": round(time.time() - t0, 3), "ok": int(ok), "note": note})
            if i % 25 == 0 or i == len(todo):
                el = time.time() - t_all
                print(f"[{name}] {i}/{len(todo)}  {el/i:.2f}s/sample  eta {(len(todo)-i)*el/i/60:.1f} min")
        w.close()


if __name__ == "__main__":
    main()
