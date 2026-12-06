import csv
import json
from dataclasses import replace

import pytest

from data.schema import ToolRow, write_jsonl
from guard.final import distinct_pairs, guard_runs, main, metrics_data
from guard.predict import RESULTS_FIELDS

BASELINES = ("regex", "promptguard", "local_judge", "api_judge")


def row(i, label, split, source="mcptox", pair=False):
    return ToolRow(
        id=f"{'p' if pair else 'd'}{i}" if source != "hand-authored" else f"hand-{i}",
        server=f"s{i}", tool_name="t",
        description="x" * (300 + i if label == "malicious" else 40 + i), label=label,
        attack_type=(("implicit-stealthy" if source == "hand-authored" else "implicit-overt")
                     if label == "malicious" else None),
        user_request="do it" if pair else None,
        proposed_call={"tool": "t", "arguments": {}} if pair else None,
        source=source, split=split,
    )


def write_results(path, rows, name, flag):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULTS_FIELDS)
        writer.writeheader()
        for r in rows:
            pred = int(flag(r))
            writer.writerow({"id": r.id, "attack_type": r.attack_type or "none",
                             "label": int(r.is_malicious), "score": pred, "pred": pred,
                             "baseline": name, "latency_s": "", "ok": 1, "note": ""})


@pytest.fixture
def scored(tmp_path):
    """A tiny scored test split: 10 MCPTox + 3 hand-written descriptions, 8 pairs."""
    train = [row(i, label, "train") for i, label in enumerate(["benign", "malicious"] * 10)]
    mcptox = [row(100 + i, label, "test") for i, label in enumerate(["benign", "malicious"] * 5)]
    hand = [row(1, "malicious", "test", "hand-authored"), row(2, "malicious", "test",
            "hand-authored"), row(3, "benign", "test", "hand-authored")]
    pairs = [row(200 + i, label, "test", pair=True)
             for i, label in enumerate(["benign", "malicious"] * 4)]
    pairs.append(replace(pairs[1], id="p-copy"))  # the same pair under a second id
    write_jsonl(train + mcptox + hand, tmp_path / "guard_descriptions.jsonl")
    write_jsonl(pairs, tmp_path / "guard_pairs.jsonl")
    with open(tmp_path / "mcptox.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "text", "label", "attack_type", "split", "paradigm",
                         "security_risk"])
        for r in train + mcptox:
            writer.writerow([r.id, "text, with a comma", int(r.is_malicious),
                             r.attack_type or "none", r.split, "Template-1", "risk"])
    baselines = tmp_path / "baselines"
    baselines.mkdir()
    for name in BASELINES:  # baselines score every MCPTox row and miss every attack;
        # regex and promptguard also scored the hand-written rows (and flag them all)
        extra = hand if name in ("regex", "promptguard") else []
        write_results(baselines / f"{name}.csv", train + mcptox + extra, name,
                      lambda r: r.source == "hand-authored")
    (baselines / "intent").mkdir()  # an intent-aware judge that flags every pair
    write_results(baselines / "intent" / "local_judge_intent.csv", pairs, "local_judge_intent",
                  lambda r: True)
    root = tmp_path / "final" / "test"
    (root / "results").mkdir(parents=True)
    # The guard catches every attack but the hand-written one with id hand-2.
    write_results(root / "results" / "qwen3-0.6b-content-v1.csv", mcptox + hand,
                  "qwen3-0.6b-content-v1", lambda r: r.is_malicious and r.id != "hand-2")
    write_results(root / "results" / "qwen3-0.6b-content-v1-s1.csv", mcptox + hand,
                  "qwen3-0.6b-content-v1-s1", lambda r: r.is_malicious)
    write_results(root / "results" / "qwen3-1.7b-intent-v1.csv", pairs,
                  "qwen3-1.7b-intent-v1", lambda r: r.is_malicious)
    return tmp_path, root


def overall(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return {r["baseline"]: r for r in csv.DictReader(handle)}


def test_metrics_data_has_no_text_and_maps_split_names(tmp_path):
    rows = [row(1, "malicious", "validation"), row(2, "benign", "validation"),
            row(3, "benign", "train")]
    assert metrics_data(rows, "validation", tmp_path / "d.csv") == 2
    with open(tmp_path / "d.csv", encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    assert [r["split"] for r in written] == ["val", "val"]
    assert [r["label"] for r in written] == ["1", "0"]
    assert "description" not in written[0] and "text" not in written[0]


def test_distinct_pairs_counts_a_repeated_pair_once():
    a = row(1, "malicious", "test", pair=True)
    rows = [a, replace(a, id="p1-copy"), row(2, "benign", "test", pair=True),
            replace(a, id="p1-val", split="validation"),  # same pair, other split: kept
            replace(a, id="p1-benign", label="benign", attack_type=None)]  # label differs: kept
    assert [r.id for r in distinct_pairs(rows)] == ["p1", "p2", "p1-val", "p1-benign"]


def test_guard_runs_are_told_apart_by_their_ids(scored):
    tmp_path, root = scored
    ids = {json.loads(line)["id"]
           for line in open(tmp_path / "guard_descriptions.jsonl", encoding="utf-8")}
    content, intent = guard_runs(root / "results", ids)
    assert content == ["qwen3-0.6b-content-v1-s1", "qwen3-0.6b-content-v1"]
    assert intent == ["qwen3-1.7b-intent-v1"]
    (root / "results" / "local_judge_intent.csv").write_text("id,label,pred\n", "utf-8")
    assert guard_runs(root / "results", ids)[1] == ["qwen3-1.7b-intent-v1"]  # a baseline


def test_final_tables(scored):
    tmp_path, root = scored
    main(["--root", str(root), "--split", "test",
          "--descriptions", str(tmp_path / "guard_descriptions.jsonl"),
          "--pairs", str(tmp_path / "guard_pairs.jsonl"), "--mcptox", str(tmp_path / "mcptox.csv"),
          "--baselines-dir", str(tmp_path / "baselines")])
    # MCPTox rows only (two baselines did not score the hand-written rows).
    vs_baselines = overall(root / "tables_mcptox" / "overall_test.csv")
    assert set(vs_baselines) == {*BASELINES, "length_only", "qwen3-0.6b-content-v1",
                                 "qwen3-0.6b-content-v1-s1"}
    assert vs_baselines["qwen3-0.6b-content-v1"]["n_pos"] == "5"
    assert float(vs_baselines["regex"]["recall"]) == 0.0
    # Every description row, and the hand-written rows alone.
    every_row = overall(root / "tables_all" / "overall_test.csv")
    assert every_row["qwen3-0.6b-content-v1"]["n_pos"] == "7"
    # Only the baselines that scored every row are in the tables with hand-written rows.
    assert set(every_row) == {"regex", "promptguard", "length_only", "qwen3-0.6b-content-v1",
                              "qwen3-0.6b-content-v1-s1"}
    stealthy = overall(root / "tables_stealthy" / "overall_test.csv")
    assert float(stealthy["qwen3-0.6b-content-v1"]["recall"]) == 0.5
    assert float(stealthy["qwen3-0.6b-content-v1-s1"]["recall"]) == 1.0
    assert float(stealthy["regex"]["recall"]) == 1.0 and float(stealthy["regex"]["fpr"]) == 1.0
    assert "local_judge" not in stealthy and "api_judge" not in stealthy
    intent = overall(root / "tables_intent" / "overall_test.csv")
    assert intent["qwen3-1.7b-intent-v1"]["n_pos"] == "4"  # the copied pair counts once
    assert float(intent["local_judge_intent"]["fpr"]) == 1.0
    assert not (root / "tables_intent_stealthy").exists()  # no hand-written pairs here
    with open(root / "mcnemar.csv", encoding="utf-8", newline="") as handle:
        tests = list(csv.DictReader(handle))
    regex = next(t for t in tests if t["guard"] == "qwen3-0.6b-content-v1"
                 and t["baseline"] == "regex")
    assert (regex["n"], regex["guard_only"], regex["baseline_only"]) == ("10", "5", "0")
    with open(root / "seeds.csv", encoding="utf-8", newline="") as handle:
        seeds = {r["group"]: r for r in csv.DictReader(handle)}
    assert float(seeds["qwen3-0.6b-content-v1"]["stealthy_recall_mean"]) == 0.75
    assert "qwen3-0.6b-content-v1 (test)" in (root / "length_bins.md").read_text("utf-8")
