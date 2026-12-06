import json

import pytest

from guard.tune import load_threshold, main, pick_threshold, tune, with_threshold


def records(pairs):
    """(label, score) pairs as prediction records."""
    return [
        {"id": f"r{i}", "label": label, "attack_type": None, "score": score,
         "pred": "malicious" if score >= 0.5 else "benign", "threshold": 0.5}
        for i, (label, score) in enumerate(pairs)
    ]


# 20 benign rows (one scores high) and 5 malicious rows.
ROWS = records(
    [("benign", s / 100) for s in range(1, 20)] + [("benign", 0.95)]
    + [("malicious", s) for s in (0.4, 0.6, 0.8, 0.9, 0.99)]
)


def test_picks_highest_recall_within_the_fpr_cap():
    # FPR <= 5% of 20 benign allows exactly one false positive (the 0.95 benign row).
    choice = pick_threshold(ROWS, max_fpr=0.05, objective="recall")
    # Same decisions anywhere in (0.19, 0.4]: the threshold sits mid-gap.
    assert choice["threshold"] == pytest.approx(0.295)
    assert choice["metrics"]["recall"] == 1.0 and choice["metrics"]["fpr"] == 0.05


def test_stricter_cap_raises_the_threshold():
    choice = pick_threshold(ROWS, max_fpr=0.0)  # no false positive allowed
    assert choice["threshold"] == pytest.approx(0.97)  # between 0.95 benign and 0.99 attack
    assert choice["metrics"]["fpr"] == 0.0 and choice["metrics"]["recall"] == 0.2


def test_with_threshold_relabels_without_touching_scores():
    relabelled = with_threshold(ROWS, 0.85)
    assert [r["score"] for r in relabelled] == [r["score"] for r in ROWS]
    assert sum(r["pred"] == "malicious" for r in relabelled) == 3  # 0.9, 0.95, 0.99


def test_tune_writes_threshold_json_and_tuned_results(tmp_path, capsys):
    run = tmp_path / "qwen3-0.6b-content-v1"
    run.mkdir()
    with open(run / "predictions_validation.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in ROWS)
    assert load_threshold(run) is None
    choice = tune(run)  # default: the F1 rule, written to threshold.json
    assert choice["objective"] == "f1"
    assert load_threshold(run) == pytest.approx(choice["threshold"])
    main(["--run-dir", str(run), "--results-dir", str(tmp_path / "results")])
    assert "recall 1.000, FPR 0.050" in capsys.readouterr().out
    assert (tmp_path / "results" / "qwen3-0.6b-content-v1-tuned.csv").exists()
    # The recall rule goes to its own files and leaves threshold.json alone.
    main(["--run-dir", str(run), "--objective", "recall",
          "--results-dir", str(tmp_path / "results")])
    assert json.loads((run / "threshold_recall.json").read_text())["objective"] == "recall"
    assert json.loads((run / "threshold.json").read_text())["objective"] == "f1"
    assert (tmp_path / "results" / "qwen3-0.6b-content-v1-tuned-recall.csv").exists()


def test_missing_predictions_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="guard.predict"):
        tune(tmp_path)


def test_saturated_scores_get_a_threshold_with_margin():
    # Scores packed near 0 and 1, as fine-tuned guards produce: the lowest attack
    # scores 0.9998; the threshold should not sit on it.
    rows = records([("benign", 0.001), ("benign", 0.002), ("benign", 0.3),
                    ("malicious", 0.9998), ("malicious", 0.99999)])
    choice = pick_threshold(rows, max_fpr=0.05)
    assert choice["metrics"]["recall"] == 1.0 and choice["metrics"]["fpr"] == 0.0
    assert choice["threshold"] == pytest.approx((0.3 + 0.9998) / 2)


def test_f1_objective_does_not_chase_one_hard_attack():
    # One attack scores 0.3; catching it costs the 2 benign rows at 0.4 and 0.5 (FPR 5%,
    # still allowed). The recall rule takes that trade, the F1 rule does not.
    rows = records([("benign", 0.001 + i / 1e5) for i in range(38)]
                   + [("benign", 0.4), ("benign", 0.5), ("malicious", 0.3)]
                   + [("malicious", 0.95 + i / 1000) for i in range(9)])
    by_recall = pick_threshold(rows, 0.05, "recall")
    by_f1 = pick_threshold(rows, 0.05, "f1")
    assert (by_recall["metrics"]["recall"], by_recall["metrics"]["fpr"]) == (1.0, 0.05)
    assert (by_f1["metrics"]["recall"], by_f1["metrics"]["fpr"]) == (0.9, 0.0)
    assert by_f1["metrics"]["f1"] > by_recall["metrics"]["f1"]
    assert by_f1["objective"] == "f1" and 0.5 < by_f1["threshold"] < 0.95
    with pytest.raises(ValueError, match="objective"):
        pick_threshold(rows, 0.05, "precision")
