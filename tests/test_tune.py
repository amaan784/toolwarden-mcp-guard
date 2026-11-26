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
    choice = pick_threshold(ROWS, max_fpr=0.05)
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
    choice = tune(run)
    assert load_threshold(run) == pytest.approx(choice["threshold"])
    main(["--run-dir", str(run), "--results-dir", str(tmp_path / "results")])
    assert "recall 1.000, FPR 0.050" in capsys.readouterr().out
    assert (tmp_path / "results" / "qwen3-0.6b-content-v1-tuned.csv").exists()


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
