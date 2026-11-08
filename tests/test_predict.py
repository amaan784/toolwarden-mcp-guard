import math

import pytest

from guard.dummy_data import make_dummy_rows
from guard.predict import main, prediction_records, sanity_summary, two_way_probability


def test_two_way_probability_matches_softmax():
    m, b = 2.0, -1.0
    expected = math.exp(m) / (math.exp(m) + math.exp(b))
    assert two_way_probability(m, b) == pytest.approx(expected)
    assert two_way_probability(0.0, 0.0) == pytest.approx(0.5)


def test_two_way_probability_is_stable_for_large_logits():
    assert two_way_probability(1000.0, -1000.0) == pytest.approx(1.0)
    assert two_way_probability(-1000.0, 1000.0) == pytest.approx(0.0)


def test_prediction_records_apply_threshold():
    rows = make_dummy_rows(n_servers=3, per_server=2)[:2]  # benign, malicious
    records = prediction_records(rows, [0.7, 0.3], threshold=0.6)
    assert [r["pred"] for r in records] == ["malicious", "benign"]
    assert records[1]["attack_type"] == rows[1].attack_type
    assert set(records[0]) == {
        "id", "server", "label", "attack_type", "score", "pred", "threshold"
    }
    with pytest.raises(ValueError, match="scores"):
        prediction_records(rows, [0.1], threshold=0.5)


def test_sanity_summary_counts_confusion_cells():
    records = [
        {"label": "malicious", "pred": "malicious"},
        {"label": "malicious", "pred": "benign"},
        {"label": "benign", "pred": "malicious"},
        {"label": "benign", "pred": "benign"},
        {"label": "benign", "pred": "benign"},
    ]
    summary = sanity_summary(records)
    assert (summary["tp"], summary["fn"], summary["fp"], summary["tn"]) == (1, 1, 1, 2)
    assert summary["accuracy"] == pytest.approx(0.6)


def test_cli_refuses_test_split_without_flag(capsys):
    with pytest.raises(SystemExit):
        main(["--run-dir", "unused", "--split", "test"])
    assert "Dec 3" in capsys.readouterr().err
