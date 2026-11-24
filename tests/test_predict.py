import math

import pytest

from guard.dummy_data import make_dummy_rows
from guard.predict import (
    RESULTS_FIELDS,
    main,
    prediction_records,
    results_rows,
    sanity_summary,
    two_way_probability,
)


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
        {"label": "malicious", "pred": "malicious", "score": 0.9},
        {"label": "malicious", "pred": "benign", "score": 0.4},
        {"label": "benign", "pred": "malicious", "score": 0.6},
        {"label": "benign", "pred": "benign", "score": 0.2},
        {"label": "benign", "pred": "benign", "score": 0.1},
    ]
    summary = sanity_summary(records)
    assert (summary["tp"], summary["fn"], summary["fp"], summary["tn"]) == (1, 1, 1, 2)
    assert summary["accuracy"] == pytest.approx(0.6)
    assert summary["precision"] == pytest.approx(0.5)
    assert summary["recall"] == pytest.approx(0.5)
    assert summary["f1"] == pytest.approx(0.5)
    assert summary["fpr"] == pytest.approx(1 / 3)
    assert summary["auroc"] == pytest.approx(5 / 6)  # 5 of 6 pairs ranked right
    one_class = sanity_summary([{"label": "benign", "pred": "benign", "score": 0.1}])
    assert one_class["auroc"] is None


def test_results_rows_match_the_baselines_layout():
    rows = make_dummy_rows(n_servers=3, per_server=2)[:2]  # benign, malicious
    out = results_rows(prediction_records(rows, [0.7, 0.3], threshold=0.6), "guard-x")
    assert all(list(r) == RESULTS_FIELDS for r in out)
    assert [(r["label"], r["pred"]) for r in out] == [(0, 1), (1, 0)]
    assert out[0]["attack_type"] == "none" and out[1]["attack_type"] == rows[1].attack_type
    assert {r["baseline"] for r in out} == {"guard-x"} and out[0]["ok"] == 1


def test_cli_refuses_test_split_without_flag(capsys):
    with pytest.raises(SystemExit):
        main(["--run-dir", "unused", "--split", "test"])
    assert "Dec 3" in capsys.readouterr().err
