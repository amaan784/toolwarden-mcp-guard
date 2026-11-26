import csv
from collections import Counter

import pytest

from data.schema import ToolRow, write_jsonl
from guard.length import balance_by_length, bin_name, bin_table, length_baseline, main


def row(i, label, chars, split="train"):
    return ToolRow(
        id=f"r{i}", server=f"s{i % 3}", tool_name="t", description="x" * chars, label=label,
        attack_type="implicit-overt" if label == "malicious" else None, source="test",
        split=split,
    )


def test_bins_split_at_100_and_300_characters():
    assert bin_name(99).startswith("short") and bin_name(100).startswith("medium")
    assert bin_name(299).startswith("medium") and bin_name(300).startswith("long")


def test_balance_by_length_evens_labels_within_each_bin():
    # Short bin: 10 benign, 2 malicious. Long bin: 8 malicious, 2 benign.
    rows = ([row(i, "benign", 50) for i in range(10)]
            + [row(10 + i, "malicious", 50) for i in range(2)]
            + [row(20 + i, "malicious", 400) for i in range(8)]
            + [row(30 + i, "benign", 400) for i in range(2)])
    balanced = balance_by_length(rows, cap=3.0, seed=0)
    counts = Counter((bin_name(len(r.description)), r.label) for r in balanced)
    assert counts[(bin_name(50), "malicious")] == 6  # 2 x cap 3, still below 10 benign
    assert counts[(bin_name(400), "benign")] == 6
    assert counts[(bin_name(50), "benign")] == 10 and counts[(bin_name(400), "malicious")] == 8
    assert {r.id for r in rows} == {r.id for r in balanced}  # only repeats, nothing new or lost


def test_length_baseline_learns_length():
    rows = ([row(i, "benign", 40 + i) for i in range(20)]
            + [row(20 + i, "malicious", 300 + i) for i in range(20)]
            + [row(40, "benign", 45, "validation"), row(41, "malicious", 320, "validation")])
    records = length_baseline(rows, "validation")
    assert [r["id"] for r in records] == ["r40", "r41"]
    assert records[0]["score"] < 0.5 < records[1]["score"]


def test_bin_table_reports_recall_and_fpr_per_bin():
    rows = [row(1, "malicious", 50, "validation"), row(2, "malicious", 50, "validation"),
            row(3, "benign", 50, "validation"), row(4, "benign", 400, "validation")]
    results = {"r1": {"pred": "1"}, "r2": {"pred": "0"}, "r3": {"pred": "0"},
               "r4": {"pred": "malicious"}}
    short, long_ = bin_table(rows, results, "validation")
    assert (short["malicious"], short["recall"], short["benign"], short["fpr"]) == (2, 0.5, 1, 0.0)
    assert (long_["malicious"], long_["recall"], long_["fpr"]) == (0, None, 1.0)


def test_cli_baseline_writes_results_and_guards_test(tmp_path, capsys):
    rows = ([row(i, "benign", 40 + i) for i in range(10)]
            + [row(10 + i, "malicious", 300 + i) for i in range(10)]
            + [row(30, "benign", 45, "validation"), row(31, "malicious", 320, "validation")])
    write_jsonl(rows, tmp_path / "d.jsonl")
    out = tmp_path / "length_only.csv"
    main(["baseline", "--data", str(tmp_path / "d.jsonl"), "--results-csv", str(out)])
    with open(out, encoding="utf-8", newline="") as handle:
        assert {r["baseline"] for r in csv.DictReader(handle)} == {"length_only"}
    main(["bins", "--data", str(tmp_path / "d.jsonl"), "--results", str(out)])
    assert "length bin" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["baseline", "--data", str(tmp_path / "d.jsonl"), "--results-csv", str(out),
              "--split", "test"])
