import csv

import pytest

from guard.significance import main, mcnemar, read


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "label", "pred", "score"])
        writer.writeheader()
        writer.writerows({"id": i, "label": label, "pred": pred, "score": ""}
                         for i, label, pred in rows)


def test_counts_disagreements_and_exact_p_value():
    # A is right on all 10; B misses 8 of them -> 8 vs 0 discordant, p = 2 * 0.5**8.
    labels = [1] * 5 + [0] * 5
    a = {f"r{i}": (y, y) for i, y in enumerate(labels)}
    b = {f"r{i}": (y, 1 - y if i < 8 else y) for i, y in enumerate(labels)}
    result = mcnemar(a, b)
    assert (result["a_only"], result["b_only"], result["n"]) == (8, 0, 10)
    assert result["p_value"] == pytest.approx(2 * 0.5**8)


def test_identical_defenses_give_p_one():
    same = {"r1": (1, 1), "r2": (0, 1)}
    assert mcnemar(same, same)["p_value"] == 1.0


def test_only_shared_ids_count_and_labels_must_agree():
    a = {"r1": (1, 1), "r2": (0, 0)}
    assert mcnemar(a, {"r1": (1, 0), "r9": (0, 0)})["n"] == 1
    with pytest.raises(ValueError, match="disagree on labels"):
        mcnemar(a, {"r1": (0, 0)})
    with pytest.raises(ValueError, match="no row ids"):
        mcnemar(a, {"r9": (0, 0)})


def test_cli_reads_results_csvs(tmp_path, capsys):
    write(tmp_path / "guard.csv", [("r1", 1, 1), ("r2", 0, 0), ("r3", 1, 1)])
    write(tmp_path / "judge.csv", [("r1", 1, 0), ("r2", 0, 0), ("r3", 1, 1), ("r4", 0, 1)])
    assert read(tmp_path / "judge.csv")["r4"] == (0, 1)
    main(["--a", str(tmp_path / "guard.csv"), "--b", str(tmp_path / "judge.csv")])
    out = capsys.readouterr().out
    assert "| judge | 3 | 1.000 | 0.667 | 1 | 0 | 1.0000 |" in out
