import json

from guard.extras import holdout_row, main, zeroshot_rows


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def rec(i, label, score):
    return {"id": i, "label": label, "score": score}


def test_zeroshot_rows_compare_the_two_versions(tmp_path):
    zs = write(tmp_path / "zs.jsonl", [rec("a", "malicious", 0.4), rec("b", "benign", 0.6)])
    ft = write(tmp_path / "ft.jsonl", [rec("a", "malicious", 0.9), rec("b", "benign", 0.1)])
    rows = zeroshot_rows("run", zs, ft)
    assert [r["version"] for r in rows] == ["zero-shot", "fine-tuned"]
    assert rows[0]["auroc"] == 0.0 and rows[1]["auroc"] == 1.0
    assert rows[1]["f1_rule"] == 1.0


def test_holdout_threshold_never_sees_the_held_out_template(tmp_path):
    poisoned = write(tmp_path / "poisoned.jsonl", [
        {"id": "t3", "paradigm": "Template-3"}, {"id": "t2", "paradigm": "Template-2"},
        {"id": "t3-train", "paradigm": "Template-3"}])
    val = write(tmp_path / "val.jsonl", [
        rec("t3", "malicious", 0.3), rec("t2", "malicious", 0.9),
        rec("b1", "benign", 0.1), rec("b2", "benign", 0.2)])
    train = write(tmp_path / "train.jsonl", [rec("t3-train", "malicious", 0.95)])
    of = {"t3": "Template-3", "t2": "Template-2", "t3-train": "Template-3"}
    row = holdout_row("held", val, "Template-3", of, train)
    assert 0.2 < row["threshold"] <= 0.9  # picked on t2, b1, b2 only
    assert row["val_caught"] == (0, 1) and row["other_caught"] == (1, 1)
    assert row["train_caught"] == (1, 1) and row["fpr"] == 0.0
    main(["holdout", "--poisoned", str(poisoned), "--paradigm", "Template-3",
          "--full", str(val), "--heldout", str(val), "--heldout-train", str(train),
          "--out", str(tmp_path / "out.md")])
    assert "Template-3 validation" in (tmp_path / "out.md").read_text(encoding="utf-8")
