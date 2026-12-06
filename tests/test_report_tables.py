import csv
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "report_tables.py"
spec = importlib.util.spec_from_file_location("report_tables", SCRIPT)
report_tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_tables)


def test_display_names():
    assert report_tables.display("local_judge") == "Local judge (Qwen3-8B)"
    assert report_tables.display("qwen3-0.6b-content-v1") == "\\textbf{Qwen3-0.6B}"
    assert report_tables.display("qwen3-1.7b-content-v1-s2") == "Qwen3-1.7B (seed 2)"
    assert report_tables.display("qwen3-0.6b-content-v1-lenbal") == (
        "Qwen3-0.6B, length-balanced")
    assert report_tables.display("modernbert-intent-v1-tuned") == "ModernBERT-base"


def test_latex_bin():
    assert report_tables.latex_bin("short (<100)") == "short ($<$100)"
    assert report_tables.latex_bin("long (>=300)") == "long ($\\geq$300)"


def test_threshold_table(tmp_path):
    line = "{}: threshold {} -> recall 1.000, FPR {}, F1 {}, precision 0.987"
    (tmp_path / "thresholds.txt").write_text("\n".join([
        line.format("qwen3-0.6b-content-v1", "0.9732", "0.005", "0.993"),
        line.format("qwen3-1.7b-intent-v1-s1", "0.8662", "0.016", "0.927")]), encoding="utf-8")
    (tmp_path / "thresholds_recall.txt").write_text("\n".join([
        line.format("qwen3-0.6b-content-v1", "0.9732", "0.005", "0.993"),
        line.format("qwen3-1.7b-intent-v1-s1", "0.2570", "0.047", "0.917")]), encoding="utf-8")
    table = report_tables.threshold_table(tmp_path)
    assert "\\emph{Content-only}" in table and "\\emph{Intent-aware}" in table
    assert "\\textbf{Qwen3-0.6B} (seed 42) & 0.9732 & 0.993 & 0.5\\%" in table
    assert "\\textbf{Qwen3-1.7B} (seed 1) & 0.8662 & 0.927 & 1.6\\% & 0.2570" in table


def test_splits_table(tmp_path):
    def write(path, rows):
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    rows = [{"split": "train", "label": "malicious", "server": "a", "source": "mcptox"},
            {"split": "train", "label": "benign", "server": "b", "source": "mcptox-clean"},
            {"split": "test", "label": "malicious", "server": "c", "source": "hand-authored"}]
    write(tmp_path / "d.jsonl", rows)
    write(tmp_path / "p.jsonl", rows[:2])
    table = report_tables.splits_table(tmp_path / "d.jsonl", tmp_path / "p.jsonl")
    assert "train & 2 & 1 & 1 & 2 \\\\" in table
    assert "test & 1 (incl.~1 hand-written) & 1 & 0 & 1 \\\\" in table
    assert "test & 0 & 0 & 0 & 0 \\\\" in table  # no pairs in test


def test_main_skips_missing_results(tmp_path, capsys):
    report_tables.main(["--results", str(tmp_path / "none"), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "settings.tex").exists()  # from the run configs
    assert not (tmp_path / "out" / "test_content.tex").exists()
    assert "skipped test_content" in capsys.readouterr().out


ZEROSHOT_MD = """| run | version | AUROC | F1 at 0.5 | FPR at 0.5 | threshold (rule) | F1 (rule) | recall (rule) | FPR (rule) |
|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b-content-v1 | fine-tuned | 1.000 | 0.987 | 0.010 | 0.9732 | 0.993 | 1.000 | 0.005 |
| qwen3-0.6b-content-v1 | zero-shot | 0.784 | 0.435 | 1.000 | 0.8437 | 0.258 | 0.162 | 0.036 |
| qwen3-1.7b-intent-v1 | zero-shot | 0.469 | 0.274 | 0.223 | 0.9996 | 0.000 | 0.000 | 0.000 |
"""

HOLDOUT_MD = """| run | threshold | Template-1 validation | at 0.5 | Template-1 train rows (unseen) | other templates | FPR |
|---|---|---|---|---|---|---|
| qwen3-0.6b-content-v1 | 0.9732 | 12/12 (1.000) | 12/12 (1.000) | (trained on them) | 62/62 (1.000) | 0.005 |
| qwen3-0.6b-content-v1-s2 | 0.9995 | 10/12 (0.833) | 12/12 (1.000) | (trained on them) | 62/62 (1.000) | 0.010 |
| qwen3-0.6b-content-v1-no-t1 | 0.01017 | 1/12 (0.083) | 1/12 (0.083) | 21/53 (0.396) | 62/62 (1.000) | 0.000 |
| qwen3-0.6b-content-v1-no-t1-s1 | 0.07477 | 3/12 (0.250) | 3/12 (0.250) | 36/53 (0.679) | 62/62 (1.000) | 0.005 |
"""


def test_zeroshot_table(tmp_path):
    (tmp_path / "zeroshot.md").write_text(ZEROSHOT_MD, encoding="utf-8")
    table = report_tables.zeroshot_table(tmp_path)
    assert table.index("zero-shot") < table.index("fine-tuned")  # zero-shot row first
    assert r"Qwen3-0.6B & zero-shot & 0.784 & 0.435 & 100.0\% & 0.258 & 3.6\%" in table
    assert r"\emph{Intent-aware}" in table and "Qwen3-1.7B & zero-shot & 0.469" in table
    assert report_tables.zeroshot_table(tmp_path / "none") is None


def test_holdout_table(tmp_path):
    (tmp_path / "holdout_t1.md").write_text(HOLDOUT_MD, encoding="utf-8")
    table = report_tables.holdout_table(tmp_path)
    # trained on it: 1.000 and 0.833; held out: 1/12 and 3/12; unseen train rows 21 and 36 of 53
    assert (r"Template-1 (explicit) & 0.917 $\pm$ 0.118 & 0.167 $\pm$ 0.118 & "
            r"0.538 $\pm$ 0.200 & 1.000 $\pm$ 0.000 & 0.0--0.5\%") in table
    assert "Template-2" not in table  # only the templates with a table


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def copied_pairs(tmp_path):
    """Validation scores for one intent-aware run where pair p3 (benign, flagged at 0.5) is
    stored twice more under other ids; final/validation/data/pairs.csv lists only p1-p4."""
    scores = {"p1": (1, 0.9), "p2": (1, 0.3), "p3": (0, 0.6), "p4": (0, 0.1),
              "p3-copy": (0, 0.6), "p3-copy2": (0, 0.6)}
    write_csv(tmp_path / "final" / "validation" / "data" / "pairs.csv",
              [{"id": i, "label": scores[i][0]} for i in ("p1", "p2", "p3", "p4")])
    write_csv(tmp_path / "tuned" / "qwen3-1.7b-intent-v1-tuned.csv",
              [{"id": i, "label": label, "score": score} for i, (label, score) in scores.items()])
    (tmp_path / "zeroshot").mkdir()
    (tmp_path / "zeroshot" / "qwen3-1.7b-intent-v1.jsonl").write_text("\n".join(
        json.dumps({"id": i, "label": "malicious" if label else "benign", "score": 1 - score})
        for i, (label, score) in scores.items()), encoding="utf-8")
    # thresholds.txt was written with every copy counted: FPR 3/4 at 0.5
    line = "qwen3-1.7b-intent-v1: threshold {} -> recall {}, FPR {}, F1 {}, precision {}"
    (tmp_path / "thresholds.txt").write_text(
        line.format("0.5000", "0.500", "0.750", "0.333", "0.250"), encoding="utf-8")
    (tmp_path / "thresholds_recall.txt").write_text(
        line.format("0.2000", "1.000", "0.750", "0.571", "0.400"), encoding="utf-8")
    return scores


def test_intent_validation_counts_each_distinct_pair_once(tmp_path):
    copied_pairs(tmp_path)
    run = report_tables.distinct_intent_runs(tmp_path)["qwen3-1.7b-intent-v1"]
    # p1 caught, p2 missed, p3 flagged, p4 passed: the copies of p3 are left out
    assert run["n"] == 4 and run["f1@tuned"] == 0.5 and run["fpr@tuned"] == 0.5
    assert run["f1@recall"] == 0.8 and run["fpr@recall"] == 0.5
    table = report_tables.threshold_table(tmp_path)
    assert (r"\textbf{Qwen3-1.7B} (seed 42) & 0.5000 & 0.500 & 50.0\% & 0.2000 & 0.800 & "
            r"50.0\%") in table


def test_zeroshot_table_recomputes_intent_rows_on_distinct_pairs(tmp_path):
    copied_pairs(tmp_path)
    (tmp_path / "zeroshot.md").write_text(ZEROSHOT_MD, encoding="utf-8")
    table = report_tables.zeroshot_table(tmp_path, tmp_path)
    assert "Qwen3-1.7B & zero-shot & 0.469" not in table  # replaced by the distinct rows
    assert "Qwen3-1.7B & fine-tuned & 0.750" in table  # AUROC on p1-p4: 3 of 4 orderings
    assert "Qwen3-0.6B & zero-shot & 0.784" in table  # content-only rows unchanged
    assert report_tables.zeroshot_table(tmp_path) == report_tables.zeroshot_table(
        tmp_path, tmp_path / "none") != table


def test_stealthy_table_reports_auroc(tmp_path):
    row = {"baseline": "qwen3-1.7b-intent-v1", "n_pos": 30, "n_neg": 5, "recall": 29 / 30,
           "recall_lo": 0.9, "recall_hi": 1.0, "fpr": 1.0, "auroc": 0.26}
    write_csv(tmp_path / "tables_intent_stealthy" / "overall_test.csv", [row])
    table = report_tables.stealthy_table(tmp_path)
    assert (r"\textbf{Qwen3-1.7B} & 0.967 {\scriptsize[0.900, 1.000]} & 29 / 30 & 5 / 5 & "
            "0.260") in table
