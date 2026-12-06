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
    assert "Qwen3-0.6B & zero-shot & 0.784 & 0.435 & 100.0\% & 0.258 & 3.6\%" in table
    assert "\emph{Intent-aware}" in table and "Qwen3-1.7B & zero-shot & 0.469" in table
    assert report_tables.zeroshot_table(tmp_path / "none") is None


def test_holdout_table(tmp_path):
    (tmp_path / "holdout_t1.md").write_text(HOLDOUT_MD, encoding="utf-8")
    table = report_tables.holdout_table(tmp_path)
    # trained on it: 1.000 and 0.833; held out: 1/12 and 3/12; unseen train rows 21 and 36 of 53
    assert ("Template-1 (explicit) & 0.917 $\pm$ 0.118 & 0.167 $\pm$ 0.118 & "
            "0.538 $\pm$ 0.200 & 1.000 $\pm$ 0.000 & 0.0--0.5\%") in table
    assert "Template-2" not in table  # only the templates with a table
