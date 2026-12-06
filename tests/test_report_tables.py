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
