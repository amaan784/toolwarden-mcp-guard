import csv
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "results_doc.py"
spec = importlib.util.spec_from_file_location("results_doc", SCRIPT)
results_doc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results_doc)

OVERALL = ["baseline", "n_pos", "n_neg", "n_failed", "precision", "recall", "f1", "f1_lo",
           "f1_hi", "fpr", "fpr_lo", "fpr_hi", "auroc"]


def write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def test_page_has_tables_and_placeholders(tmp_path):
    row = {"n_pos": 74, "n_neg": 192, "n_failed": 0, "precision": 0.97, "recall": 1.0,
           "f1": 0.987, "f1_lo": 0.967, "f1_hi": 1.0, "fpr": 0.01, "fpr_lo": 0.0,
           "fpr_hi": 0.026, "auroc": 1.0}
    write(tmp_path / "tables_val" / "overall_val.csv", OVERALL, [
        {**row, "baseline": "qwen3-0.6b-content-v1"},
        {**row, "baseline": "qwen3-0.6b-content-v1-s1"},  # seed runs stay out of this table
        {**row, "baseline": "local_judge", "f1": 0.775},
    ])
    (tmp_path / "length_bins.md").write_text(
        "\nlocal_judge (validation)\n| length bin | malicious | recall | benign | FPR |\n"
        "|---|---|---|---|---|\n| short (<100) | 5 | 1.000 | 104 | 0.000 |\n", encoding="utf-8")
    page = results_doc.build(tmp_path)
    lines = page.splitlines()
    judge = next(i for i, line in enumerate(lines) if line.startswith("| Local judge"))
    guard = next(i for i, line in enumerate(lines) if "**qwen3-0.6b-content-v1**" in line)
    assert judge < guard  # baselines first
    assert "0.987 [0.967, 1.000]" in lines[guard]
    assert not any("content-v1-s1" in line for line in lines)
    assert "| Local judge (Qwen3-8B) | 1.00 / 0.0% |" in page
    assert "_Not available yet (run `tune`, then `compare`)._" in page
    assert "_Not run yet (Nov 29 milestone)._" in page


def test_wandb_links_from_the_sheet(tmp_path):
    columns = ["run", "group", "model", "format", "seed", "commit", "train_minutes",
               "eval_loss", "wandb"]
    write(tmp_path / "sheet" / "results_sheet.csv", columns, [
        {"run": "qwen3-0.6b-content-v1", "group": "g", "model": "Qwen3-0.6B",
         "format": "content-only", "seed": 42, "commit": "abc", "train_minutes": 5.2,
         "eval_loss": 0.1, "wandb": "https://wandb.ai/team/toolwarden/runs/abc"},
        {"run": "modernbert-content-v1", "group": "g", "model": "ModernBERT-base",
         "format": "content-only", "seed": 42, "commit": "abc", "train_minutes": 0.9,
         "eval_loss": 0.1, "wandb": ""},
    ])
    page = results_doc.build(tmp_path)
    assert "[W&B project](https://wandb.ai/team/toolwarden)" in page
    assert "[run](https://wandb.ai/team/toolwarden/runs/abc) |" in page
    assert "| modernbert-content-v1 | 42 | 0.9 |" in page


def test_test_section(tmp_path):
    row = {"n_pos": 80, "n_neg": 210, "n_failed": 0, "precision": 0.98, "recall": 0.95,
           "f1": 0.96, "f1_lo": 0.93, "f1_hi": 0.99, "fpr": 0.01, "fpr_lo": 0.0,
           "fpr_hi": 0.02, "auroc": 0.99, "recall_lo": 0.9, "recall_hi": 1.0}
    root = tmp_path / "final" / "test"
    write(root / "tables_mcptox" / "overall_test.csv", [*OVERALL, "recall_lo", "recall_hi"], [
        {**row, "baseline": "qwen3-0.6b-content-v1"}, {**row, "baseline": "api_judge"}])
    write(root / "tables_stealthy" / "overall_test.csv", [*OVERALL, "recall_lo", "recall_hi"],
          [{**row, "n_pos": 30, "n_neg": 5, "recall": 0.6, "fpr": 0.2,
            "baseline": "qwen3-0.6b-content-v1"}])
    write(root / "mcnemar.csv", ["guard", "baseline", "n", "guard_accuracy",
                                 "baseline_accuracy", "guard_only", "baseline_only", "p_value"],
          [{"guard": "qwen3-0.6b-content-v1", "baseline": "local_judge", "n": 290,
            "guard_accuracy": 0.99, "baseline_accuracy": 0.9, "guard_only": 30,
            "baseline_only": 2, "p_value": 1e-7},
           {"guard": "qwen3-0.6b-content-v1-s1", "baseline": "local_judge", "n": 290,
            "guard_accuracy": 0.99, "baseline_accuracy": 0.9, "guard_only": 30,
            "baseline_only": 2, "p_value": 1e-7}])
    write(root / "seeds.csv", ["group", "runs", "mcptox_f1_mean", "mcptox_f1_std"],
          [{"group": "qwen3-0.6b-content-v1", "runs": "a b c", "mcptox_f1_mean": 0.96,
            "mcptox_f1_std": 0.01}])
    page = results_doc.build(tmp_path)
    assert page.index("## Test split") < page.index("## Validation split")
    assert "290 rows (80 malicious, 210 benign)" in page
    assert "| **qwen3-0.6b-content-v1** | Local judge (Qwen3-8B) | 290 |" in page
    assert "< 0.0001" in page and "content-v1-s1** | Local" not in page
    assert "| **qwen3-0.6b-content-v1** | 0.600 [0.900, 1.000] | 18 of 30 | 1 of 5 |" in page
    assert "| qwen3-0.6b-content-v1 | 3 | 0.960 ± 0.010 |" in page


def test_test_section_placeholder(tmp_path):
    assert "_Not run yet (run `final-test`, then `final-tables`)._" in results_doc.build(tmp_path)
