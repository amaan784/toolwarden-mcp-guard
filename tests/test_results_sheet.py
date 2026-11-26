import json

import pytest
import yaml

from guard.results_sheet import collect, main, seed_summary
from guard.tune import tune


def make_run(root, name, seed, scores, fmt="content-only"):
    run = root / name
    run.mkdir(parents=True)
    cfg = {"model": {"name": "Qwen/Qwen3-0.6B"}, "data": {"format": fmt}, "seed": seed}
    (run / "run_config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run / "run_info.json").write_text(json.dumps({"git_commit": "abc1234"}), encoding="utf-8")
    (run / "train_metrics.json").write_text(
        json.dumps({"train": {"train_runtime": 600}, "eval": {"eval_loss": 0.1}}), encoding="utf-8"
    )
    labels = ["malicious", "malicious", "benign", "benign"]
    with open(run / "predictions_validation.jsonl", "w", encoding="utf-8") as handle:
        for i, (label, score) in enumerate(zip(labels, scores, strict=True)):
            handle.write(json.dumps({"id": f"r{i}", "label": label, "attack_type": None,
                                     "score": score, "pred": "malicious" if score >= 0.5
                                     else "benign", "threshold": 0.5}) + "\n")
    return run


def test_rows_and_seed_summary(tmp_path):
    make_run(tmp_path, "qwen3-0.6b-content-v1", 42, [0.9, 0.8, 0.1, 0.2])  # perfect
    make_run(tmp_path, "qwen3-0.6b-content-v1-s1", 1, [0.9, 0.4, 0.1, 0.2])  # misses one
    make_run(tmp_path, "smoke-qwen3-0.6b", 42, [0.9, 0.8, 0.1, 0.2])  # left out
    tune(tmp_path / "qwen3-0.6b-content-v1")
    (tmp_path / "qwen3-0.6b-content-v1" / "wandb_run.json").write_text(
        json.dumps({"id": "abc", "project": "toolwarden",
                    "url": "https://wandb.ai/team/toolwarden/runs/abc"}), encoding="utf-8")
    rows = collect(tmp_path)
    assert [r["run"] for r in rows] == ["qwen3-0.6b-content-v1", "qwen3-0.6b-content-v1-s1"]
    assert rows[0]["f1@0.5"] == 1.0 and rows[0]["train_minutes"] == 10.0
    assert rows[0]["commit"] == "abc1234" and "threshold" in rows[0]
    assert rows[1]["recall@0.5"] == 0.5 and "threshold" not in rows[1]
    assert rows[0]["wandb"] == "https://wandb.ai/team/toolwarden/runs/abc"
    assert rows[1]["wandb"] == ""
    (summary,) = seed_summary(rows)
    assert summary["group"] == "qwen3-0.6b-content-v1" and summary["seeds"] == "42 1"
    assert summary["recall@0.5_mean"] == pytest.approx(0.75)
    assert summary["recall@0.5_std"] == pytest.approx(0.3536, abs=1e-4)


def test_cli_writes_both_sheets(tmp_path, capsys):
    make_run(tmp_path / "runs", "modernbert-content-v1", 42, [0.9, 0.8, 0.1, 0.2])
    main(["--runs-dir", str(tmp_path / "runs"), "--out", str(tmp_path / "sheet.csv")])
    assert (tmp_path / "sheet.csv").exists() and (tmp_path / "sheet_seeds.csv").exists()
    assert "modernbert-content-v1" in capsys.readouterr().out


def test_no_runs_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no runs"):
        main(["--runs-dir", str(tmp_path)])
