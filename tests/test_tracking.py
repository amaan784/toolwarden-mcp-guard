import json
import sys
import types
from pathlib import Path

import pytest

from guard import tracking
from guard.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class FakeRun:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.id = kwargs.get("id") or "abc123"
        self.project = kwargs["project"]
        self.url = f"https://wandb.ai/team/{self.project}/runs/{self.id}"
        self.summary = {}
        self.finished = False

    def finish(self):
        self.finished = True


@pytest.fixture
def fake_wandb(monkeypatch):
    module = types.ModuleType("wandb")
    module.runs = []
    module.finish_calls = 0

    def init(**kwargs):
        module.runs.append(FakeRun(**kwargs))
        return module.runs[-1]

    def finish():
        module.finish_calls += 1

    module.init, module.finish = init, finish
    monkeypatch.setitem(sys.modules, "wandb", module)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_LOG_MODEL", raising=False)
    return module


def wandb_config(**overrides):
    sets = ["train.report_to=wandb", "output_dir=outputs"]
    sets += [f"{k}={v}" for k, v in overrides.items()]
    return load_config(CONFIG_DIR / "qwen3-0.6b-content.yaml", sets)


def test_off_by_default_and_never_imports_wandb(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "wandb", None)  # any import would raise
    cfg = load_config(CONFIG_DIR / "qwen3-0.6b-content.yaml", ["output_dir=outputs"])
    assert cfg.train.report_to == "none" and not tracking.enabled(cfg)
    tracking.start(cfg, tmp_path)
    tracking.finish(cfg)
    tracking.log_split_metrics(cfg, tmp_path, "validation", {"f1": 0.9})
    assert not (tmp_path / tracking.RUN_FILE).exists()


def test_start_opens_a_named_tagged_run_without_model_upload(fake_wandb, tmp_path):
    cfg = wandb_config(seed=7)
    tracking.start(cfg, tmp_path)
    run = fake_wandb.runs[0]
    assert run.kwargs["project"] == "toolwarden"
    assert run.kwargs["name"] == "qwen3-0.6b-content"
    assert run.kwargs["tags"] == ["Qwen3-0.6B", "content-only", "seed-7"]
    assert run.kwargs["config"] == cfg.to_dict()
    assert json.loads((tmp_path / tracking.RUN_FILE).read_text())["id"] == "abc123"
    import os

    assert os.environ["WANDB_LOG_MODEL"] == "false"
    tracking.finish(cfg)
    assert fake_wandb.finish_calls == 1


def test_split_metrics_resume_the_training_run(fake_wandb, tmp_path):
    cfg = wandb_config()
    tracking.start(cfg, tmp_path)
    tracking.log_split_metrics(cfg, tmp_path, "validation", {"f1": 0.91, "fpr": 0.03})
    resumed = fake_wandb.runs[1]
    assert resumed.kwargs["id"] == "abc123" and resumed.kwargs["resume"] == "allow"
    assert resumed.summary == {"validation/f1": 0.91, "validation/fpr": 0.03}
    assert resumed.finished


def test_missing_run_file_skips_logging(fake_wandb, tmp_path, caplog):
    tracking.log_split_metrics(wandb_config(), tmp_path, "validation", {"f1": 0.9})
    assert not fake_wandb.runs
    assert "not sent to W&B" in caplog.text
