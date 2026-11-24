from pathlib import Path

from guard.config import load_config
from guard.train import _common_args, warmup_steps

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_warmup_is_a_share_of_the_optimizer_steps():
    # 1,246 rows, batch 8 x accum 2: ceil(1246 / 8) // 2 = 78 steps/epoch, 2 epochs = 156.
    cfg = load_config(CONFIG_DIR / "qwen3-0.6b-content.yaml")
    assert warmup_steps(cfg, 1246) == 8  # ceil(156 * 0.05)
    smoke = load_config(CONFIG_DIR / "smoke-qwen3-0.6b.yaml")
    assert warmup_steps(smoke, 80) == 2  # max_steps=30 wins: ceil(30 * 0.05)


def test_training_args_use_warmup_steps_not_ratio():
    # transformers 5 rejects warmup_ratio; both versions accept an integer warmup_steps.
    cfg = load_config(CONFIG_DIR / "modernbert-content.yaml", ["output_dir=outputs"])
    args = _common_args(cfg, Path("outputs/run"), 1246)
    assert "warmup_ratio" not in args
    assert isinstance(args["warmup_steps"], int) and args["warmup_steps"] > 0


def test_report_to_reaches_the_trainer():
    cfg = load_config(CONFIG_DIR / "qwen3-0.6b-content.yaml", ["output_dir=outputs"])
    assert _common_args(cfg, Path("outputs/run"), 100)["report_to"] == "none"
    cfg = load_config(
        CONFIG_DIR / "qwen3-0.6b-content.yaml", ["output_dir=outputs", "train.report_to=wandb"]
    )
    assert _common_args(cfg, Path("outputs/run"), 100)["report_to"] == "wandb"


def test_git_commit_can_come_from_the_runner(monkeypatch):
    from guard.train import git_commit

    monkeypatch.setenv("GUARD_GIT_COMMIT", "9fe9be0-dirty")
    assert git_commit() == "9fe9be0-dirty"
