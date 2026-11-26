import random
from pathlib import Path

import pytest

from guard.config import ConfigError, load_config, parse_overrides, set_seed

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "path", [p for p in sorted(CONFIG_DIR.glob("*.yaml")) if p.name != "base.yaml"], ids=str
)
def test_repo_configs_are_valid(path):
    cfg = load_config(path)
    assert cfg.run_name == path.stem
    assert cfg.data.format in ("content-only", "intent-aware")


def test_child_inherits_and_overrides_parent():
    cfg = load_config(CONFIG_DIR / "qwen3-1.7b-intent.yaml")
    assert cfg.model.name == "Qwen/Qwen3-1.7B"
    assert cfg.data.format == "intent-aware"
    assert cfg.train.batch_size == 4 and cfg.train.learning_rate == 2e-4
    assert cfg.run_dir.name == "qwen3-1.7b-intent"


def test_cli_overrides_win():
    cfg = load_config(
        CONFIG_DIR / "qwen3-0.6b-content.yaml",
        ["train.max_steps=5", "data.path=x.jsonl", "seed=7"],
    )
    assert (cfg.train.max_steps, cfg.data.path, cfg.seed) == (5, "x.jsonl", 7)


def test_parse_overrides_nests_and_types():
    assert parse_overrides(["a.b.c=1", "a.d=true", "e=hi"]) == {
        "a": {"b": {"c": 1}, "d": True},
        "e": "hi",
    }
    with pytest.raises(ConfigError, match="section.key=value"):
        parse_overrides(["no-equals"])


@pytest.mark.parametrize(
    "override, message",
    [
        ("data.train_split=test", "test split"),
        ("data.eval_split=test", "test split"),
        ("data.format=description-only", "data.format"),
        ("model.kind=seq2seq", "model.kind"),
        ("model.bogus=1", "unknown keys"),
        ("lora.r=0", "lora.r"),
        ("train.report_to=tensorboard", "report_to"),
    ],
)
def test_invalid_overrides_are_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(CONFIG_DIR / "qwen3-0.6b-content.yaml", [override])


def test_modernbert_cannot_load_in_4bit_or_unsloth():
    path = CONFIG_DIR / "modernbert-content.yaml"
    with pytest.raises(ConfigError, match="4-bit"):
        load_config(path, ["model.load_in_4bit=true"])
    with pytest.raises(ConfigError, match="unsloth"):
        load_config(path, ["model.use_unsloth=true"])


def test_4bit_without_lora_is_rejected():
    with pytest.raises(ConfigError, match="frozen"):
        load_config(CONFIG_DIR / "qwen3-0.6b-content.yaml", ["lora.enabled=false"])
    cfg = load_config(
        CONFIG_DIR / "qwen3-0.6b-content.yaml",
        ["lora.enabled=false", "model.load_in_4bit=false"],
    )
    assert not cfg.lora.enabled and not cfg.model.load_in_4bit


def test_circular_base_is_detected(tmp_path):
    (tmp_path / "a.yaml").write_text("base: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("base: a.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_set_seed_is_reproducible():
    set_seed(123)
    first = [random.random() for _ in range(3)]
    set_seed(123)
    assert [random.random() for _ in range(3)] == first


def test_content_and_intent_configs_read_their_own_files():
    for model in ("modernbert", "qwen3-0.6b", "qwen3-1.7b"):
        content = load_config(CONFIG_DIR / f"{model}-content.yaml")
        intent = load_config(CONFIG_DIR / f"{model}-intent.yaml")
        assert content.data.path.endswith("guard_descriptions.jsonl")
        assert intent.data.path.endswith("guard_pairs.jsonl")
