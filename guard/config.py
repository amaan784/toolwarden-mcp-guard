"""YAML training config for the guard (Nov 8 milestone).

A config may name a parent with `base: other.yaml` (path relative to the file);
the child is deep-merged over the parent so per-model configs stay short.
Values can be overridden from the CLI with dotted keys, e.g.
`--set train.max_steps=30 data.path=data/dummy/dummy.jsonl`.
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from guard.formats import FORMATS

MODEL_KINDS = ("causal", "classifier")
PRECISIONS = ("auto", "bf16", "fp16", "fp32")
REPORT_TO = ("none", "wandb")
QWEN_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class ConfigError(ValueError):
    """Raised for malformed or inconsistent training configs."""


@dataclass
class ModelSettings:
    name: str
    kind: str = "causal"  # causal = Qwen3 generating a label word; classifier = ModernBERT head
    load_in_4bit: bool = True
    use_unsloth: bool = False
    max_seq_length: int = 1024
    precision: str = "auto"


@dataclass
class LoraSettings:
    enabled: bool = True
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(QWEN_TARGET_MODULES))


@dataclass
class TrainSettings:
    epochs: float = 2.0
    max_steps: int = -1  # > 0 overrides epochs (smoke runs)
    learning_rate: float = 2e-4
    batch_size: int = 8
    eval_batch_size: int = 16
    grad_accum: int = 2
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    scheduler: str = "cosine"
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 2
    report_to: str = "none"  # "wandb": config, curves and metrics to W&B (guard/tracking.py)


@dataclass
class DataSettings:
    path: str = "data/processed/guard_descriptions.jsonl"  # python -m data.build_guard_data
    format: str = "content-only"
    train_split: str = "train"
    eval_split: str = "validation"
    max_eval_rows: int | None = None
    # Oversample the rarer label within each length bin of the training rows (guard/length.py),
    # so description length carries less label signal. Capped at length_balance_cap times.
    length_balance: bool = False
    length_balance_cap: float = 3.0


@dataclass
class GuardConfig:
    run_name: str
    model: ModelSettings
    lora: LoraSettings = field(default_factory=LoraSettings)
    train: TrainSettings = field(default_factory=TrainSettings)
    data: DataSettings = field(default_factory=DataSettings)
    seed: int = 42
    output_dir: str = "/content/drive/MyDrive/toolwarden/checkpoints"

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> GuardConfig:
        m, d, t = self.model, self.data, self.train
        checks = [
            (
                bool(self.run_name) and not any(c in self.run_name for c in "/\\"),
                "run_name must be non-empty and contain no path separators",
            ),
            (m.kind in MODEL_KINDS, f"model.kind must be one of {MODEL_KINDS}"),
            (m.precision in PRECISIONS, f"model.precision must be one of {PRECISIONS}"),
            (d.format in FORMATS, f"data.format must be one of {FORMATS}"),
            (not (m.use_unsloth and m.kind != "causal"), "use_unsloth requires a causal model"),
            (
                not (m.load_in_4bit and m.kind == "classifier"),
                "4-bit loading is for causal guards; set load_in_4bit: false for ModernBERT",
            ),
            (
                not (m.load_in_4bit and not self.lora.enabled),
                "4-bit base weights are frozen; enable LoRA (lora.enabled: true) or set "
                "model.load_in_4bit: false",
            ),
            (m.max_seq_length >= 64, "model.max_seq_length must be >= 64"),
            (not self.lora.enabled or self.lora.r > 0, "lora.r must be > 0"),
            (
                t.learning_rate > 0 and t.batch_size >= 1 and t.grad_accum >= 1,
                "learning_rate, batch_size and grad_accum must be positive",
            ),
            (t.report_to in REPORT_TO, f"train.report_to must be one of {REPORT_TO}"),
            (d.train_split != d.eval_split, "train_split and eval_split must differ"),
            (
                "test" not in (d.train_split, d.eval_split),
                "the test split is used once, at the Dec 3 final evaluation; never train/tune on it",
            ),
        ]
        for ok, message in checks:
            if not ok:
                raise ConfigError(message)
        return self


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read(path: Path, seen: frozenset[Path]) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    parent = raw.pop("base", None)
    if parent is None:
        return raw
    parent_path = (path.parent / parent).resolve()
    if parent_path in seen:
        raise ConfigError(f"{path}: circular base {parent_path}")
    return _merge(_read(parent_path, seen | {parent_path}), raw)


def _build(cls: type, raw: Any, where: str) -> Any:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a mapping")
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    try:
        return cls(**raw)
    except TypeError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    """Turn ["train.max_steps=30", ...] into a nested dict (values parsed as YAML)."""
    nested: dict[str, Any] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ConfigError(f"override {item!r} must look like section.key=value")
        node = nested
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(value)
    return nested


def config_from_dict(raw: dict[str, Any]) -> GuardConfig:
    raw = dict(raw)
    sections = {
        "model": ModelSettings,
        "lora": LoraSettings,
        "train": TrainSettings,
        "data": DataSettings,
    }
    if "model" not in raw:
        raise ConfigError("config needs a model section")
    for name, cls in sections.items():
        if name in raw:
            raw[name] = _build(cls, raw[name], name)
    return _build(GuardConfig, raw, "config").validate()


def load_config(path: str | Path, overrides: list[str] | None = None) -> GuardConfig:
    path = Path(path).resolve()
    raw = _merge(_read(path, frozenset({path})), parse_overrides(overrides))
    return config_from_dict(raw)


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (if installed) so runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
