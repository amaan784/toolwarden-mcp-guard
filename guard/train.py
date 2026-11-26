"""Config-driven guard training (Nov 8 milestone).

    python -m guard.train --config configs/qwen3-0.6b-content.yaml
    python -m guard.train --config configs/smoke-qwen3-0.6b.yaml --set train.max_steps=10

Causal guards (Qwen3) are trained with TRL's SFTTrainer on prompt-completion
records, so the loss covers only the label word. The classifier guard
(ModernBERT) uses the plain transformers Trainer. Each run writes to
<output_dir>/<run_name>/ (the shared Drive folder by default):

    run_config.yaml     resolved config      run_info.json  seed, git commit, data summary
    adapter/ or model/  final weights        trainer/       intermediate checkpoints
    train_metrics.json  final train/eval loss

PREREQUISITE (Member A): data.path must point at parsed MCPTox rows with
server-level splits. Until then use configs/smoke-qwen3-0.6b.yaml + dummy data.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from guard import data as guard_data
from guard import tracking
from guard.config import GuardConfig, load_config, set_seed
from guard.length import balance_by_length
from guard.modeling import ADAPTER_DIR, MODEL_DIR, load_for_training, resolve_dtype

log = logging.getLogger("guard.train")
DRIVE_ROOT = Path("/content/drive")


def git_commit() -> str:
    # Runners that copy the code without .git pass the version in (scripts/modal_app.py).
    if os.environ.get("GUARD_GIT_COMMIT"):
        return os.environ["GUARD_GIT_COMMIT"]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def prepare_run_dir(cfg: GuardConfig) -> Path:
    if cfg.output_dir.startswith(str(DRIVE_ROOT)) and not DRIVE_ROOT.exists():
        raise FileNotFoundError(
            "output_dir is on Google Drive but Drive is not mounted. In Colab run "
            "`from google.colab import drive; drive.mount('/content/drive')`, or pass "
            "--set output_dir=outputs for a local run."
        )
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_run_metadata(cfg: GuardConfig, run_dir: Path, summaries: dict[str, Any]) -> None:
    (run_dir / "run_config.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8"
    )
    info = {
        "run_name": cfg.run_name,
        "seed": cfg.seed,
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data": summaries,
    }
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def warmup_steps(cfg: GuardConfig, n_train: int) -> int:
    """train.warmup_ratio as a step count.

    transformers 5 dropped `warmup_ratio`, and transformers 4 reads a fractional
    `warmup_steps` as steps, so a whole number of steps is the one form both versions
    agree on. Optimizer steps per epoch are counted the way the Trainer does.
    """
    t = cfg.train
    per_epoch = max(1, math.ceil(n_train / t.batch_size) // t.grad_accum)
    total = t.max_steps if t.max_steps > 0 else math.ceil(t.epochs * per_epoch)
    return math.ceil(total * t.warmup_ratio)


def _common_args(cfg: GuardConfig, run_dir: Path, n_train: int) -> dict[str, Any]:
    import torch

    t = cfg.train
    dtype = resolve_dtype(cfg.model.precision)
    return {
        "output_dir": str(run_dir / "trainer"),
        "num_train_epochs": t.epochs,
        "max_steps": t.max_steps,
        "learning_rate": t.learning_rate,
        "per_device_train_batch_size": t.batch_size,
        "per_device_eval_batch_size": t.eval_batch_size,
        "gradient_accumulation_steps": t.grad_accum,
        "warmup_steps": warmup_steps(cfg, n_train),
        "weight_decay": t.weight_decay,
        "lr_scheduler_type": t.scheduler,
        "logging_steps": t.logging_steps,
        "eval_strategy": "steps",
        "eval_steps": t.eval_steps,
        "save_strategy": "steps",
        "save_steps": t.save_steps,
        "save_total_limit": t.save_total_limit,
        "seed": cfg.seed,
        "data_seed": cfg.seed,
        "bf16": dtype == torch.bfloat16,
        "fp16": dtype == torch.float16,
        "report_to": t.report_to,
    }


def build_causal_trainer(cfg, model, tokenizer, train_rows, eval_rows, run_dir):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    fmt, max_len = cfg.data.format, cfg.model.max_seq_length
    # Records are pre-fitted in tokens (guard.data.fit_text), so TRL's max_length never
    # truncates and the label word is always inside the sequence.
    train_ds = Dataset.from_list(guard_data.causal_records(train_rows, fmt, tokenizer, max_len))
    eval_ds = Dataset.from_list(guard_data.causal_records(eval_rows, fmt, tokenizer, max_len))
    args = SFTConfig(
        **_common_args(cfg, run_dir, len(train_rows)),
        max_length=cfg.model.max_seq_length,
        completion_only_loss=True,
        gradient_checkpointing=cfg.model.load_in_4bit,
    )
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds.remove_columns("id"),
        eval_dataset=eval_ds.remove_columns("id"),
        processing_class=tokenizer,
    )


def build_classifier_trainer(cfg, model, tokenizer, train_rows, eval_rows, run_dir):
    import numpy as np
    from datasets import Dataset
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

    fmt, max_len = cfg.data.format, cfg.model.max_seq_length

    def tokenize(batch):
        # No truncation: texts are pre-fitted in tokens, keeping the tail of long fields.
        return tokenizer(batch["text"], truncation=False)

    def to_dataset(rows):
        records = guard_data.classifier_records(rows, fmt, tokenizer, max_len)
        dataset = Dataset.from_list(records).map(tokenize, batched=True)
        return dataset.remove_columns(["id", "text"])

    def compute_metrics(pred):
        # TEMPORARY sanity metric. Precision/recall/F1/AUROC/FPR come from Member C's
        # shared eval/metrics.py (Nov 6) applied to guard.predict output.
        return {"accuracy": float((np.argmax(pred.predictions, -1) == pred.label_ids).mean())}

    return Trainer(
        model=model,
        args=TrainingArguments(**_common_args(cfg, run_dir, len(train_rows))),
        train_dataset=to_dataset(train_rows),
        eval_dataset=to_dataset(eval_rows),
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )


def save_final(cfg: GuardConfig, trainer: Any, tokenizer: Any, run_dir: Path) -> Path:
    target = run_dir / (ADAPTER_DIR if cfg.lora.enabled else MODEL_DIR)
    trainer.model.save_pretrained(target)
    tokenizer.save_pretrained(target)
    return target


def train(cfg: GuardConfig) -> Path:
    set_seed(cfg.seed)
    rows = guard_data.load_rows(cfg.data.path)
    train_rows = guard_data.select(rows, cfg.data.train_split, cfg.data.format)
    eval_rows = guard_data.select(rows, cfg.data.eval_split, cfg.data.format)
    if cfg.data.max_eval_rows:
        eval_rows = eval_rows[: cfg.data.max_eval_rows]
    if cfg.data.length_balance:
        before = len(train_rows)
        train_rows = balance_by_length(train_rows, cap=cfg.data.length_balance_cap, seed=cfg.seed)
        log.info("length balance: %d -> %d training rows", before, len(train_rows))
    summaries = {
        cfg.data.train_split: guard_data.summarize(train_rows),
        cfg.data.eval_split: guard_data.summarize(eval_rows),
    }
    log.info("data: %s", json.dumps(summaries))

    run_dir = prepare_run_dir(cfg)
    write_run_metadata(cfg, run_dir, summaries)
    tracking.start(cfg, run_dir)

    model, tokenizer = load_for_training(cfg)
    build = build_causal_trainer if cfg.model.kind == "causal" else build_classifier_trainer
    trainer = build(cfg, model, tokenizer, train_rows, eval_rows, run_dir)

    result = trainer.train()
    metrics = {"train": result.metrics, "eval": trainer.evaluate()}
    (run_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    target = save_final(cfg, trainer, tokenizer, run_dir)
    tracking.finish(cfg)
    log.info("saved %s; next: python -m guard.predict --run-dir %s", target, run_dir)
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a ToolWarden guard from a YAML config")
    parser.add_argument("--config", required=True, help="path to a configs/*.yaml file")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="dotted overrides, e.g. train.max_steps=30 seed=1",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    train(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
