"""Optional Weights & Biases tracking, switched on with `train.report_to: wandb`.

Each training run becomes one W&B run named after `run_name`, tagged with the backbone,
the input format and the seed. It holds the resolved config, the Trainer's loss and eval
curves, and, once `guard.predict` has scored a split, that split's metrics in the run
summary (`validation/f1`, `validation/fpr`, ...). Together these runs are the results
sheet.

Only configs and metrics leave the machine: no data, predictions or model weights,
because we do not redistribute MCPTox text. The team's W&B project is public.

Needs `pip install wandb` (the `track` extra) and a WANDB_API_KEY. WANDB_PROJECT
overrides the project name; WANDB_MODE=offline logs locally without an account.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from guard.config import GuardConfig

log = logging.getLogger(__name__)

PROJECT = "toolwarden"
RUN_FILE = "wandb_run.json"  # inside the run directory, so guard.predict finds the run


def enabled(cfg: GuardConfig) -> bool:
    return cfg.train.report_to == "wandb"


def tags(cfg: GuardConfig) -> list[str]:
    return [cfg.model.name.split("/")[-1], cfg.data.format, f"seed-{cfg.seed}"]


def start(cfg: GuardConfig, run_dir: Path) -> None:
    """Open the W&B run before the Trainer starts, so its W&B callback logs into it."""
    if not enabled(cfg):
        return
    import wandb

    os.environ.setdefault("WANDB_LOG_MODEL", "false")  # never upload checkpoints
    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", PROJECT),
        name=cfg.run_name,
        config=cfg.to_dict(),
        tags=tags(cfg),
        dir=str(run_dir),
        save_code=False,
    )
    info = {"id": run.id, "project": run.project, "url": getattr(run, "url", None)}
    (run_dir / RUN_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("W&B run %s", info["url"] or info["id"])


def finish(cfg: GuardConfig) -> None:
    if enabled(cfg):
        import wandb

        wandb.finish()


def log_split_metrics(
    cfg: GuardConfig, run_dir: Path, split: str, metrics: dict[str, Any]
) -> None:
    """Add a scored split's metrics to the training run's W&B summary."""
    if not enabled(cfg):
        return
    path = Path(run_dir) / RUN_FILE
    if not path.exists():
        log.warning("%s not found; %s metrics not sent to W&B", path, split)
        return
    import wandb

    info = json.loads(path.read_text(encoding="utf-8"))
    run = wandb.init(
        project=info["project"], id=info["id"], resume="allow", dir=str(run_dir), save_code=False
    )
    run.summary.update({f"{split}/{name}": value for name, value in metrics.items()})
    run.finish()
