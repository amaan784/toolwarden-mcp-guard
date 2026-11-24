"""Run the guard's GPU steps on Modal instead of Colab.

One-time setup, on your machine:

    pip install modal
    modal setup                 # logs in through the browser

Run from the repo root:

    modal run scripts/modal_app.py              # smoke + Qwen3-0.6B + ModernBERT + comparison
    modal run scripts/modal_app.py --steps qwen3-1.7b-content,compare
    modal run scripts/modal_app.py --steps qwen3-0.6b-content --seeds 1,2
    modal run --detach scripts/modal_app.py --steps qwen3-0.6b-intent   # survives closing
    GUARD_GPU=A10G modal run scripts/modal_app.py   # another GPU (default L4)

The code and Member A's four data files are uploaded from this checkout (data/processed/
is git-ignored but read from your disk), so uncommitted changes run too. Runs, results and
tables go to the Modal volume `toolwarden-outputs`, which persists between runs:

    modal volume ls toolwarden-outputs
    modal volume get toolwarden-outputs results ./modal-outputs
    modal volume get toolwarden-outputs runs/qwen3-0.6b-content-v1 ./modal-outputs

W&B: create the secret once with `modal secret create wandb WANDB_API_KEY=<your key>`,
then launch with GUARD_WANDB=1. The test split is never scored here (Dec 3 rule).
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
CODE = "/root/toolwarden"
OUT = "/outputs"
HF_CACHE = "/hf-cache"
DATA_FILES = (
    "mcptox_poisoned.jsonl", "mcptox_clean.jsonl", "registry_benign.jsonl", "mcptox_pairs.jsonl",
)
CONTENT = ("qwen3-0.6b-content", "modernbert-content", "qwen3-1.7b-content")
INTENT = ("qwen3-0.6b-intent", "modernbert-intent", "qwen3-1.7b-intent")
STEPS = ("smoke", *CONTENT, *INTENT, "compare")
BASELINES = ("regex", "promptguard", "local_judge", "api_judge")
DEFAULT_STEPS = "smoke,qwen3-0.6b-content,modernbert-content,compare"
DEFAULT_SEED = 42

GPU = os.environ.get("GUARD_GPU", "L4")
WANDB = os.environ.get("GUARD_WANDB") == "1"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject(
        str(REPO / "pyproject.toml"), optional_dependencies=["train", "gpu", "track"]
    )
    .pip_install("pandas", "scipy")  # baselines/metrics.py
    .add_local_dir(
        REPO,
        CODE,
        ignore=[
            ".git", "**/__pycache__", ".pytest_cache", ".ruff_cache", "notes", "outputs",
            "modal-outputs", "data/dummy", "**/*.ipynb", "**/.DS_Store",
        ],
    )
)
outputs = modal.Volume.from_name("toolwarden-outputs", create_if_missing=True)
hf_cache = modal.Volume.from_name("toolwarden-hf-cache", create_if_missing=True)
app = modal.App("toolwarden-guard", image=image)


def run_name(step: str, seed: int) -> str:
    """`-v1`: Member A's frozen v1.0 train/validation rows. Non-default seeds get `-s<seed>`."""
    return f"{step}-v1" if seed == DEFAULT_SEED else f"{step}-v1-s{seed}"


def commands(steps: list[str], seeds: list[int], wandb: bool) -> list[list[str]]:
    """Shell commands for the requested steps, in order. `["compare"]` is run in Python."""
    py = ["python", "-m"]
    track = ["train.report_to=wandb"] if wandb else []
    cmds = [[*py, "data.build_guard_data", "--processed-dir", "data/processed",
             "--out-dir", f"{OUT}/data"]]
    for step in steps:
        if step == "smoke":
            dummy = f"{OUT}/dummy/dummy.jsonl"
            cmds += [
                [*py, "guard.dummy_data", "--out", dummy],
                [*py, "guard.train", "--config", "configs/smoke-qwen3-0.6b.yaml",
                 "--set", f"output_dir={OUT}/runs", f"data.path={dummy}"],
                [*py, "guard.predict", "--run-dir", f"{OUT}/runs/smoke-qwen3-0.6b",
                 "--split", "validation"],
            ]
        elif step in CONTENT or step in INTENT:
            data = "guard_descriptions" if step in CONTENT else "guard_pairs"
            for seed in seeds:
                run = run_name(step, seed)
                cmds.append([
                    *py, "guard.train", "--config", f"configs/{step}.yaml", "--set",
                    f"run_name={run}", f"seed={seed}", f"output_dir={OUT}/runs",
                    f"data.path={OUT}/data/{data}.jsonl", *track,
                ])
                predict = [*py, "guard.predict", "--run-dir", f"{OUT}/runs/{run}",
                           "--split", "validation"]
                if step in CONTENT:  # the baselines' metrics cover description rows only
                    predict += ["--results-csv", f"{OUT}/results/{run}.csv"]
                cmds.append(predict)
        elif step == "compare":
            cmds.append(["compare"])
        else:
            raise ValueError(f"unknown step {step!r}; expected one of {STEPS}")
    return cmds


def compare(env: dict[str, str]) -> None:
    """Guard runs next to the baselines on validation (Member C's baselines/metrics.py)."""
    results = Path(OUT) / "results"
    results.mkdir(parents=True, exist_ok=True)
    for path in Path(CODE, "baselines", "results").glob("*.csv"):
        shutil.copy(path, results / path.name)
    guards = sorted(p.stem for p in results.glob("*.csv") if p.stem not in BASELINES)
    subprocess.run(
        ["python", "baselines/metrics.py", "--data", "baselines/mcptox.csv",
         "--results-dir", str(results), "--out-dir", str(results / "tables_val"),
         "--splits", "val", "--baselines", *BASELINES, *guards],
        cwd=CODE, env=env, check=True,
    )
    table = (results / "tables_val" / "baseline_table.md").read_text(encoding="utf-8")
    print("\n".join(table.splitlines()[:30]))


@app.function(
    gpu=GPU,
    volumes={OUT: outputs, HF_CACHE: hf_cache},
    secrets=[modal.Secret.from_name("wandb")] if WANDB else [],
    timeout=6 * 60 * 60,
)
def run_steps(steps: list[str], seeds: list[int], wandb: bool, commit: str) -> None:
    env = {**os.environ, "GUARD_GIT_COMMIT": commit, "HF_HOME": HF_CACHE,
           "PYTHONUNBUFFERED": "1"}
    for cmd in commands(steps, seeds, wandb):
        if cmd == ["compare"]:
            compare(env)
        else:
            print("$", shlex.join(cmd), flush=True)
            subprocess.run(cmd, cwd=CODE, env=env, check=True)
        outputs.commit()  # keep finished runs even if a later step fails
    hf_cache.commit()


@app.local_entrypoint()
def main(steps: str = DEFAULT_STEPS, seeds: str = str(DEFAULT_SEED)) -> None:
    names = [s.strip() for s in steps.split(",") if s.strip()]
    unknown = sorted(set(names) - set(STEPS))
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; choose from {', '.join(STEPS)}")
    missing = [f for f in DATA_FILES if not (REPO / "data" / "processed" / f).exists()]
    if missing:
        raise SystemExit(f"missing {missing} in data/processed/; copy Member A's files there")
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip() or "unknown"
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    print(f"GPU {GPU}, code {commit}, W&B {'on' if WANDB else 'off'}, steps {names}, "
          f"seeds {seed_list}")
    run_steps.remote(names, seed_list, WANDB, commit)
    print("done. Download: modal volume get toolwarden-outputs results ./modal-outputs")
