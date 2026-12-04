"""Run the guard's GPU steps on Modal instead of Colab.

One-time setup, on your machine:

    pip install modal
    modal setup                 # logs in through the browser

Run from the repo root:

    modal run scripts/modal_app.py              # smoke + Qwen3-0.6B + ModernBERT + comparison
    modal run scripts/modal_app.py --steps qwen3-1.7b-content,compare
    modal run scripts/modal_app.py --steps qwen3-0.6b-content --seeds 1,2
    modal run scripts/modal_app.py --steps qwen3-0.6b-content --tag lenbal --overrides
        "data.length_balance=true"   # a variant, named qwen3-0.6b-content-v1-lenbal
    modal run --detach scripts/modal_app.py --steps qwen3-0.6b-intent   # survives closing
    GUARD_GPU=A10G modal run scripts/modal_app.py   # another GPU (default L4)
    GUARD_GPU=L4,A10G modal run scripts/modal_app.py   # L4, or A10G if no L4 is free

The code and Member A's four data files are uploaded from this checkout (data/processed/
is git-ignored but read from your disk), so uncommitted changes run too. Runs, results and
tables go to the Modal volume `toolwarden-outputs`, which persists between runs:

    modal volume ls toolwarden-outputs
    mkdir modal-outputs   # the download needs an existing folder
    modal volume get toolwarden-outputs results ./modal-outputs
    modal volume get toolwarden-outputs runs/qwen3-0.6b-content-v1 ./modal-outputs

W&B: create the secret once with `modal secret create wandb WANDB_API_KEY=<your key>`,
then launch with GUARD_WANDB=1. The test split is never scored here (Dec 3 rule).
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Sequence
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
# CPU-only steps, run after the GPU steps in a container without a GPU.
ANALYSIS = ("tune", "length", "sheet", "compare")
STEPS = ("smoke", *CONTENT, *INTENT, *ANALYSIS)
BASELINES = ("regex", "promptguard", "local_judge", "api_judge")
DEFAULT_STEPS = "smoke,qwen3-0.6b-content,modernbert-content,tune,sheet,compare"
DEFAULT_SEED = 42

# One GPU type, or a comma-separated fallback list tried in order (e.g. "L4,A10G").
GPU = os.environ.get("GUARD_GPU", "L4")
GPU_REQUEST: str | list[str] = GPU.split(",") if "," in GPU else GPU
WANDB = os.environ.get("GUARD_WANDB") == "1"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject(
        str(REPO / "pyproject.toml"), optional_dependencies=["train", "gpu", "track"]
    )
    .pip_install("pandas", "scipy")  # baselines/metrics.py
    # The container re-imports this file, so it needs the same settings as the launching
    # machine; otherwise run_steps is defined with different secrets or GPUs and won't start.
    .env({"GUARD_GPU": GPU, "GUARD_WANDB": "1" if WANDB else "0"})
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


def run_name(step: str, seed: int, tag: str = "") -> str:
    """`-v1`: Member A's frozen v1.0 train/validation rows; then `-<tag>` for a variant
    (e.g. `lenbal`) and `-s<seed>` for non-default seeds, always last."""
    name = f"{step}-v1" + (f"-{tag}" if tag else "")
    return name if seed == DEFAULT_SEED else f"{name}-s{seed}"


def build_data_command() -> list[str]:
    return ["python", "-m", "data.build_guard_data", "--processed-dir", "data/processed",
            "--out-dir", f"{OUT}/data"]


def commands(
    steps: list[str], seeds: list[int], wandb: bool, tag: str = "",
    overrides: Sequence[str] = (),
) -> list[list[str]]:
    """Shell commands for the requested GPU steps, in order. `overrides` (KEY=VALUE config
    settings, e.g. data.length_balance=true) go to every training run, named with `tag`."""
    py = ["python", "-m"]
    track = ["train.report_to=wandb"] if wandb else []
    cmds = [build_data_command()]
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
                run = run_name(step, seed, tag)
                cmds.append([
                    *py, "guard.train", "--config", f"configs/{step}.yaml", "--set",
                    f"run_name={run}", f"seed={seed}", f"output_dir={OUT}/runs",
                    f"data.path={OUT}/data/{data}.jsonl", *track, *overrides,
                ])
                predict = [*py, "guard.predict", "--run-dir", f"{OUT}/runs/{run}",
                           "--split", "validation"]
                if step in CONTENT:  # the baselines' metrics cover description rows only
                    predict += ["--results-csv", f"{OUT}/results/{run}.csv"]
                cmds.append(predict)
        else:
            raise ValueError(f"{step!r} is not a GPU step; GPU steps: smoke, {CONTENT + INTENT}")
    return cmds


def _run(cmd: list[str], env: dict[str, str], save: Path | None = None) -> None:
    """Run a command in the code dir, echo it, and optionally keep its output in a file."""
    print("$", shlex.join(cmd), flush=True)
    done = subprocess.run(cmd, cwd=CODE, env=env, check=True, text=True,
                          stdout=subprocess.PIPE if save else None)
    if save:
        print(done.stdout)
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text(done.stdout, encoding="utf-8")


def _content_results(folder: Path) -> list[str]:
    """Content-only result CSVs in a folder: the baselines' metrics only know description ids."""
    def is_results_csv(path: Path) -> bool:  # the baselines' layout: id, ..., score, pred, ...
        with open(path, encoding="utf-8") as handle:
            header = handle.readline().strip().split(",")
        return {"id", "score", "pred"} <= set(header)

    return sorted(p.stem for p in folder.glob("*.csv")
                  if p.stem not in BASELINES and "-intent" not in p.stem and is_results_csv(p))


def _baseline_data(env: dict[str, str]) -> str:
    """baselines/mcptox.csv, rebuilt from the processed files when the checkout lacks it.

    The file holds MCPTox text, so it is git-ignored; prepare_data.py rebuilds the same file.
    """
    if not Path(CODE, "baselines", "mcptox.csv").exists():
        _run(["python", "baselines/prepare_data.py",
              "--clean", "data/processed/mcptox_clean.jsonl",
              "--poisoned", "data/processed/mcptox_poisoned.jsonl",
              "--registry", "data/processed/registry_benign.jsonl",
              "--out", "baselines/mcptox.csv"], env)
    return "baselines/mcptox.csv"


def _metrics_table(folder: Path, out: Path, env: dict[str, str]) -> None:
    for path in Path(CODE, "baselines", "results").glob("*.csv"):
        shutil.copy(path, folder / path.name)
    _run(["python", "baselines/metrics.py", "--data", _baseline_data(env),
          "--results-dir", str(folder), "--out-dir", str(out), "--splits", "val",
          "--baselines", *BASELINES, *_content_results(folder)], env)
    table = (out / "baseline_table.md").read_text(encoding="utf-8")
    print("\n".join(table.splitlines()[:30]))


def analysis(step: str, env: dict[str, str]) -> None:
    """CPU-only analysis over everything in the outputs volume (validation only)."""
    runs, results = Path(OUT) / "runs", Path(OUT) / "results"
    results.mkdir(parents=True, exist_ok=True)
    if step == "tune":  # thresholds with validation FPR <= 5%: F1 rule + recall rule check
        scored = sorted(str(p.parent) for p in runs.glob("*/predictions_validation.jsonl")
                        if not p.parent.name.startswith("smoke"))
        _run(["python", "-m", "guard.tune", "--run-dir", *scored,
              "--results-dir", str(results / "tuned")], env, results / "thresholds.txt")
        _run(["python", "-m", "guard.tune", "--objective", "recall", "--run-dir", *scored,
              "--results-dir", str(results / "tuned_recall")], env,
             results / "thresholds_recall.txt")
    elif step == "length":  # Member A's length checks: length-only baseline + length bins
        data = f"{OUT}/data/guard_descriptions.jsonl"
        _run(["python", "-m", "guard.length", "baseline", "--data", data,
              "--results-csv", str(results / "length_only.csv")], env)
        for path in Path(CODE, "baselines", "results").glob("*.csv"):
            shutil.copy(path, results / path.name)
        csvs = [str(results / f"{n}.csv") for n in (*BASELINES, *_content_results(results))]
        _run(["python", "-m", "guard.length", "bins", "--data", data, "--results", *csvs],
             env, results / "length_bins.md")
    elif step == "sheet":  # one row per run + mean/std over seeds
        sheet = results / "sheet"  # own folder: these CSVs are not per-defense results
        _run(["python", "-m", "guard.results_sheet", "--runs-dir", str(runs),
              "--out", str(sheet / "results_sheet.csv")], env, sheet / "results_sheet.md")
    elif step == "compare":  # guard runs next to the baselines, at 0.5 and tuned thresholds
        _metrics_table(results, results / "tables_val", env)
        if (results / "tuned").exists():
            _metrics_table(results / "tuned", results / "tables_val_tuned", env)
        if (results / "tuned_recall").exists():
            _metrics_table(results / "tuned_recall", results / "tables_val_tuned_recall", env)
    else:
        raise ValueError(f"unknown analysis step {step!r}; expected one of {ANALYSIS}")


@app.function(
    gpu=GPU_REQUEST,
    volumes={OUT: outputs, HF_CACHE: hf_cache},
    secrets=[modal.Secret.from_name("wandb")] if WANDB else [],
    timeout=6 * 60 * 60,
)
def run_steps(
    steps: list[str], seeds: list[int], wandb: bool, commit: str, tag: str = "",
    overrides: Sequence[str] = (),
) -> None:
    env = {**os.environ, "GUARD_GIT_COMMIT": commit, "HF_HOME": HF_CACHE,
           "PYTHONUNBUFFERED": "1"}
    for cmd in commands(steps, seeds, wandb, tag, overrides):
        _run(cmd, env)
        outputs.commit()  # keep finished runs even if a later step fails
    hf_cache.commit()


@app.function(volumes={OUT: outputs}, timeout=60 * 60)
def run_analysis(steps: list[str]) -> None:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    outputs.reload()  # see what the GPU steps just wrote
    _run(build_data_command(), env)
    for step in steps:
        analysis(step, env)
        outputs.commit()


@app.local_entrypoint()
def main(
    steps: str = DEFAULT_STEPS, seeds: str = str(DEFAULT_SEED), tag: str = "",
    overrides: str = "",
) -> None:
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
    gpu_steps = [s for s in names if s not in ANALYSIS]
    cpu_steps = [s for s in names if s in ANALYSIS]
    if gpu_steps:
        override_list = overrides.split()
        bad = [o for o in override_list if "=" not in o]
        if bad or (override_list and not tag) or not re.fullmatch(r"[a-z0-9-]*", tag):
            raise SystemExit("use --tag <lowercase-name> with --overrides 'key=value ...'")
        run_steps.remote(gpu_steps, seed_list, WANDB, commit, tag, override_list)
    if cpu_steps:
        run_analysis.remote(cpu_steps)
    print("done. Download: modal volume get toolwarden-outputs results ./modal-outputs")
