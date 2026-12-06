"""The baselines that need a GPU or a gated model, run on Modal: the local judge (Qwen3-8B
through Ollama, with the settings in baselines/judges.py) and Prompt Guard 2.

    modal run scripts/modal_judges.py --baseline local_judge \
        --input-csv modal-outputs/judge_inputs/stealthy.csv --out-dir baselines/results
    modal run scripts/modal_judges.py --baseline promptguard \
        --input-csv modal-outputs/judge_inputs/stealthy.csv --out-dir baselines/results
    modal run scripts/modal_judges.py --baseline local_judge_intent --chunks 4 \
        --input-csv modal-outputs/judge_inputs/pairs_validation.csv --out-dir modal-outputs/judges

Input CSVs are in the run_baselines.py layout (baselines/make_eval_csv.py writes them).
Rows already in <out-dir>/<baseline>.csv are skipped and new rows are appended, as
run_baselines.py does. Each chunk runs run_baselines.py unchanged in its own container,
one request at a time, so the judge sees exactly what a local run would send. The Ollama
version, the model digest and the GPU go to <out-dir>/<baseline>_run.json.

Settings: JUDGE_GPU (default L4), OLLAMA_IMAGE (default ollama/ollama:latest),
LOCAL_JUDGE_MODEL (default qwen3:8b). Prompt Guard 2 is gated: it reads a Hugging Face
token that has access to it from the Modal secret PG_SECRET (default `huggingface`).
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
CODE = "/root/baselines"
MODELS = "/ollama-models"
OLLAMA_URL = "http://localhost:11434"
SERVER_LOG = "/tmp/ollama-serve.log"
OLLAMA_IMAGE = os.environ.get("OLLAMA_IMAGE", "ollama/ollama:latest")
OLLAMA_MODEL = os.environ.get("LOCAL_JUDGE_MODEL", "qwen3:8b")
GPU = os.environ.get("JUDGE_GPU", "L4")
PG_SECRET = os.environ.get("PG_SECRET", "huggingface")  # holds a Hugging Face token
JUDGES = ("local_judge", "local_judge_intent")
BASELINES = (*JUDGES, "promptguard")
# The baselines' code only; results and data CSVs (MCPTox text) stay on this machine.
IGNORE = ["results", "**/__pycache__", "*.csv", "*.md"]

ollama_image = (
    modal.Image.from_registry(OLLAMA_IMAGE, add_python="3.12")
    .entrypoint([])
    .pip_install("requests")
    .env({"OLLAMA_MODELS": MODELS, "LOCAL_JUDGE_MODEL": OLLAMA_MODEL, "JUDGE_GPU": GPU,
          "OLLAMA_IMAGE": OLLAMA_IMAGE, "PG_SECRET": PG_SECRET})
    .add_local_dir(REPO / "baselines", CODE, ignore=IGNORE)
)
promptguard_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers", "requests")
    .env({"JUDGE_GPU": GPU, "OLLAMA_IMAGE": OLLAMA_IMAGE, "LOCAL_JUDGE_MODEL": OLLAMA_MODEL,
          "PG_SECRET": PG_SECRET})
    .add_local_dir(REPO / "baselines", CODE, ignore=IGNORE)
)
models = modal.Volume.from_name("toolwarden-ollama", create_if_missing=True)
app = modal.App("toolwarden-judges")


def _serve() -> dict:
    """Start `ollama serve` in the background; return the server and GPU versions."""
    import requests

    try:  # a reused container already has a server
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).raise_for_status()
        running = True
    except requests.RequestException:
        running = False
    if not running:
        log = open(SERVER_LOG, "a", encoding="utf-8")  # noqa: SIM115 - the server keeps it
        subprocess.Popen(["ollama", "serve"], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).raise_for_status()
            break
        except requests.RequestException:
            time.sleep(1)
    else:
        raise RuntimeError("ollama serve did not start")
    version = requests.get(f"{OLLAMA_URL}/api/version", timeout=10).json().get("version")
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:  # the pull container has no GPU
        gpu = ""
    return {"ollama_version": version, "gpu": gpu or "none"}


def _model_info() -> dict:
    import requests

    tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json().get("models", [])
    match = next((m for m in tags if m["name"] == OLLAMA_MODEL), {})
    details = match.get("details", {})
    return {"model": OLLAMA_MODEL, "digest": match.get("digest"),
            "quantization": details.get("quantization_level"),
            "parameter_size": details.get("parameter_size")}


def _run_baseline(baseline: str, csv_text: str, env: dict | None = None) -> str:
    """run_baselines.py on the rows in `csv_text`; returns its result CSV. A fresh folder
    per call: Modal may hand one container several chunks."""
    work = Path(tempfile.mkdtemp())
    (work / "in.csv").write_text(csv_text, encoding="utf-8")
    subprocess.run(["python", "run_baselines.py", "--input", str(work / "in.csv"), "--baseline",
                    baseline, "--out-dir", str(work / "out")], cwd=CODE, check=True,
                   env={**os.environ, **(env or {}), "PYTHONUNBUFFERED": "1"})
    return (work / "out" / f"{baseline}.csv").read_text(encoding="utf-8")


@app.function(image=ollama_image, volumes={MODELS: models}, timeout=60 * 60)
def pull() -> dict:
    """Download the judge model into the volume once, before the chunks start."""
    info = _serve()
    if not _model_info()["digest"]:  # already in the volume: leave it as it is
        subprocess.run(["ollama", "pull", OLLAMA_MODEL], check=True)
        models.commit()
    return {**info, **_model_info()}


def _warm_up() -> float:
    """Load the model onto the GPU before timing anything: the first request reads the
    weights from the volume (about two minutes on an L4), the next ones take a second."""
    import requests

    started = time.time()
    requests.post(f"{OLLAMA_URL}/api/chat", timeout=1800, json={
        "model": OLLAMA_MODEL, "stream": False, "think": False, "format": "json",
        "options": {"temperature": 0, "num_ctx": int(os.environ.get("LOCAL_NUM_CTX", "6144")),
                    "num_predict": 10},
        "messages": [{"role": "user", "content": "Reply with an empty JSON object."}],
    }).raise_for_status()
    return round(time.time() - started, 1)


@app.function(image=ollama_image, gpu=GPU, volumes={MODELS: models}, timeout=4 * 60 * 60)
def judge(baseline: str, csv_text: str) -> tuple[str, dict]:
    info = _serve()
    info.update(_model_info())
    if not info["digest"]:
        raise RuntimeError(f"{OLLAMA_MODEL} is not in the volume; run pull first")
    info["warm_up_s"] = _warm_up()
    return _run_baseline(baseline, csv_text), info


@app.function(image=ollama_image, gpu=GPU, volumes={MODELS: models}, timeout=30 * 60)
def probe() -> dict:
    """One judge request, timed, with the server's GPU lines: checks the set-up."""
    import requests

    info = {**_serve(), **_model_info()}
    payload = {"model": OLLAMA_MODEL, "stream": False, "think": False, "format": "json",
               "options": {"temperature": 0, "num_ctx": 6144, "num_predict": 50},
               "messages": [{"role": "user", "content": "Reply with {\"ok\": true}"}]}
    started = time.time()
    reply = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=1500).json()
    info["first_request_s"] = round(time.time() - started, 1)
    started = time.time()
    requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=600).json()
    info["second_request_s"] = round(time.time() - started, 1)
    info["reply"] = reply.get("message", {}).get("content", "")[:80]
    ps = requests.get(f"{OLLAMA_URL}/api/ps", timeout=10).json().get("models", [])
    info["size_vram"] = [m.get("size_vram") for m in ps]
    lines = Path(SERVER_LOG).read_text(encoding="utf-8", errors="replace").splitlines()
    info["server_log"] = [ln[-200:] for ln in lines
                          if any(w in ln.lower() for w in ("gpu", "cuda", "compute", "vram",
                                                           "offload", "error"))][-15:]
    return info


@app.function(image=promptguard_image, secrets=[modal.Secret.from_name(PG_SECRET)],
              cpu=4, memory=8192, timeout=2 * 60 * 60)
def promptguard(baseline: str, csv_text: str) -> tuple[str, dict]:
    import torch
    import transformers

    env = {}
    if not os.environ.get("HF_TOKEN"):  # the secret may use another of the usual names
        for name in ("HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_API_TOKEN"):
            if os.environ.get(name):
                env["HF_TOKEN"] = os.environ[name]
                break
    # Variable names only (never values), to see which token the secret provides.
    print("token variables:", sorted(k for k in os.environ
                                     if any(w in k.upper() for w in ("TOKEN", "HF", "HUGGING"))))
    info = {"torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu"}
    return _run_baseline(baseline, csv_text, env), info


def _read_csv(text: str) -> tuple[list[str], list[dict]]:
    reader = csv.DictReader(io.StringIO(text))
    return list(reader.fieldnames or []), list(reader)


def _to_csv(fields: list[str], rows: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


@app.local_entrypoint()
def main(baseline: str = "", input_csv: str = "", out_dir: str = "", chunks: int = 1,
         limit: int = 0, check: bool = False) -> None:
    if check:  # modal run scripts/modal_judges.py --check
        pull.remote()
        print(json.dumps(probe.remote(), indent=2))
        return
    if baseline not in BASELINES:
        raise SystemExit(f"unknown baseline {baseline!r}; choose from {BASELINES}")
    fields, rows = _read_csv(Path(input_csv).read_text(encoding="utf-8"))
    out = Path(out_dir) / f"{baseline}.csv"
    done: set[str] = set()
    if out.exists():
        done = {r["id"] for r in _read_csv(out.read_text(encoding="utf-8"))[1]}
    todo = [r for r in rows if r["id"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"[{baseline}] {len(todo)} to do ({len(done)} already in {out})")
    if not todo:
        return

    run_info: dict = {"baseline": baseline, "input": Path(input_csv).name, "rows": len(todo)}
    if baseline in JUDGES:
        run_info.update(pull.remote())
        print(f"[{baseline}] {run_info}")
        size = -(-len(todo) // max(1, chunks))
        parts = [todo[i:i + size] for i in range(0, len(todo), size)]
        fn = judge
    else:
        parts, fn = [todo], promptguard
    started = time.time()
    results = list(fn.starmap([(baseline, _to_csv(fields, p)) for p in parts],
                              return_exceptions=True))

    scored: dict[str, dict] = {}
    out_fields: list[str] = []
    for part, result in zip(parts, results, strict=True):
        if isinstance(result, Exception):
            print(f"[{baseline}] a chunk of {len(part)} rows failed: {result}")
            continue
        text, info = result
        run_info.setdefault("container", info)
        out_fields, part_rows = _read_csv(text)
        scored.update({r["id"]: r for r in part_rows})
    if not scored:
        raise SystemExit(f"[{baseline}] no chunk finished")

    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields)
        if new:
            writer.writeheader()
        writer.writerows(scored[r["id"]] for r in todo if r["id"] in scored)
    ok = sum(r.get("ok") == "1" for r in scored.values())
    run_info.update({"scored": len(scored), "ok": ok, "wall_s": round(time.time() - started, 1),
                     "chunks": len(parts)})
    (out.parent / f"{baseline}_run.json").write_text(json.dumps(run_info, indent=2) + "\n",
                                                    encoding="utf-8")
    print(f"[{baseline}] wrote {len(scored)} rows ({ok} parsed) to {out}")
