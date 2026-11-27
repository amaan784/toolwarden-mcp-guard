# Colab setup

Notebook: [`notebooks/colab_qlora_smoke.ipynb`](../notebooks/colab_qlora_smoke.ipynb). It
runs the same steps as the Modal runner ([guard-training.md](guard-training.md#running-on-modal)),
one cell at a time. If Colab cannot allocate an L4 or A100, use Modal instead.

## Runtime

- **Training:** L4 or A100 (Colab Pro, student accounts). bf16 is used automatically;
  on a T4 the guard falls back to fp16.
- **Latency:** measured on a T4 by Member C, not in this notebook (see
  [team-dependencies.md](team-dependencies.md#latency)).

## Setup (first two cells)

1. Runtime > Change runtime type > L4 (or A100).
2. The repo is private, so add a read-only GitHub token as a Colab secret named
   `GITHUB_TOKEN` (key icon in the left bar). The first cell clones `main` (or pulls it
   on a rerun) and installs `.[train,gpu,track]`.
3. The second cell sets where data and outputs live:
   - `USE_DRIVE = False` (default): upload Member A's four files (`mcptox_poisoned`,
     `mcptox_clean`, `registry_benign`, `mcptox_pairs`, all `.jsonl`) with the file
     picker. Outputs stay in `/content/outputs`, and section 6 downloads them as a zip.
     Use this while `drive.mount` fails ("credential propagation was unsuccessful").
   - `USE_DRIVE = True`: checkpoints go to `/content/drive/MyDrive/toolwarden/checkpoints`
     and the data is read from the team Drive folder.
   - `USE_WANDB = True` logs the training runs to W&B; needs a `WANDB_API_KEY` Colab
     secret (see [guard-training.md](guard-training.md#tracking-with-weights--biases-optional)).

## Notebook sections

| Section | What it runs |
|---|---|
| 1 | Smoke test: QLoRA on Qwen3-0.6B, 30 steps on dummy data, then `guard.predict` |
| 2 | Memory/speed benchmark for the three backbones (`guard.benchmark`) |
| 3 | Copies the four files to `data/processed/`, runs `data.build_guard_data`, trains Qwen3-0.6B and ModernBERT content-only and scores validation with `--results-csv` |
| 3b | Qwen3-1.7B content-only |
| 3c | Seeds 1 and 2 of the model named in `BEST` |
| 4 | Every content-only guard next to the four baselines (`baselines/metrics.py --splits val`) |
| 5 | Intent-aware runs for the three backbones |
| 6 | Zips the outputs for download (adapters, configs, predictions, results; no intermediate checkpoints or full ModernBERT weights) |

Each section can be run on its own once the first two cells and section 3's data cell
have run.

## Troubleshooting

| Symptom | Fix |
|---|---|
| No L4/A100 available, or the runtime never connects | use Modal ([guard-training.md](guard-training.md#running-on-modal)) |
| `load_in_4bit needs a CUDA GPU` | select a GPU runtime |
| `rerun the second cell to upload the data files` | the four `.jsonl` files are not in `/content`; rerun the second cell and pick them |
| `... not found. Copy Member A's processed files into data/processed/` | run section 3's data cell (or `python -m data.build_guard_data`), or use the smoke config |
| `git clone` asks for a username | the `GITHUB_TOKEN` secret is missing or has no access to the repo |
| `N rows have no split` | the files have not been split by server yet (`data/assign_splits.py`) |
| CUDA out of memory on Qwen3-1.7B | lower `train.batch_size`, raise `train.grad_accum`, or `model.max_seq_length=512` |
| Qwen3 not recognised | `pip install -U "transformers>=4.51"` |
| `SequenceTooLong: row ... does not fit in max_seq_length=...` | raise `model.max_seq_length` (e.g. `--set model.max_seq_length=1536`) |
| Many `rows clipped in tokens` for intent-aware runs | expected for long MCPTox descriptions; consider `max_seq_length=1536` if memory allows |
