# Colab setup

Notebook: [`notebooks/colab_qlora_smoke.ipynb`](../notebooks/colab_qlora_smoke.ipynb).

## Runtime

- **Training:** L4 or A100 (Colab Pro, student accounts). bf16 is used automatically.
- **Latency:** always a T4, measured by Member C's harness, not in this notebook.
  On a T4 the guard falls back to fp16 automatically.
- Check compute-unit usage; each member can run jobs on their own account in parallel.

## Steps

1. Runtime > Change runtime type > L4 (or A100).
2. The repo is private, so add a read-only GitHub token as a Colab secret named
   `GITHUB_TOKEN` (key icon in the left bar). The first cell clones `main` (or pulls it
   on a rerun) and installs `.[train,gpu,track]`.
3. Storage, set in the second cell:
   - `USE_DRIVE = False` (default): Member A's four files are uploaded with a file
     picker, outputs stay in `/content/outputs`, and the last cell downloads them as a
     zip. Use this while `drive.mount` fails on the account ("credential propagation
     was unsuccessful").
   - `USE_DRIVE = True`: checkpoints go to `/content/drive/MyDrive/toolwarden/checkpoints`
     (shared folder path **to be confirmed by the team**) and the data is read from the
     team folder.
   - `USE_WANDB = True` logs the real training runs to W&B; needs a `WANDB_API_KEY`
     Colab secret (see [guard-training.md](guard-training.md)).
4. **Oct 31 smoke test:** generate dummy data, train `configs/smoke-qwen3-0.6b.yaml`
   (30 steps), then run `guard.predict` on validation. Done when the loss goes down,
   `adapter/` is saved on Drive and predictions are written.
5. **Nov 3 benchmark:** run `guard.benchmark` for the three backbones and paste the
   table into [status.md](status.md).
6. **First content-only runs (Nov 8 / Nov 12):** the notebook copies Member A's
   processed files (`mcptox_poisoned`, `mcptox_clean`, `registry_benign`,
   `mcptox_pairs`, all `.jsonl` with splits) to `data/processed/`, runs
   `python -m data.build_guard_data`, then trains `configs/qwen3-0.6b-content.yaml` and
   `configs/modernbert-content.yaml` and scores validation with `--results-csv`.
7. **Compare with the baselines:** run Member C's `baselines/metrics.py` with
   `--splits val` on the guard and baseline results (the notebook's last cell).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `load_in_4bit needs a CUDA GPU` | select a GPU runtime |
| `... not found. Copy Member A's processed files into data/processed/` | copy them from Drive and run `python -m data.build_guard_data`, or use the smoke config |
| `git clone` asks for a username | the `GITHUB_TOKEN` secret is missing or has no access to the repo |
| `N rows have no split` | the file has not been split by server yet (Member A, Nov 5) |
| CUDA out of memory on Qwen3-1.7B | lower `train.batch_size`, raise `train.grad_accum`, or `model.max_seq_length=512` |
| Qwen3 not recognised | `pip install -U "transformers>=4.51"` |
| `SequenceTooLong: row ... does not fit in max_seq_length=...` | raise `model.max_seq_length` (e.g. `--set model.max_seq_length=1536`) |
| Many `rows clipped in tokens` for intent-aware runs | expected for long MCPTox descriptions; consider `max_seq_length=1536` if memory allows |
| Smoke test passes but real data behaves differently | dummy rows are short and never clipped; check the clipped-row count in the log |
