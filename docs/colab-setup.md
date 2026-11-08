# Colab setup

Notebook: [`notebooks/colab_qlora_smoke.ipynb`](../notebooks/colab_qlora_smoke.ipynb).

## Runtime

- **Training:** L4 or A100 (Colab Pro, student accounts). bf16 is used automatically.
- **Latency:** always a T4, measured by Member C's harness, not in this notebook.
  On a T4 the guard falls back to fp16 automatically.
- Check compute-unit usage; each member can run jobs on their own account in parallel.

## Steps

1. Runtime > Change runtime type > L4 (or A100).
2. Clone the branch and install:
   ```bash
   !git clone -b feat/guard-training-pipeline https://github.com/amaan784/toolwarden-mcp-guard.git
   %cd toolwarden-mcp-guard
   !pip install -q -e ".[train,gpu]"
   ```
3. Mount Drive. Checkpoints go to `/content/drive/MyDrive/toolwarden/checkpoints`
   (shared folder path **to be confirmed by the team**). If Drive is not mounted,
   `guard.train` stops with a message; pass `--set output_dir=outputs` for a
   throwaway local run.
4. **Oct 31 smoke test:** generate dummy data, train `configs/smoke-qwen3-0.6b.yaml`
   (30 steps), then run `guard.predict` on validation. Done when the loss goes down,
   `adapter/` is saved on Drive and predictions are written.
5. **Nov 3 benchmark:** run `guard.benchmark` for the three backbones and paste the
   table into [status.md](status.md).
6. **Nov 8 first sanity run:** copy Member A's `mcptox.jsonl` (with splits) to
   `data/processed/` and train `configs/qwen3-0.6b-content.yaml` for one epoch.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `load_in_4bit needs a CUDA GPU` | select a GPU runtime |
| `... not found. This file comes from Member A's MCPTox parser` | Member A's data has not landed; use the smoke config |
| `N rows have no split` | the file has not been split by server yet (Member A, Nov 5) |
| CUDA out of memory on Qwen3-1.7B | lower `train.batch_size`, raise `train.grad_accum`, or `model.max_seq_length=512` |
| Qwen3 not recognised | `pip install -U "transformers>=4.51"` |
| `SequenceTooLong: row ... does not fit in max_seq_length=...` | raise `model.max_seq_length` (e.g. `--set model.max_seq_length=1536`) |
| Many `rows clipped in tokens` for intent-aware runs | expected for long MCPTox descriptions; consider `max_seq_length=1536` if memory allows |
| Smoke test passes but real data behaves differently | dummy rows are short and never clipped; check the clipped-row count in the log |
