# Member B status (guard training)

Branch: `feat/guard-training-pipeline`. "Code ready" means written and committed
but **not yet run**. The GPU steps must be run on Colab.

## Phase 1 (Oct 27 – Nov 8)

| Due | Task | Code | Run on Colab | Blocked by |
|---|---|---|---|---|
| Oct 31 | QLoRA on Qwen3-0.6B with dummy data, end to end | ready: `guard/`, `configs/smoke-qwen3-0.6b.yaml`, notebook | ☐ | none |
| Nov 3 | Memory/speed for ModernBERT-base, Qwen3-0.6B, Qwen3-1.7B | ready: `guard/benchmark.py` | ☐ | none |
| Nov 5 | Content-only and intent-aware input formats | ready: `guard/formats.py`, [input-formats.md](input-formats.md) | n/a | none |
| Nov 8 | Config-driven training script, fixed seeds, Drive checkpoints | ready: `guard/config.py`, `guard/train.py` | n/a | Drive path confirmation (all) |
| Nov 8 | First sanity training on MCPTox train servers | ready | ☐ | **Member A**: parsed MCPTox with splits |
| Nov 6 | Shared metrics module (with C) | not written here, owned by C | n/a | **Member C** |

## Benchmark results (Nov 3)

_To fill in from `python -m guard.benchmark` on Colab:_

| model | gpu | seq_len | batch_size | peak_memory_gb | step_seconds | tokens_per_second | trainable_params |
|---|---|---|---|---|---|---|---|
| ModernBERT-base | | 512 | 4 | | | | |
| Qwen3-0.6B (QLoRA) | | 512 | 4 | | | | |
| Qwen3-1.7B (QLoRA) | | 512 | 4 | | | | |

## Later milestones (not started)

| Due | Task |
|---|---|
| Nov 22 | Content-only guard trained with validation results; checkpoint to C for the proxy |
| Nov 29 | Intent-aware guard trained; checkpoint to C for latency runs |
| Dec 1–3 | Ablation across backbones; thresholds tuned to ≤5% FPR on validation; final test evaluation once, 3 seeds |
| Dec 11 | Report: method, accuracy results, ablations |
