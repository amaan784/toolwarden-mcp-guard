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

## Review fixes (Nov 8)

Findings from an external code review of the GPU paths, all fixed on this branch:

| Finding | Fix |
|---|---|
| Long rows truncated from the right: label word / answer slot / poison tail lost | token-budget fitting in `guard/data.py`, no tokenizer truncation in training or scoring |
| ModernBERT stayed on CPU in the benchmark and `GuardScorer` | `place_on_device`; benchmark refuses non-CUDA models and records the device |
| Causal full fine-tune reloaded Hub weights instead of `model/` | `load_trained` reads `run_dir/model/` |
| A server could appear in two splits | `check_server_disjoint` raises `SplitLeak` (splits stay Member A's job) |
| 4-bit with LoRA disabled accepted; `--steps 0` crashed | both rejected with clear errors |

Still to confirm on Colab: the smoke test, and one long MCPTox row through
`guard.train` and `guard.predict` once Member A's file lands.

## Benchmark results (Nov 3 task, run Nov 16)

`python -m guard.benchmark` on a Colab L4 (24 GB), 5 timed optimizer steps on a synthetic
batch. Qwen3 is 4-bit NF4 + LoRA r=16; ModernBERT is a full fine-tune. All three fit
easily at 1024 tokens.

| model | gpu | seq_len | batch_size | peak_memory_gb | step_seconds | tokens_per_second | trainable_params |
|---|---|---|---|---|---|---|---|
| ModernBERT-base | NVIDIA L4 | 512 | 4 | 3.18 | 0.118 | 17,340 | 149,606,402 |
| Qwen3-0.6B (QLoRA) | NVIDIA L4 | 512 | 4 | 4.92 | 0.625 | 3,277 | 10,092,544 |
| Qwen3-1.7B (QLoRA) | NVIDIA L4 | 512 | 4 | 6.56 | 1.289 | 1,589 | 17,432,576 |
| ModernBERT-base | NVIDIA L4 | 1024 | 4 | 4.46 | 0.209 | 19,624 | 149,606,402 |
| Qwen3-0.6B (QLoRA) | NVIDIA L4 | 1024 | 4 | 8.62 | 1.560 | 2,626 | 10,092,544 |
| Qwen3-1.7B (QLoRA) | NVIDIA L4 | 1024 | 4 | 10.49 | 2.930 | 1,398 | 17,432,576 |

The same run's smoke test stopped before training: transformers 5 removed
`warmup_ratio` from `TrainingArguments`. Fixed by passing `warmup_steps`
(`guard/train.py`); checked end to end on CPU with tiny Qwen3 and ModernBERT models on
transformers 5.24 / TRL 1.18.

## Later milestones (not started)

| Due | Task |
|---|---|
| Nov 22 | Content-only guard trained with validation results; checkpoint to C for the proxy |
| Nov 29 | Intent-aware guard trained; checkpoint to C for latency runs |
| Dec 1–3 | Ablation across backbones; thresholds tuned to ≤5% FPR on validation; final test evaluation once, 3 seeds |
| Dec 11 | Report: method, accuracy results, ablations |
