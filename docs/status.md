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
