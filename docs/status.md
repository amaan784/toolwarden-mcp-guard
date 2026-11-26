# Member B status (guard training)

Updated Nov 26. Runs on Modal (`scripts/modal_app.py`, L4 or A10G fallback) because
Colab cannot allocate L4/A100 right now; the Colab notebook covers the same runs.
Every run logs to the private W&B project `toolwarden`. All numbers below are on the
**validation** split (74 malicious, 192 benign); the test split is untouched until Dec 3.

## Milestones

| Due | Task | Status |
|---|---|---|
| Oct 31 | QLoRA on Qwen3-0.6B with dummy data, end to end | ✅ Nov 25: accuracy 1.0 on the dummy validation rows |
| Nov 3 | Memory/speed for ModernBERT-base, Qwen3-0.6B, Qwen3-1.7B | ✅ Nov 16 (table below) |
| Nov 5 | Content-only and intent-aware input formats | ✅ `guard/formats.py`, [input-formats.md](input-formats.md) |
| Nov 8 | Config-driven training script, fixed seeds, checkpoints | ✅ `guard/config.py`, `guard/train.py` |
| Nov 8 / 12 | First content-only runs (Qwen3-0.6B, ModernBERT), validation F1/FPR | ✅ Nov 25 (results below) |
| Nov 18 | v1.0 training set + Qwen3-1.7B | ✅ Nov 26. v1.0 train/validation rows are exactly the rows used here; its stealthy set is test-only |
| Nov 21 | 3 seeds per content-only model + results sheet | ⏳ seeds 1 and 2 running; sheet: `guard/results_sheet.py` + W&B |
| Nov 22 | Best content-only checkpoint to Member C | ⏳ to download from the Modal volume |
| Nov 29 | Intent-aware guard trained, checkpoint to Member C | ☐ next |
| Dec 2 | Thresholds at FPR ≤ 5% (validation), ablations | code ready: `guard/tune.py`; first thresholds below |
| Dec 3 | Final test evaluation, 3 seeds, bootstrap CIs, McNemar | code ready: `guard/significance.py` + `baselines/metrics.py` |
| — | Member A's length checks | ✅ length-only baseline, length bins (below); length-balanced training ready (`data.length_balance`) |

## Content-only results (validation, seed 42, threshold 0.5)

From `baselines/metrics.py` on the same 266 rows for every defense; 95% bootstrap CIs.

| Defense | Precision | Recall | F1 [95% CI] | FPR | AUROC | Training |
|---|---|---|---|---|---|---|
| Regex | 0.941 | 0.216 | 0.352 [0.235, 0.474] | 0.5% | 0.607 | — |
| PromptGuard 2 | 0.000 | 0.000 | 0.000 | 0.5% | 0.658 | — |
| Length only (Member A's check) | 0.448 | 0.811 | 0.577 | 38.5% | 0.691 | — |
| Local judge (Qwen3-8B) | 0.909 | 0.676 | 0.775 [0.695, 0.848] | 2.6% | 0.826 | — |
| API judge (Claude Haiku) | 0.961 | 1.000 | 0.980 [0.961, 1.000] | 1.6% | 0.997 | — |
| **ModernBERT-base** | 0.974 | 1.000 | **0.987** [0.967, 1.000] | 1.0% | 1.000 | 0.9 min |
| **Qwen3-0.6B (QLoRA)** | 0.974 | 1.000 | **0.987** [0.967, 1.000] | 1.0% | 1.000 | 5.2 min |
| **Qwen3-1.7B (QLoRA)** | 0.986 | 0.986 | **0.986** | 0.5% | 1.000 | 7.5 min |

Training times on an A10G (no L4 was free). All three guards are well above the local
judge (no CI overlap) and level with the API judge (overlapping CIs). On the 12 explicit
attacks, where the local judge catches 25%, the guards catch all 12.

## Length bins (validation): recall on malicious / FPR on benign

| Defense | short < 100 (5 / 104) | medium 100–300 (56 / 50) | long ≥ 300 (13 / 38) |
|---|---|---|---|
| Length only | 0.20 / 6.7% | 0.82 / 58% | 1.00 / 100% |
| Local judge | 1.00 / 0% | 0.57 / 8% | 1.00 / 2.6% |
| API judge | 1.00 / 0% | 1.00 / 4% | 1.00 / 2.6% |
| ModernBERT | 1.00 / 0% | 1.00 / 4% | 1.00 / 0% |
| Qwen3-0.6B | 1.00 / 0% | 1.00 / 4% | 1.00 / 0% |
| Qwen3-1.7B | 1.00 / 0% | 0.98 / 2% | 1.00 / 0% |

(counts in brackets: malicious / benign rows per bin). The guards do not follow length:
they flag none of the 38 long benign descriptions, where the length-only model flags all
of them, and catch all 5 short attacks. Only 5 short attacks exist before the
hand-written stealthy test set, so the short-bin recall is weak evidence on its own.

## Thresholds (validation, FPR ≤ 5%)

First pass (Nov 26): Qwen3-0.6B and Qwen3-1.7B reach recall 1.000 at FPR 0.5% (F1 0.993),
ModernBERT recall 1.000 at FPR 1.0% (F1 0.987). The tuning rule was then changed to put
the threshold mid-gap between scores (same decisions, more margin), and the thresholds are
being re-tuned with the seed runs.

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

## Fixes along the way

| Problem | Fix |
|---|---|
| Long rows truncated from the right (answer slot / poison tail lost) | token-budget fitting in `guard/data.py`, no tokenizer truncation |
| ModernBERT stayed on the CPU in the benchmark and `GuardScorer` | `place_on_device` |
| A server could appear in two splits | `check_server_disjoint` raises `SplitLeak` |
| transformers 5 removed `warmup_ratio` (Nov 16 smoke run crashed) | `warmup_steps` computed from the ratio |
| ModernBERT full fine-tune in bf16/fp16 weights | fp32 weights + mixed precision |
| Modal launch with W&B on failed ("3 dependencies but 4 object ids") | launch settings baked into the image |

## Cost so far

Modal (A10G): about $0.20 for the smoke test, Qwen3-0.6B and ModernBERT, plus the
Qwen3-1.7B run; see `python -m modal billing report --for today`.
