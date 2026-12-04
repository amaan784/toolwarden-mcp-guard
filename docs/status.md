# Member B status (guard training)

Updated Dec 4 (all training done; threshold rule and reported guards decided). Runs on Modal (`scripts/modal_app.py`, L4 or A10G fallback) because
Colab cannot allocate L4/A100 right now; the Colab notebook covers the same runs.
Every run logs to the private W&B project [`toolwarden`](https://forge.coreweave.com/wandb/amaan784-columbia-university/toolwarden) (training curves,
config and validation metrics per run; ask Member B for access). All numbers are on the
**validation** split; the test split has not been scored yet.

## Milestones

| Due | Task | Status |
|---|---|---|
| Oct 31 | QLoRA on Qwen3-0.6B with dummy data, end to end | ✅ Nov 25: accuracy 1.0 on the dummy validation rows |
| Nov 3 | Memory/speed for ModernBERT-base, Qwen3-0.6B, Qwen3-1.7B | ✅ Nov 16 (table below) |
| Nov 5 | Content-only and intent-aware input formats | ✅ `guard/formats.py`, [input-formats.md](input-formats.md) |
| Nov 8 | Config-driven training script, fixed seeds, checkpoints | ✅ `guard/config.py`, `guard/train.py` |
| Nov 8 / 12 | First content-only runs (Qwen3-0.6B, ModernBERT), validation F1/FPR | ✅ Nov 25 (results below) |
| Nov 18 | v1.0 training set + Qwen3-1.7B | ✅ Nov 25. v1.0 train/validation rows are exactly the rows used here; its stealthy set is test-only |
| Nov 21 | 3 seeds per content-only model + results sheet | ✅ Nov 25: seeds 42, 1, 2 for all three backbones; sheet: `guard/results_sheet.py` + W&B |
| Nov 22 | Best content-only checkpoint to Member C | ✅ ready: `qwen3-0.6b-content-v1` (31 MB, threshold 0.973); to upload to the team Drive |
| Nov 29 | Intent-aware guard trained, checkpoint to Member C | ✅ Nov 25: all three backbones, 3 seeds for the best (Qwen3-1.7B); checkpoint `qwen3-1.7b-intent-v1` (45 MB, threshold 0.547 under the F1 rule) ready; to upload |
| Dec 2 | Thresholds at FPR ≤ 5% (validation), ablations | ✅ Dec 4: **F1 rule** chosen (highest F1 at validation FPR ≤ 5%; the recall rule is kept as a sensitivity check); every run's `threshold.json` holds it; ablation numbers in results.md |
| Dec 3 | Final test evaluation, 3 seeds, bootstrap CIs, McNemar | code ready: `guard/significance.py` + `baselines/metrics.py` |
| — | Member A's length checks | ✅ length-only baseline, length bins, length-balanced run (`qwen3-0.6b-content-v1-lenbal`: same F1 0.987) |

## Results

Full tables (generated from the run outputs, every defense on the same rows, with CIs,
seeds, tuned thresholds, attack types and length bins): **[results.md](results.md)**.

In short (validation):

- **Content-only** (266 descriptions; mean ± std over 3 seeds, threshold 0.5): Qwen3-1.7B
  F1 0.984 ± 0.010, Qwen3-0.6B 0.976 ± 0.018, ModernBERT 0.976 ± 0.014, at FPR 0.5–1.9%.
  Local judge 0.775 (the main comparison, no CI overlap), API judge 0.980. The guards
  catch all 12 explicit attacks (local judge: 3) and do not follow description length.
- **Intent-aware** (1,069 request–call pairs, every one from a poisoned tool, so the guard
  must judge the call): Qwen3-1.7B F1 0.923 ± 0.006 at FPR 2.9%, Qwen3-0.6B 0.882,
  ModernBERT 0.868 (seed 42). Model size matters here, not for content-only.
- **Threshold rule (decided Dec 4, validation only):** highest F1 with validation FPR ≤ 5%,
  mid-gap between scores. On all 15 runs it is at least as good as the highest-recall rule
  (higher F1 on 5, equal on 10), which dragged two Qwen3-1.7B thresholds to 0.0002. Tuned,
  3-seed means: content-only Qwen3-0.6B 0.989 (FPR 0.9%), Qwen3-1.7B 0.989 (0.4%),
  ModernBERT 0.982 (1.0%); intent-aware Qwen3-1.7B 0.927 (2.4%).
- **Reported guards (decided Dec 4):** content-only **Qwen3-0.6B** (tied with Qwen3-1.7B on
  validation, 3× smaller, and the checkpoint in the proxy and latency runs); intent-aware
  **Qwen3-1.7B** (clearly best: 0.927 vs 0.907 ModernBERT, 0.890 Qwen3-0.6B). All three
  backbones stay in every table.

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

## Cost

Modal (A10G, as no L4 was free): all 19 training runs and the analysis came to about
$4 (`python -m modal billing report --for today`).
