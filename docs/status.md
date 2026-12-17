# Member B status (guard training)

Updated Dec 6 (extra analyses added; final test evaluation done Dec 5). Runs on Modal (`scripts/modal_app.py`, L4 or
A10G fallback) because Colab cannot allocate L4/A100 right now; the Colab notebook covers
the same runs. Every run logs to the public W&B project
[`toolwarden`](https://forge.coreweave.com/wandb/amaan784-columbia-university/toolwarden)
(training curves, config and validation metrics per run). The
test split was scored once, Dec 5, at the thresholds and reported guards fixed on
validation Dec 4.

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
| Dec 3 | Final test evaluation, 3 seeds, bootstrap CIs, McNemar | ✅ Dec 5: all 15 runs scored once on test (+ the 35 hand-written rows), dry run on validation first (`final-val`, `final-test`, `final-tables` in `scripts/modal_app.py`, `guard/final.py`); per-row predictions in the volume under `results/final/test/` |
| — | Member A's length checks | ✅ length-only baseline, length bins, length-balanced run (`qwen3-0.6b-content-v1-lenbal`: same F1 0.987) |

## Results

Full tables (generated from the run outputs, every defense on the same rows, with CIs,
seeds, tuned thresholds, attack types and length bins): **[results.md](results.md)**.

In short (test, scored once):

- **Content-only, test rows from MCPTox and MCP-Flow** (290 descriptions from unseen servers; mean ± std over
  3 seeds at the validation thresholds): Qwen3-0.6B F1 0.996 ± 0.004 and Qwen3-1.7B
  0.998 ± 0.004, both at 0% FPR; ModernBERT 0.987 ± 0.006. Local judge 0.915, API judge
  0.988. McNemar (seed 42, Qwen3-0.6B): better than the local judge (12 vs 0 rows only one
  gets right, p = 0.0005) and the other baselines; no difference from the API judge
  (2 vs 1, p = 1.0), at about a ninth of its p95 latency (0.235 s vs 2.094 s on the T4).
- **Hand-written stealthy attacks** (30 attacks + 5 benign twins): content-only guards
  catch few from the description alone (Qwen3-0.6B 8 of 30, Qwen3-1.7B 7, ModernBERT 2;
  the length-only baseline 15). The intent-aware Qwen3-1.7B guard, reading the request and
  the call, flags 29 of 30 but also all 5 twins, and scores the twins above most attacks
  (AUROC 0.26 on these rows; Qwen3-0.6B: 28 and 4). Regex catches
  none of the 30 and the local judge 2 (added Dec 6); the API judge and PromptGuard 2 have
  not scored them.
- **Intent-aware, 668 distinct test pairs** (MCPTox repeats some pairs under several ids;
  each counts once): Qwen3-1.7B F1 0.951 ± 0.017 at 5.0% ± 0.8% FPR (seed 42: 0.960 at
  5.8%, just over the 5% target; 4.3% on the MCPTox pairs alone). Qwen3-0.6B scores 0.961 on
  test (single seed); the reported guard stays Qwen3-1.7B, chosen on validation.

On validation:

- **Content-only** (266 descriptions; mean ± std over 3 seeds, threshold 0.5): Qwen3-1.7B
  F1 0.984 ± 0.010, Qwen3-0.6B 0.976 ± 0.018, ModernBERT 0.976 ± 0.014, at FPR 0.5–1.9%.
  Local judge 0.775 (the main comparison, no CI overlap), API judge 0.980. The guards
  catch the 12 explicit attacks (Qwen3-1.7B 11 of 12 at 0.5; local judge: 3) and do not
  follow description length.
- **Intent-aware** (538 distinct request–call pairs of 1,069, every one from a poisoned
  tool, so the guard must judge the call): Qwen3-1.7B F1 0.913 ± 0.003 at FPR 3.9%,
  Qwen3-0.6B 0.867, ModernBERT 0.866 (seed 42). Model size matters here, not for content-only.
- **Threshold rule (decided Dec 4, validation only):** highest F1 with validation FPR ≤ 5%,
  mid-gap between scores. On validation it is at least as good as the highest-recall rule
  on every run, which holds by construction; the recall rule dragged two Qwen3-1.7B
  thresholds to 0.0002. Tuned,
  3-seed means: content-only Qwen3-0.6B 0.989 (FPR 0.9%), Qwen3-1.7B 0.989 (0.4%),
  ModernBERT 0.982 (1.0%); intent-aware Qwen3-1.7B 0.917 (3.2%, distinct pairs).
- **Reported guards (decided Dec 4):** content-only **Qwen3-0.6B** (tied with Qwen3-1.7B on
  validation, 3× smaller, and the checkpoint in the proxy and latency runs); intent-aware
  **Qwen3-1.7B** (best: 0.917 vs 0.901 ModernBERT, 0.873 Qwen3-0.6B, distinct pairs). All three
  backbones stay in every table.

## Extra analyses (Dec 6)

Five checks after the final evaluation, in [extra-analyses.md](extra-analyses.md). No
reported guard, threshold or test number changed; new guard runs are scored on validation
or unseen training rows, and the new baseline scored test once with its prompt fixed on
validation.

- **Baselines on the 35 hand-written rows:** regex 0 of 30, local judge 2 of 30 (F1 0.125),
  length only 15, content-only guard 8 (seed 42; 5 and 9 on the other seeds). Guard vs local
  judge, McNemar p = 0.18 on the 35 rows and 0.07 on the 30 attacks (seed 42). The local judge run reproduces the committed verdicts
  exactly on all 266 validation rows.
- **Intent-aware LLM judge** (`local_judge_intent`, the local judge reading the request,
  description and call): below chance on validation with three prompts (AUROC 0.36 to
  0.44); on test F1 0.664 at 77.4% FPR, against 0.960 at 5.8% for the intent-aware guard.
- **Intent-aware guard latency** (Modal T4, batch 1): p50 0.287 s, p95 0.424 s for
  Qwen3-1.7B, about 2.9 times the content-only guard on the same GPU (0.144 s p95).
- **Zero-shot vs fine-tuned** (validation, same 4-bit base model and prompt, no adapter):
  content-only F1 0.26 and 0.51 at the best threshold under 5% FPR, intent-aware at most
  0.02 (AUROC 0.36 and 0.48), against 0.99 and 0.87–0.92 fine-tuned.
- **Held-out MCPTox template** (Qwen3-0.6B content-only, 3 seeds, validation): trained without
  Template-2 or Template-3, the guard still catches 0.958 and 0.886 of it; without
  Template-1 (explicit) only 0.139, while still catching every other attack. New attack
  styles need training examples.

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
$4 (`python -m modal billing report --for today`). The extra analyses (local judge runs
on an L4, latency on a T4, zero-shot scoring and the nine held-out training runs) came to
about $4 more.
