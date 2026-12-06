# How the guard connects to the rest of the project

What the guard takes from the dataset and the baselines, and what it hands to the proxy,
the latency runs and the report.

## Into the guard

| From | What | How the guard uses it |
|---|---|---|
| `data/` (Member A) | `mcptox_poisoned`, `mcptox_clean`, `registry_benign`, `mcptox_pairs` (`.jsonl`, server-level `split` filled) in `data/processed/` | `python -m data.build_guard_data` writes `guard_descriptions.jsonl` (content-only) and `guard_pairs.jsonl` (intent-aware) |
| `data/` (Member A) | `data/eval/stealthy_eval.jsonl`: 35 hand-authored test rows (30 stealthy attacks + 5 benign twins) | added to both guard files for the final test evaluation: `python -m data.build_guard_data --processed-dir data/processed --extra data/eval/stealthy_eval.jsonl --extra-pairs data/eval/stealthy_eval.jsonl` (totals then match the data card: 1,837 descriptions, 7,547 pairs) |
| `baselines/` (Member C) | `results/<baseline>.csv`, `metrics.py`, `mcptox.csv` | the `compare` step puts the guard in the same table, on the same rows, with bootstrap CIs; if `mcptox.csv` is missing, `baselines/prepare_data.py` rebuilds it from the processed files ([command](guard-training.md#predict)) |

## Out of the guard

| To | What | Where |
|---|---|---|
| Proxy and latency (Member C) | content-only checkpoint `qwen3-0.6b-content-v1` (threshold 0.973) | team Drive |
| Proxy and latency (Member C) | intent-aware checkpoint `qwen3-1.7b-intent-v1` (threshold 0.547) | team Drive |
| Proxy (Member C) | `GuardScorer(run_dir).score_one(row)`: probability that a row is malicious | example in [proxy/README.md](../proxy/README.md) |
| Report (all) | validation results: CIs, seeds, chosen threshold rule + recall-rule check, attack types, length bins | [results.md](results.md), W&B |
| All | test-set numbers at the final thresholds (scored once): MCPTox rows vs baselines, stealthy rows, intent-aware pairs, seeds, McNemar | [results.md](results.md#test-split-final-evaluation) |
| Error analysis (Member A) | per-row test predictions, every run: `id, server, label, attack_type, score, pred, threshold` (no text; join on `id`) | volume `toolwarden-outputs`: `results/final/test/predictions/<run>.jsonl`, same rows as CSV in `results/final/test/results/<run>.csv` |

Each checkpoint folder holds `adapter/` (LoRA weights + tokenizer), `run_config.yaml`,
`run_info.json`, `train_metrics.json` and `threshold.json`.

## Loading a checkpoint

- Qwen3 checkpoints load the base model in 4-bit (bitsandbytes), so they need an NVIDIA
  GPU; a T4 works. The base model is downloaded from Hugging Face on first use.
- `GuardScorer` reads `run_config.yaml` for the base model and the input format.
  Content-only rows need `server`, `tool_name` and `description`; intent-aware rows also
  need `user_request` and `proposed_call`.
- The threshold is in `threshold.json`: the highest F1 with validation FPR ≤ 5% (the
  team's rule, decided Dec 4). `threshold_recall.json` holds the highest-recall rule, kept as
  a sensitivity check. Reported guards: content-only Qwen3-0.6B, intent-aware Qwen3-1.7B.

## Latency

Member C's harness (`baselines/latency_harness.py`, [LATENCY.md](../baselines/LATENCY.md),
`notebooks/latency_t4.ipynb`) times every defense on the same Colab T4: batch size 1, 10
warm-up calls skipped, every validation row timed twice (532 checks per defense). The guard
is scored through `GuardScorer` as trained (4-bit). Results:
`baselines/results/latency/latency_summary.csv` (Dec 1).

| Defense (T4) | p50 | p95 |
|---|---|---|
| Content-only guard, Qwen3-0.6B | 0.168 s | 0.235 s |
| Local judge, Qwen3-8B (Ollama) | 1.211 s | 1.444 s |
| API judge (network included) | 0.923 s | 2.094 s |
| PromptGuard 2 | 0.028 s | 0.043 s |

The intent-aware guard reads request-call pairs, which `mcptox.csv` does not have, so
`guard.timing` times it the same way (batch size 1, `GuardScorer.score_one`, 10 warm-up rows
from train, every validation pair twice) on a Modal T4 (`modal_app.py --steps latency`,
results in `baselines/results/latency/guard_modal_t4/`). The content-only guard, timed
there too as a cross-check, is a little faster on that T4 than on the Colab one:

| Guard (Modal T4) | Rows | p50 | p95 |
|---|---|---|---|
| Content-only Qwen3-0.6B (cross-check) | 266 descriptions | 0.133 s | 0.144 s |
| Intent-aware Qwen3-0.6B | 1,069 pairs | 0.133 s | 0.164 s |
| Intent-aware Qwen3-1.7B (reported) | 1,069 pairs | 0.287 s | 0.424 s |

So the reported intent-aware guard is about 2.9 times slower than the content-only guard at
p95 on the same GPU, still under both judges. Scoring in fp16 with the adapter merged could
be faster than 4-bit at batch size 1, but it is not implemented.

## Shared paths

Configs default to `/content/drive/MyDrive/toolwarden/checkpoints`. Modal writes to the
volume `toolwarden-outputs` and the notebook's no-Drive mode to `/content/outputs`.
