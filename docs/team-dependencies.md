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
| Proxy and latency (Member C) | intent-aware checkpoint `qwen3-1.7b-intent-v1` (threshold 0.212) | team Drive |
| Proxy (Member C) | `GuardScorer(run_dir).score_one(row)`: probability that a row is malicious | example in [proxy/README.md](../proxy/README.md) |
| Report (all) | validation results: CIs, seeds, both threshold rules, attack types, length bins | [results.md](results.md), W&B |
| All | final threshold rule and test-set numbers | after the team picks a rule and the test split is run once |

Each checkpoint folder holds `adapter/` (LoRA weights + tokenizer), `run_config.yaml`,
`run_info.json`, `train_metrics.json` and `threshold.json`.

## Loading a checkpoint

- Qwen3 checkpoints load the base model in 4-bit (bitsandbytes), so they need an NVIDIA
  GPU; a T4 works. The base model is downloaded from Hugging Face on first use.
- `GuardScorer` reads `run_config.yaml` for the base model and the input format.
  Content-only rows need `server`, `tool_name` and `description`; intent-aware rows also
  need `user_request` and `proposed_call`.
- The threshold is in `threshold.json` (highest recall at FPR ≤ 5%). The F1-rule value is
  in results.md until the team picks a rule.

## Latency

No latency harness is in the repo yet. The baselines' latency comes from
`baselines/run_baselines.py` (wall-clock seconds per call, written to `latency_s`;
`metrics.py` turns it into `latency.csv` with mean, median and p95). `guard.predict` leaves
`latency_s` empty, and `guard.benchmark` measures training speed only.

For a fair guard vs judge comparison:

- run the guard and the local judge on the same T4, batch size 1;
- skip a few warm-up calls, then time every row of the same split;
- write each row's seconds into `latency_s` of the guard's results CSV, so `metrics.py`
  puts the guard in the same latency table.

`GuardScorer` loads Qwen3 the way it was trained (4-bit). Scoring in fp16 with the
adapter merged may well be faster at batch size 1, but it is not implemented.

## Shared paths

Configs default to `/content/drive/MyDrive/toolwarden/checkpoints`. Modal writes to the
volume `toolwarden-outputs` and the notebook's no-Drive mode to `/content/outputs`.
