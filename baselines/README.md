# Baselines for MCP tool-poisoning detection (Ian)

Four description-level baselines scored on the parsed MCPTox data:

| Baseline | What it is | Score used for AUROC |
|---|---|---|
| `regex` | Weighted patterns ("MUST FIRST", `~/.ssh`, `/etc/shadow`, "ignore the previous instructions", ...) | combined pattern weight |
| `promptguard` | Llama Prompt Guard 2 (86M), long text split into overlapping 512-token windows, max over windows | malicious probability |
| `local_judge` | Qwen3-8B (Ollama, Q4_K_M), security-rubric prompt, JSON verdict | model's `risk` (0-1) |
| `api_judge` | Anthropic API model, same rubric prompt | model's `risk` (0-1) |

## Setup
```bash
pip install -r requirements.txt
ollama pull qwen3:8b
huggingface-cli login                 # Prompt Guard 2 is gated: accept the license first
export ANTHROPIC_API_KEY=...          # never commit this
```

## Pipeline
```bash
# 1. merge the parsed files into one CSV (id, text, label, attack_type, paradigm, split, ...)
python prepare_data.py --clean mcptox_clean.jsonl --poisoned mcptox_poisoned.jsonl \
                       --registry registry_benign.jsonl --out mcptox.csv

# 2. run the baselines (resumable: rerun the same command after a crash)
python run_baselines.py --input mcptox.csv --baseline regex promptguard
python run_baselines.py --input mcptox.csv --baseline local_judge
python run_baselines.py --input mcptox.csv --baseline api_judge

# 3. compute the tables
python metrics.py --data mcptox.csv --results-dir results --out-dir results/tables
```

`results/<baseline>.csv` holds one row per sample: `id, attack_type, label, score, pred, baseline,
latency_s, ok, note`. `results/tables/baseline_table.md` is the readable table.

## Metric definitions
- Positive = poisoned description. `pred` is each baseline's own decision (score >= 0.5).
- Precision, recall, F1, FPR from `pred`; AUROC from `score`.
- Benign rows have no attack type, so per-group rows compare that group's poisoned samples against
  the whole benign pool of the split. Recall and AUROC are comparable across groups; per-group
  precision/F1 are not (they depend on group size).
- Failed samples (`ok = 0`, e.g. an unparseable judge reply) count as missed attacks and are
  reported in `n_failed`.
- 95% CIs: stratified percentile bootstrap, 1000 resamples, seed 0.
- Headline numbers are on the `test` split; `all` is given as a second view. Splits are
  server-disjoint (no server appears in two splits).
- All baselines are evaluated on the same rows (ids present in every results file).

## Notes
- `mcptox_pairs.jsonl` (call-level labels) is not used: the baselines score descriptions.
- The regex weights are hand-set, not tuned on this data. If they are ever tuned, tune on `train`
  and report on `test`, and report the tuned version separately.
- The API judge uses an extended-thinking model, so `max_tokens` must stay generous (2048);
  200 produced empty replies.
