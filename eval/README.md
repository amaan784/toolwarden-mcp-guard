# eval/: moved to baselines/ (owner: Member C, Ian)

The baselines, metrics and latency work live in `baselines/`, not here. This folder only keeps the
status table and Member B's requirements for the metrics module.

| Item | Where | Status |
|---|---|---|
| Local judge (Qwen3-8B via Ollama) + API judge, shared rubric prompt | `baselines/judges.py`, `baselines/common.py` | done |
| Regex baseline + PromptGuard 2 | `baselines/regex_baseline.py`, `baselines/promptguard.py` | done |
| Metrics module | `baselines/metrics.py` | done for baseline CSVs (see below) |
| First baseline table on MCPTox | `baselines/results/tables/` | done |
| MCP guard proxy + poisoned FileSystem demo | `proxy/` | done, guard v1 connection in progress |
| Latency harness (p50/p95 per check on T4) | `baselines/` | planned, not done yet |

## What the guard needs from the metrics module (Member B's requirements)

`python -m guard.predict` writes one JSON object per row:

    {"id": "...", "server": "...", "label": "malicious", "attack_type": "implicit-stealthy",
     "score": 0.93, "pred": "malicious", "threshold": 0.5}

The metrics module should accept this file (or a list of these dicts) and return:

- precision, recall, F1, AUROC and false positive rate, overall and per attack type
  (explicit, implicit-overt, implicit-stealthy; FPR is computed on benign rows).
  Status: done for the baseline CSVs, input from `guard.predict` still to add.
- a threshold sweep picking the highest-recall threshold with FPR <= 5% on validation
  (needed by Member B on Dec 3). Status: to do.
- bootstrap confidence intervals (done) and McNemar tests (to do) for the Dec 3 final evaluation.

See `baselines/README.md` for how to run everything.
