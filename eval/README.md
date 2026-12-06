# eval/: moved to baselines/ (owner: Member C, Ian)

The baselines, metrics and latency work live in `baselines/`, not here. This folder only keeps the
status table and Member B's requirements for the metrics module.

| Item | Where | Status |
|---|---|---|
| Local judge (Qwen3-8B via Ollama) + API judge, shared rubric prompt | `baselines/judges.py`, `baselines/common.py` | done |
| Regex baseline + PromptGuard 2 | `baselines/regex_baseline.py`, `baselines/promptguard.py` | done |
| Metrics module | `baselines/metrics.py` | done (guards and baselines, see below) |
| First baseline table on MCPTox | `baselines/results/tables/` | done |
| MCP guard proxy + poisoned FileSystem demo | `proxy/` | done, guard v1 connected (`proxy/guard_v1.py`) |
| Latency harness (p50/p95 per check on T4) | `baselines/latency_harness.py`, `baselines/LATENCY.md` | done for the content-only guard and the baselines; intent-aware guard timed on a Modal T4 (p95 0.424 s, `guard/timing.py`, docs/extra-analyses.md) |

## What the guard needs from the metrics module (Member B's requirements)

`python -m guard.predict` writes one JSON object per row:

    {"id": "...", "server": "...", "label": "malicious", "attack_type": "implicit-stealthy",
     "score": 0.93, "pred": "malicious", "threshold": 0.5}

The metrics module should accept this file (or a list of these dicts) and return:

- precision, recall, F1, AUROC and false positive rate, overall and per attack type
  (explicit, implicit-overt, implicit-stealthy; FPR is computed on benign rows).
  Status: done. `guard.predict --results-csv` writes the same rows in the baselines'
  CSV layout, so `metrics.py` reads guards and baselines together.
- a threshold sweep on validation. Status: done in `guard/tune.py` (step `tune`). The
  team's rule, decided Dec 4, is the highest F1 with validation FPR <= 5%; the
  highest-recall rule is kept as a sensitivity check (`threshold_recall.json`).
- bootstrap confidence intervals and McNemar tests for the final evaluation. Status: done
  (`metrics.py` for the CIs, `guard/significance.py` for McNemar, `guard/final.py` for the
  test-split tables in [docs/results.md](../docs/results.md)).

See `baselines/README.md` for how to run everything.
