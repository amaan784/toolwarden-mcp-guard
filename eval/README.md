# eval/: baselines, metrics, latency (owner: Member C, Ian)

**PLACEHOLDER: no code here yet.** Nothing in this folder was written by Member B.

| Item | Owner | Due |
|---|---|---|
| Local judge (quantized Qwen3-8B on T4) + API judge, shared rubric prompt | C | Nov 3 |
| Regex baseline + PromptGuard 2 | C | Nov 5 |
| Shared metrics module `eval/metrics.py` | C with B | Nov 6 |
| First baseline table on MCPTox | C | Nov 8 |
| Latency harness (p50/p95 per check on T4) | C | Nov 22 |

## What the guard needs from `eval/metrics.py` (Member B's requirements)

The guard's `python -m guard.predict` writes one JSON object per row:

```json
{"id": "...", "server": "...", "label": "malicious", "attack_type": "implicit-stealthy",
 "score": 0.93, "pred": "malicious", "threshold": 0.5}
```

The metrics module should accept this file (or a list of these dicts) and return:

- precision, recall, F1, AUROC and false positive rate, overall and **per attack
  type** (explicit, implicit-overt, implicit-stealthy; FPR is computed on benign rows);
- a threshold sweep picking the highest-recall threshold with FPR ≤ 5% on validation
  (needed by Member B on Dec 3);
- bootstrap confidence intervals and McNemar tests for the Dec 3 final evaluation.

Until it lands, `guard.predict` prints a clearly marked TEMPORARY accuracy and
confusion-count check only.
