# Team dependencies for Member B (guard training)

What the guard pipeline needs from Members A and C, and the placeholder used until
each item lands. Nothing in this branch implements A's or C's tasks.

## From Member A (Daniyah): dataset

| Needed | Due | Used by | Placeholder until then |
|---|---|---|---|
| Parsed MCPTox at `data/processed/mcptox.jsonl` in the shared schema | Nov 3 | Nov 8 first sanity training | `python -m guard.dummy_data` (proposal examples, smoke tests only). `guard.train` stops with a message naming this file if it is missing. |
| `split` filled with server-level splits (~31/7/7) | Nov 5 | every training run | none: rows without a split are rejected so test servers cannot leak. The dummy rows have server-level splits. |
| `user_request` / `proposed_call` from labeled responses | Nov 3 | intent-aware guard (Nov 29) | rows without them are skipped and counted; intent-aware runs only on dummy data until then |
| Labeling guide with final attack-type names | Nov 8 | per-attack-type results | schema uses the proposal's names (see [data-schema.md](data-schema.md)) |
| Frozen v1.0 dataset with registry benigns and stealthy attacks | Nov 15 | content-only guard (Nov 22) | none |

## From Member C (Ian): baselines, metrics, latency, proxy

| Needed | Due | Used by | Placeholder until then |
|---|---|---|---|
| Shared metrics module `eval/metrics.py` (co-owned with B) | Nov 6 | validation results, threshold tuning (Dec 3) | `guard.predict` writes predictions JSONL and prints a TEMPORARY accuracy/confusion check. Requirements are listed in [eval/README.md](../eval/README.md). |
| Proxy calling the guard | Nov 22 | demo | interface documented in [proxy/README.md](../proxy/README.md) (`GuardScorer.score_one`) |
| T4 latency harness | Nov 22 / Dec 1 | hypothesis (p95 latency) | not covered: `guard.benchmark` measures training memory/speed only |

## From all members

| Needed | Status |
|---|---|
| Shared Drive folder for checkpoints | configs default to `/content/drive/MyDrive/toolwarden/checkpoints`. **Team to confirm** the path, then update `configs/base.yaml`. |
| Repo folders `data/ guard/ eval/ proxy/ report/` | created; `eval/`, `proxy/`, `report/` are placeholders |

## What B hands off

| To | What | When |
|---|---|---|
| C | predictions JSONL (`id, server, label, attack_type, score, pred, threshold`) | each validation run |
| C | content-only guard checkpoint on Drive | Nov 22 |
| C | intent-aware guard checkpoint on Drive | Nov 29 |
| A, C | final thresholds and numbers | Dec 3 |
