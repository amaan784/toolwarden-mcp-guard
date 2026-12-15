# data/: dataset (owner: Member A, Daniyah)

Shared (agreed at the Oct 27 kickoff): `schema.py`, the JSONL row schema used by every
component. See [docs/data-schema.md](https://github.com/amaan784/toolwarden-mcp-guard/blob/main/docs/data-schema.md).

## Status: v1.0, frozen (Nov 15)

Attacks come from MCPTox or are hand-authored, and **we generated none with a model**.
MCPTox's own attacks were written with few-shot LLM prompting and manual review. The
hard positive class is MCPTox's implicit-overt attacks; a small hand-authored stealthy set is
held out in the test split as a generalization check. Full counts, length spread, labeling
agreement, and provenance are in [`data/final/data_card.md`](final/data_card.md).

| Component | Count | Source |
|---|---|---|
| Poisoned descriptions | 486 (76 explicit, 410 implicit-overt) | MCPTox |
| Clean benign descriptions | 316 | MCPTox |
| Registry benign descriptions | 1,000 (250 imperative) | MCP-Flow |
| Hand-authored stealthy (test only) | 35 (30 attacks + 5 benign twins) | written by the team |
| Request→call pairs | 7,512 | MCPTox labeled responses |

Final assembled dataset: **content view** 1,837 descriptions (for the content-only guard) and
**intent view** 7,547 pairs (for the intent-aware guard). Labeling QC: Cohen's κ 0.65 binary
(malicious/benign, the prediction target) and 0.31 four-way.

## Reproducing the dataset

### 1. Fetch the raw sources (pinned commits, cloned alongside the repo)

```bash
python data/download_data.py       # MCPTox 630121b3, MCP-Flow ae0446b3
```

### 2. Run the pipeline in order (writes to data/processed/)

```bash
python data/parse_mcptox_poisoned.py   --mcptox-dir ../MCPTox-Benchmark --out data/processed/mcptox_poisoned.jsonl
python data/parse_mcptox_clean.py      --mcptox-dir ../MCPTox-Benchmark --out data/processed/mcptox_clean.jsonl
python data/extract_mcptox_pairs.py    --mcptox-dir ../MCPTox-Benchmark \
       --poisoned data/processed/mcptox_poisoned.jsonl --clean data/processed/mcptox_clean.jsonl \
       --out data/processed/mcptox_pairs.jsonl
python data/assign_splits.py           --processed-dir data/processed --out data/splits/server_splits.json
python data/collect_registry_benign.py --mcpflow-dir ../MCP-Flow --processed-dir data/processed \
       --out data/processed/registry_benign.jsonl
```

Order matters: 1→2→3→4 are sequential (3 needs 1+2; 4 fills the `split` field in 1–3); 5 needs 1+2.

### 3. Assemble the final dataset + data card (writes to data/final/)

```bash
python data/build_dataset.py \
       --poisoned data/processed/mcptox_poisoned.jsonl --clean data/processed/mcptox_clean.jsonl \
       --registry data/processed/registry_benign.jsonl --pairs data/processed/mcptox_pairs.jsonl \
       --stealthy data/eval/stealthy_eval.jsonl \
       --out-dir data/final --data-card data/final/data_card.md \
       --kappa-binary 0.65 --kappa-4way 0.31
```

Produces `data/final/{content,intent}_{train,val,test}.jsonl`.

## Guard format (Member B)

`build_guard_data.py` (Member B) turns the dataset into the guard's two files,
`data/processed/guard_descriptions.jsonl` (content-only) and `guard_pairs.jsonl` (intent-aware):
it maps split `val` to `validation` and benign `attack_type` `"none"` to `null`, drops the extra
columns, and joins each pair to its poisoned description. The guard (`guard/data.py`) refuses rows
without a `split`, so it never invents its own split.

## Splits & labeling

- **Server-level splits** (`data/splits/server_splits.json`): no server's descriptions, requests, or calls appear in more than one split, so test servers are unseen in training and threshold tuning. Assigned with a fixed seed (`assign_splits.py`, SEED 13) at roughly 70/15/15.
- **Hand-authored stealthy set is test-only**: the 30 attacks and 5 benign twins (`data/eval/stealthy_eval.jsonl`) are held out entirely in the test split as a generalization check.
- **Labeling agreement**: two annotators double-labeled 150 cases — Cohen's κ 0.65 binary (malicious/benign, the prediction target) and 0.31 four-way. Attack type is used only for stratified reporting, not as a prediction target; disagreements were reconciled against `data/LABELING_GUIDE.md`.
- **The test split is scored once**, for the final evaluation; `guard.train` and `guard.predict` refuse it by default.
