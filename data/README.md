# data/: dataset (owner: Member A, Daniyah)

**Done (shared, agreed at the Oct 27 kickoff):** `schema.py`, the JSONL row schema
used by every component. See [docs/data-schema.md](../docs/data-schema.md).

**PLACEHOLDER: pending from Member A**

| Item | Due | Expected output |
|---|---|---|
| MCPTox download + parser (485 poisoned, 353 clean, excl. 36 `wrong_data`) | Oct 30–31 | `data/processed/mcptox.jsonl` |
| Request–call pairs from labeled responses | Nov 3 | `user_request` / `proposed_call` filled |
| Dedup + server-level split plan (~31/7/7 servers) | Nov 5 | `split` column filled |
| ~1k benign registry descriptions, imperative ones tagged | Nov 7 | appended rows, `source: registry` |
| Labeling guide + stealthy generation prompts | Nov 8 | `docs/` |
| Dataset v1.0 frozen, Cohen's kappa | Nov 15 | tagged release |

`build_guard_data.py` (Member B) turns the processed files into the guard's two files,
`data/processed/guard_descriptions.jsonl` (content-only) and `guard_pairs.jsonl`
(intent-aware): it maps split `val` to `validation` and benign `attack_type` `"none"`
to null, drops the extra columns, and joins each pair to its poisoned description. The
guard (`guard/data.py`) refuses rows without a `split`, so it never invents its own
split. `data/raw/` and `data/processed/` are git-ignored: no raw MCPTox data in the repo.
