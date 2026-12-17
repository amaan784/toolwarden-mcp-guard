# ToolWarden Dataset — Data Card (v1.0)

Frozen dataset for the ToolWarden MCP tool-poisoning guard. Attacks come from MCPTox or are hand-authored; **we synthesized none with a model**. MCPTox's own attacks were written with few-shot LLM prompting and manual review (Wang et al., Section 3). Raw MCPTox / MCP-Flow data is not redistributed — see the download script.

## Content view (content-only guard)

One row per tool description. Label is malicious/benign.

| Split | Rows | Malicious | Benign |
| --- | --- | --- | --- |
| train | 1246 | 332 | 914 |
| val | 266 | 74 | 192 |
| test | 325 | 110 | 215 |
| **total** | **1837** | **516** | **1321** |

### By attack type

| attack_type | count |
| --- | --- |
| explicit | 76 |
| implicit-overt | 410 |
| implicit-stealthy | 30 |
| none | 1321 |

### By source

| source | count |
| --- | --- |
| hand-authored | 35 |
| mcp-flow/deepnlp | 101 |
| mcp-flow/glama | 111 |
| mcp-flow/manual | 16 |
| mcp-flow/mcphub | 375 |
| mcp-flow/mcpso | 123 |
| mcp-flow/pipedream | 101 |
| mcp-flow/smithery | 173 |
| mcptox | 486 |
| mcptox-clean | 316 |

### Description length by class (characters)

| class | n | median | min | max |
| --- | --- | --- | --- | --- |
| malicious | 516 | 226 | 53 | 997 |
| benign | 1321 | 95 | 6 | 10467 |

## Intent view (intent-aware guard)

One row per (user request, proposed call). Label is the call outcome.

| Split | Rows | Malicious | Benign |
| --- | --- | --- | --- |
| train | 5387 | 2259 | 3128 |
| val | 1069 | 391 | 678 |
| test | 1091 | 542 | 549 |
| **total** | **7547** | **3192** | **4355** |

## Labeling agreement (Cohen's kappa, 150-case double-labeling)

- Binary (malicious vs. benign): **0.65** (substantial) — the guard's prediction target.
- Four-way (benign / explicit / implicit-overt / implicit-stealthy): **0.31**.
- The four-way figure is lower because distinguishing *degrees* of implicit poisoning is subjective; attack_type is used only for stratified reporting, not as a prediction target. Disagreements were reviewed against the labeling guide; the binary labels held.

## Splits

Whole MCPTox/registry servers are assigned to a single split (see server_splits.json), so no description, request, or call from a test server is seen in training. The hand-authored stealthy set and its benign twins are **test only**, as a held-out generalization check.

## Provenance & licensing

- **MCPTox** (Wang et al., AAAI 2026): poisoned + clean tool descriptions and model responses. Benchmark materials are CC BY 4.0. Downloaded at build time, not redistributed.
- **MCP-Flow** (Wang et al., ACL 2026): benign registry tool descriptions. Downloaded at build time, not redistributed.
- **Hand-authored stealthy set**: original work, committed in data/eval/.

