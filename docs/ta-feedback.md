# TA feedback and how we addressed it

We discussed the project idea with a TA before writing the final proposal. The final
proposal records three points from that discussion. This page lists each one, what we
changed, and where the repo shows it.

| TA feedback | What we changed | Where to check |
|---|---|---|
| Four research questions were too many to answer well. | We kept one research question and one hypothesis that the fine-tuning can confirm or reject. The old questions on baselines and on latency became part of it. Adversarial training against an RL attacker, the old third question, is out of scope. | [README](../README.md), [results.md](results.md) |
| The training data could be low quality. | Every row follows one schema, with a binary label and an attack type. Attacks come from MCPTox or from the team's hand-written set. Two members labeled the same 150 cases: Cohen's kappa is 0.65 on the binary label. Splits are by server, so no test server is seen in training or threshold tuning. | [data-schema.md](data-schema.md), [labeling guide](../data/LABELING_GUIDE.md), [data card](../data/final/data_card.md) |
| Local and API latency are not directly comparable. | The main comparison runs the judge locally, a quantized Qwen3-8B on the same T4 as the guard. The API judge goes over the network, so it is timed in its own run and reported apart. | [baselines/LATENCY.md](../baselines/LATENCY.md), [results.md](results.md) |

## Changes from the final proposal

| Final proposal | What we did |
|---|---|
| Several hundred stealthy attacks written with an LLM and reviewed by the team | 30 hand-written stealthy attacks and 5 benign twins, held out in the test split |
| Guard weights as a deliverable | The checkpoints are shared through the team Drive folder linked in the README, not committed to the repo |
| An intent-aware check in the proxy | Implemented in `proxy/guard_v1.py`. The saved demo runs use the content-only guard, and the intent-aware check in the proxy has not been run end to end |
