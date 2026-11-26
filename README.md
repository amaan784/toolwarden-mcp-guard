# ToolWarden: An Intent-Aware Guard Against MCP Tool Poisoning

Final project for the LLM-based GenAI Systems course.
Team: Ian-Frederick Quann Abondo (iqa2000), Amaan Sheikh (aas2438), Daniyah Taimur (drt2145).

MCP agents read tool descriptions as instructions, so a poisoned description can steer
an agent into harmful actions such as leaking an SSH key. ToolWarden is a small
fine-tuned guard (≤ 1.7B parameters) that flags malicious tool descriptions and, in its
intent-aware mode, checks whether a proposed tool call fits the user's request.

**Research question.** Can a small fine-tuned guard detect malicious MCP tool
descriptions, including implicit poisoning, as accurately as an LLM-as-judge while
adding less latency per check?

**Hypothesis.** The guard reaches an F1 within 3 points of the judge, or beats it on
implicit-stealthy attacks, at a false positive rate of 5% or less and with lower p95
latency on a T4.

## Results so far (validation)

| Path | Owner | Contents | Status |
|---|---|---|---|
| `data/` | A (Daniyah); schema shared | Shared JSONL schema, MCPTox + registry parsers, split assignment, hand-authored stealthy eval, dataset assembly, data card, download script. See [data/README.md](data/README.md) | **done (v1.0)** |
| `guard/` | B (Amaan) | input formats, config, QLoRA loading, training, scoring, benchmark | Nov 8 code done, GPU runs pending |
| `configs/` | B (Amaan) | YAML run configs for 3 backbones × 2 input formats + smoke test | done |
| `notebooks/` | B (Amaan) | Colab notebook: smoke test, benchmark, first training | done |
| `eval/` | C (Ian), metrics shared with B | baselines, shared metrics module, latency harness | **placeholder (C)** |
| `proxy/` | C (Ian) | MCP proxy demo calling the guard | **placeholder (C)** |
| `report/` | All | final report and figures | **placeholder** |
| `docs/` | All | design and how-to docs, see [docs/README.md](docs/README.md) | in progress |
| `tests/` | All | pytest unit tests (CPU only, no model downloads) | |

## Dataset (v1.0)

Frozen and ready to train on. Content view: 1,837 tool descriptions (516 malicious /
1,321 benign); intent view: 7,547 request→call pairs. All attack data is real (MCPTox)
or hand-authored — nothing is model-generated. The hard positive class is MCPTox's
implicit-overt attacks; a 35-row hand-authored stealthy set (30 attacks + 5 benign
twins) is held out in the test split as a generalization check. Full counts, length
spread, labeling agreement (Cohen's κ 0.65 binary), and provenance are in
[`data/final/data_card.md`](data/final/data_card.md); build instructions in
[`data/README.md`](data/README.md).

## Quick start

```bash
pip install -e ".[dev]"          # CPU: schema, formats, config, tests
pip install -e ".[train,gpu]"    # guard training on a CUDA GPU
pytest
```

Smoke test on Colab (L4/A100). The parsed MCPTox dataset is now available (rebuild it
with the scripts in [data/README.md](data/README.md)); the smoke test still runs on
dummy data if you want a quick check without the full dataset:

```bash
python -m data.build_guard_data --processed-dir data/processed
python -m guard.train --config configs/qwen3-0.6b-content.yaml --set output_dir=outputs
python -m guard.predict --run-dir outputs/qwen3-0.6b-content --split validation
```

The same runs work on a Modal GPU
(`python -m modal run scripts/modal_app.py --steps qwen3-0.6b-content,tune,sheet,compare`)
or in Colab ([notebook](notebooks/colab_qlora_smoke.ipynb)). Details:
[docs/guard-training.md](docs/guard-training.md); baselines:
[baselines/README.md](baselines/README.md).

## Data policy

- No raw MCPTox or MCP-Flow data, derived data, or checkpoints are committed
  (`data/raw/`, `data/processed/`, `data/final/*.jsonl`, `outputs/` are git-ignored).
  The raw sources are fetched at pinned commits by `python data/download_data.py`
  (MCPTox `630121b3`, MCP-Flow `ae0446b3`).
- Committed data is only what carries no MCPTox/MCP-Flow text: the hand-authored
  stealthy eval set (`data/eval/`), the server→split map
  (`data/splits/server_splits.json`), and the data card (`data/final/data_card.md`).
- Splits are **server-level**, so no server's descriptions, requests, or calls appear
  in both training and test; the hand-authored stealthy set is held out entirely in
  test. Exact split in [`data/final/data_card.md`](data/final/data_card.md).
- The test split is used **once**, for the Dec 3 final evaluation. The training
  config and `guard.predict` both refuse it by default.

## Status and dependencies

See [docs/status.md](docs/status.md) for the milestone checklist and
[docs/team-dependencies.md](docs/team-dependencies.md) for what each part needs
from the others.

## License

MIT, see [LICENSE](LICENSE).