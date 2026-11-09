# ToolWarden: An Intent-Aware Guard Against MCP Tool Poisoning

Final project for the LLM-based GenAI Systems course.
Team: Ian-Frederick Quann Abondo (iqa2000), Amaan Sheikh (aas2438), Daniyah Taimur (drt2145).

MCP agents treat tool descriptions as instructions, so a poisoned description can
steer an agent into harmful actions such as leaking an SSH key. ToolWarden is a
small fine-tuned guard (≤1.7B parameters, QLoRA) that flags malicious tool
descriptions, and, in its intent-aware mode, checks whether a proposed tool call
actually fits the user's request.

**Research question.** Can a small fine-tuned guard detect malicious MCP tool
descriptions, including implicit poisoning, as accurately as an LLM-as-judge while
adding less latency per check?

**Hypothesis.** The guard reaches an F1 within 3 points of the judge, or beats it on
implicit-stealthy attacks, at a false positive rate of 5% or less and with lower p95
latency on a T4.

## Repository layout

| Path | Owner | Contents | Status |
|---|---|---|---|
| `data/` | A (Daniyah); schema shared | `schema.py`: shared JSONL row schema. MCPTox parser, registry data, splits | schema done, rest **pending (A)** |
| `guard/` | B (Amaan) | input formats, config, QLoRA loading, training, scoring, benchmark | Nov 8 code done, GPU runs pending |
| `configs/` | B (Amaan) | YAML run configs for 3 backbones × 2 input formats + smoke test | done |
| `notebooks/` | B (Amaan) | Colab notebook: smoke test, benchmark, first training | done |
| `eval/` | C (Ian), metrics shared with B | baselines, shared metrics module, latency harness | **placeholder (C)** |
| `proxy/` | C (Ian) | MCP proxy demo calling the guard | **placeholder (C)** |
| `report/` | All | final report and figures | **placeholder** |
| `docs/` | All | design and how-to docs, see [docs/README.md](docs/README.md) | in progress |
| `tests/` | All | pytest unit tests (CPU only, no model downloads) | |

## Quick start

```bash
pip install -e ".[dev]"            # schema, formats, config + tests (CPU)
pip install -e ".[train,gpu]"      # training on a CUDA GPU (Colab)
pytest
```

Smoke test on Colab (L4/A100), with dummy data until Member A's parsed MCPTox lands:

```bash
python -m guard.dummy_data --out data/dummy/dummy.jsonl
python -m guard.train --config configs/smoke-qwen3-0.6b.yaml
python -m guard.predict --run-dir /content/drive/MyDrive/toolwarden/checkpoints/smoke-qwen3-0.6b
```

Or open [`notebooks/colab_qlora_smoke.ipynb`](notebooks/colab_qlora_smoke.ipynb).
Full details: [docs/guard-training.md](docs/guard-training.md) and
[docs/colab-setup.md](docs/colab-setup.md).

## Data policy

- No raw MCPTox data, generated data or checkpoints are committed (`data/raw/`,
  `data/processed/`, `outputs/` are git-ignored). MCPTox is fetched by a download
  script (Member A).
- Splits are **server-level** (~31 train / 7 validation / 7 test servers), so test
  servers are never seen in training.
- The test split is used **once**, for the Dec 3 final evaluation. The training
  config and `guard.predict` both refuse it by default.

## Status and dependencies

See [docs/status.md](docs/status.md) for the milestone checklist and
[docs/team-dependencies.md](docs/team-dependencies.md) for what each part needs
from the others.

## License

MIT, see [LICENSE](LICENSE).
