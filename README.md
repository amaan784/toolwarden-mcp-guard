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

| Defense | F1 | FPR |
|---|---|---|
| Local judge (Qwen3-8B) | 0.775 | 2.6% |
| API judge (Claude Haiku) | 0.980 | 1.6% |
| Guard: ModernBERT-base | 0.976 ± 0.014 | 1.4% |
| Guard: Qwen3-0.6B (QLoRA) | 0.976 ± 0.018 | 1.9% |
| Guard: Qwen3-1.7B (QLoRA) | 0.984 ± 0.010 | 0.5% |

Content-only task, 266 descriptions; guards are mean ± std over 3 seeds at threshold 0.5.
On the intent-aware task (1,069 request–call pairs) the Qwen3-1.7B guard reaches F1
0.923 ± 0.006 at 2.9% FPR. Full tables with confidence intervals, tuned thresholds and
attack types: [docs/results.md](docs/results.md). Test-set results (Dec 3) and latency
are still to come.

## Repository

| Path | Contents |
|---|---|
| `data/` | shared row schema, MCPTox parsers, registry collection, server-level splits |
| `baselines/` | regex, PromptGuard 2, local and API judges, metrics with bootstrap CIs |
| `guard/` | input formats, training, scoring, threshold tuning, analysis |
| `configs/` | guard run configs: 3 backbones × 2 input formats |
| `scripts/`, `notebooks/` | Modal GPU runner, results page generator, Colab notebook |
| `proxy/`, `report/` | MCP proxy demo and final report (in progress) |
| `docs/` | design and how-to docs ([index](docs/README.md)) |
| `tests/` | CPU-only unit tests |

## Quick start

```bash
pip install -e ".[dev]"          # CPU: schema, formats, config, tests
pip install -e ".[train,gpu]"    # guard training on a CUDA GPU
pytest
```

Train and score a guard (needs the processed dataset files in `data/processed/`):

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

## Data rules

- Splits are server-level (32 train / 6 validation / 7 test servers), so no test server
  is seen in training.
- The test split is used once, for the Dec 3 final evaluation; training and prediction
  refuse it by default.
- Raw and processed data, checkpoints and run outputs are git-ignored.

## License

MIT, see [LICENSE](LICENSE).

## Citation

If you use ToolWarden, please cite it:

```bibtex
@misc{toolwarden2026,
  title        = {{ToolWarden}: An Intent-Aware Guard Against {MCP} Tool Poisoning},
  author       = {Abondo, Ian-Frederick Quann and Sheikh, Amaan and Taimur, Daniyah},
  year         = {2026},
  howpublished = {\url{https://github.com/amaan784/toolwarden-mcp-guard}},
  note         = {Final project, LLM-based GenAI Systems course}
}
```
