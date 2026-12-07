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

## Results (test split)

| Defense | F1 | FPR | p95 latency (T4) |
|---|---|---|---|
| Regex | 0.612 | 1.9% | < 0.001 s |
| PromptGuard 2 | 0.047 | 1.9% | 0.043 s |
| Local judge (Qwen3-8B) | 0.915 | 1.4% | 1.444 s |
| API judge (Claude Haiku) | 0.988 | 1.0% | 2.094 s |
| Guard: ModernBERT-base | 0.987 ± 0.006 | 0.3% | not measured |
| Guard: Qwen3-0.6B (QLoRA) | 0.996 ± 0.004 | 0.0% | 0.235 s |
| Guard: Qwen3-1.7B (QLoRA) | 0.998 ± 0.004 | 0.0% | not measured |

Content-only task on the 290 MCPTox test descriptions (80 poisoned, 210 benign), from
servers never seen in training or threshold tuning. Guards use the threshold picked on
validation and are mean ± std over 3 seeds; the test split was scored once. The Qwen3-0.6B
guard makes fewer errors than the local judge (McNemar p = 0.0005) and is level with the
API judge (p = 1.0) at about a ninth of its p95 latency, with no network call.

The 30 hand-written stealthy attacks are harder: from the description alone the
content-only guard catches 8 (regex 0, the local judge 2). The intent-aware Qwen3-1.7B guard, which also reads the
user's request and the proposed call, catches 29, but it also flags all 5 benign twins. On
all 1,091 test request–call pairs it reaches F1 0.964 ± 0.009 at 3.8% FPR. Full tables
with confidence intervals, seeds, attack types, length bins and the validation results:
[docs/results.md](docs/results.md). Checks added after the final evaluation (an intent-aware LLM judge, the
intent-aware guard's latency, zero-shot vs fine-tuned, a held-out attack template):
[docs/extra-analyses.md](docs/extra-analyses.md).

## Dataset (v1.0)

Frozen and ready to train on. Content view: 1,837 tool descriptions (516 malicious /
1,321 benign); intent view: 7,547 request→call pairs. All attack data is real (MCPTox)
or hand-authored — nothing is model-generated. The hard positive class is MCPTox's
implicit-overt attacks; a 35-row hand-authored stealthy set (30 attacks + 5 benign
twins) is held out in the test split as a generalization check. Full counts, length
spread, labeling agreement (Cohen's κ 0.65 binary), and provenance are in
[`data/final/data_card.md`](data/final/data_card.md); build instructions in
[`data/README.md`](data/README.md).

## Repository

| Path | Contents |
|---|---|
| `data/` | shared row schema, MCPTox and registry parsers, split assignment, hand-authored stealthy eval set, dataset assembly, data card, download script |
| `baselines/` | regex, PromptGuard 2, local and API judges, metrics with bootstrap CIs |
| `guard/` | input formats, training, scoring, threshold tuning, analysis |
| `configs/` | guard run configs: 3 backbones × 2 input formats |
| `scripts/`, `notebooks/` | Modal GPU runner, results page generator, Colab notebook |
| `proxy/`, `report/` | MCP proxy demo and final report (in progress) |
| `docs/` | design and how-to docs ([index](docs/README.md)) |
| `tests/` | CPU-only unit tests |

## Checkpoints and training logs

| What | Where | Access |
|---|---|---|
| Trained guard checkpoints (`qwen3-0.6b-content-v1`, `qwen3-1.7b-intent-v1`) | [Team Google Drive folder](https://drive.google.com/drive/folders/1c6yJZ9LyPyVfTsDmnEn3x9cVVstx9pZJ) | Shared with the team; ask for access |
| Training curves and metrics for every run | [W&B project `toolwarden`](https://forge.coreweave.com/wandb/amaan784-columbia-university/toolwarden) | Private; ask for access |

Checkpoints are not committed to the repo (see the data policy below). Each checkpoint
folder holds the LoRA adapter and its `threshold.json`. The Qwen guards load in 4-bit,
so they need an NVIDIA GPU.

## Quick start

```bash
pip install -e ".[dev]"          # CPU: schema, formats, config, tests
pip install -e ".[train,gpu]"    # guard training on a CUDA GPU
pytest
```

Build the dataset into `data/processed/` with the scripts in
[data/README.md](data/README.md), then train and score a guard:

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
- The test split is used **once**, for the final evaluation. The training
  config and `guard.predict` both refuse it by default.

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
