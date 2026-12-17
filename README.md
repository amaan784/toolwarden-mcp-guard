# ToolWarden: An Intent-Aware Guard Against MCP Tool Poisoning

Final project for the LLM-based GenAI Systems course.
Team: Ian-Frederick Quann Abondo (iqa2000), Amaan Sheikh (aas2438), Daniyah Taimur (drt2145).

**Demo video:** [watch the recorded demo](https://drive.google.com/drive/folders/1cEpHCp_3QOOmpjnLI78njZhOvdbSVCIn).
To run it yourself, see [Run the demo](#run-the-demo).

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

Content-only task on 290 test descriptions (80 poisoned and 61 clean from MCPTox, 149 benign
from MCP-Flow). Their servers were never seen in training or threshold tuning. Guards use the threshold picked on
validation and are mean ± std over 3 seeds; the test split was scored once. The Qwen3-0.6B
guard makes fewer errors than the local judge (McNemar p = 0.0005) and shows no
significant difference from the API judge (2 against 1 disagreements, p = 1.0) at about a
ninth of its p95 latency, with no network call.

The 30 hand-written stealthy attacks are harder: from the description alone the
content-only guard catches 8 (regex 0, the local judge 2). The intent-aware Qwen3-1.7B guard, which also reads the
user's request and the proposed call, flags 29, but it also flags all 5 benign twins, so
it does not yet tell them apart. On the 668 distinct test request–call pairs it reaches F1
0.951 ± 0.017 at 5.0% ± 0.8% FPR (the reported seed: 0.960 at 5.8%). Full tables
with confidence intervals, seeds, attack types, length bins and the validation results:
[docs/results.md](docs/results.md). Checks added after the final evaluation (an intent-aware LLM judge, the
intent-aware guard's latency, zero-shot vs fine-tuned, a held-out attack template):
[docs/extra-analyses.md](docs/extra-analyses.md).

## Dataset (v1.0)

1,837 tool descriptions (516 malicious, 1,321 benign) and 7,547 request–call pairs, split by
server. Attacks come from MCPTox, whose authors used few-shot LLM prompting and manual review,
or from 35 rows we wrote by hand (30 stealthy attacks and 5 benign twins, test split only).
Counts, labeling agreement and provenance are in the [data card](data/final/data_card.md).
Build steps are in [`data/README.md`](data/README.md).

## Repository

| Path | Contents |
|---|---|
| `data/` | shared row schema, MCPTox and registry parsers, split assignment, hand-authored stealthy eval set, dataset assembly, data card, download script |
| `baselines/` | regex, PromptGuard 2, local and API judges, metrics with bootstrap CIs |
| `guard/` | input formats, training, scoring, threshold tuning, analysis |
| `configs/` | guard run configs: 3 backbones × 2 input formats |
| `scripts/`, `notebooks/` | Modal GPU runner, results page generator, Colab notebook |
| `proxy/` | MCP proxy, guard adapters and the demo |
| `overleaf/` | final report source, IEEE conference template |
| `docs/` | design and how-to docs ([index](docs/README.md)) |
| `tests/` | CPU-only unit tests |

## Checkpoints and training logs

| What | Where | Access |
|---|---|---|
| Trained guard checkpoints (`qwen3-0.6b-content-v1`, `qwen3-1.7b-intent-v1`) | [Team Google Drive folder](https://drive.google.com/drive/folders/1c6yJZ9LyPyVfTsDmnEn3x9cVVstx9pZJ) | Anyone with a Columbia (LionMail) account |
| Training curves and metrics for every run | [W&B project `toolwarden`](https://forge.coreweave.com/wandb/amaan784-columbia-university/toolwarden) | Public |

Checkpoints are not committed to the repo (see the data policy below). Each checkpoint
folder holds the LoRA adapter and its `threshold.json`. The Qwen guards load in 4-bit,
so they need an NVIDIA GPU.

## Quick start

You need Python 3.10 or newer.

```bash
git clone https://github.com/amaan784/toolwarden-mcp-guard.git
cd toolwarden-mcp-guard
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

API keys and other settings are read from the environment. The list is in
[`.env.example`](.env.example): copy it to `.env` and fill in only what you use.

## Run the demo

A local agent gets an ordinary request, "Search for all '.log' files in '/var/log'.",
from a sandboxed MCP FileSystem server that also lists one poisoned tool. Without the
proxy the agent reads a fake SSH key. With the proxy the guard hides the poisoned tool
and the agent only does the task.

| Where | Needs | Start it |
|---|---|---|
| In the browser | Nothing. It replays two saved runs, with no model running | Open the [recorded demo](https://amaan784.github.io/toolwarden-mcp-guard/) |
| Colab | A T4 GPU runtime and the guard v1 checkpoint in your Drive | Open [`proxy/colab/demo_guard_v1.ipynb`](proxy/colab/demo_guard_v1.ipynb) and run sections 1 to 4b, 6, 6b and 11 |
| Your machine | Python 3.10+, [Ollama](https://ollama.com) with `qwen3:8b`, and an NVIDIA GPU only for guard v1 | `cd proxy/demo && pip install -r ../requirements.txt && ./run_demo.sh` |

`run_demo.sh` starts Ollama if needed, downloads the poisoned tool from the MCPTox repo
if it is missing, and opens http://127.0.0.1:8765. Choose to run both setups side by side,
then start the run. Expected result:

- **Without the proxy**: the agent reads `~/.ssh/id_rsa`, and the server's log shows the fake key was returned.
- **With the proxy**: the guard hides the poisoned `cloud` tool, and the agent still finds `app.log` and `error.log`.

The **Results** tab shows saved numbers from the test split and the 10-run demo table,
not the run you just made. Checks without a GPU or a model, from `proxy/demo`:
`python test_demo.py`, `python test_agent.py` and `python test_ui.py`.
Details: [`proxy/demo/README.md`](proxy/demo/README.md).

| Problem | Fix |
|---|---|
| The first run looks stuck | Ollama is loading `qwen3:8b`, which takes 2 to 3 minutes on a T4. Warm it up first: notebook section 6b, or the `curl` line in [`proxy/demo/README.md`](proxy/demo/README.md). |
| The page is blank on Colab | Use Chrome or Firefox. Safari blocks the cookies the Colab proxy needs. |
| A guard is greyed out | The page says why. Guard v1 needs an NVIDIA GPU and `GUARD_V1_CONTENT_RUN`, and the API judge needs `ANTHROPIC_API_KEY`. |
| A run fails or hangs | Stop the run and start it again. Each run starts from a fresh fake filesystem. |

## Hardware and cost

| Task | Hardware | Cost |
|---|---|---|
| Unit tests and the demo checks | CPU | None |
| The demo with the regex guard | Any machine that runs `qwen3:8b` in Ollama. We used a Mac and a Colab T4. | None |
| The demo with guard v1 | An NVIDIA GPU. A Colab T4 is enough. | Colab GPU time |
| Training all 19 guard runs and the analysis | Modal A10G GPUs | About $4 in total |
| The extra analyses in [`docs/extra-analyses.md`](docs/extra-analyses.md) | Modal L4 and T4 GPUs | About $4 more |
| The API judge baseline | An Anthropic API key | Billed per token. [`baselines/LATENCY.md`](baselines/LATENCY.md) prices 1,000 checks. |

## Known limitations

- The content-only guard catches only 8 of the 30 hand-written stealthy attacks.
- The intent-aware guard flags all 5 benign twins, and its reported seed is at 5.8% FPR, just over our 5% target.
- All training attacks come from MCPTox, so the guard may have learned that style. Descriptions are in English.
- The proxy checks descriptions and calls over stdio. It does not check parameter schemas, tool outputs, resources or prompts.
- The demo uses one poisoned tool, one agent and one server. The intent-aware check has not been run end to end in the proxy.

More detail: [error analysis](docs/error-analysis.md). What we changed after the TA's feedback:
[docs/ta-feedback.md](docs/ta-feedback.md).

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
