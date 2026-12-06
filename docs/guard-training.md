# Guard training (Member B)

Code: `guard/`. Configs: `configs/`. Everything runs from the repo root.

## Candidate backbones

| Config | Model | Method | Notes |
|---|---|---|---|
| `qwen3-0.6b-{content,intent}.yaml` | Qwen/Qwen3-0.6B | QLoRA: 4-bit NF4 + double quant, LoRA r=16, α=32 on q/k/v/o/gate/up/down | batch 8 × accum 2, lr 2e-4 |
| `qwen3-1.7b-{content,intent}.yaml` | Qwen/Qwen3-1.7B | same QLoRA | batch 4 × accum 4 |
| `modernbert-{content,intent}.yaml` | answerdotai/ModernBERT-base | full fine-tune, 2-way classification head | lr 3e-5, batch 16 |
| `smoke-qwen3-0.6b.yaml` | Qwen/Qwen3-0.6B | QLoRA, 30 steps on dummy data | Oct 31 smoke test |

Shared defaults live in `configs/base.yaml`. A config names its parent with
`base:` and overrides only what differs.

## Config reference

```yaml
run_name: qwen3-0.6b-content     # run directory name under output_dir
seed: 42                         # python/numpy/torch + trainer + data order
output_dir: /content/drive/MyDrive/toolwarden/checkpoints
model:  {name, kind: causal|classifier, load_in_4bit, use_unsloth, max_seq_length, precision: auto|bf16|fp16|fp32}
lora:   {enabled, r, alpha, dropout, target_modules}
train:  {epochs, max_steps, learning_rate, batch_size, eval_batch_size, grad_accum,
         warmup_ratio, weight_decay, scheduler, logging_steps, eval_steps, save_steps, save_total_limit}
data:   {path, format: content-only|intent-aware, train_split, eval_split, max_eval_rows}
```

Validation rejects unknown keys, 4-bit or Unsloth on ModernBERT, 4-bit loading with
LoRA disabled (the 4-bit base weights are frozen, so nothing would train), and any
config whose `train_split` or `eval_split` is `test`.

### Data files

Member A's scripts write `mcptox_poisoned`, `mcptox_clean`, `registry_benign` and
`mcptox_pairs` (`.jsonl`) in their own layout. Build the guard's files from them:

```bash
python -m data.build_guard_data --processed-dir data/processed
```

| File | Rows | Used by |
|---|---|---|
| `data/processed/guard_descriptions.jsonl` | poisoned, MCPTox clean and registry descriptions | content-only configs |
| `data/processed/guard_pairs.jsonl` | request-call pairs joined to their poisoned description, label = the call's label | intent-aware configs |

The pairs stay out of the content-only file: a "Failure-Ignored" pair has a poisoned
description with a benign label. Add more rows with `--extra` (descriptions) and
`--extra-pairs` (request-call rows). For the final test evaluation, add the 35
hand-authored stealthy test rows to both files:

```bash
python -m data.build_guard_data --processed-dir data/processed \
    --extra data/eval/stealthy_eval.jsonl --extra-pairs data/eval/stealthy_eval.jsonl
```

The totals then match Member A's data card (1,837 descriptions, 7,547 pairs); train and
validation rows are unchanged.

### Data checks before training

| Check | Error | Fix |
|---|---|---|
| file exists | `MissingPrerequisite` | copy Member A's files and run `data.build_guard_data`, or use the smoke config |
| every row has a `split` | `N rows have no split` | Member A's server-level split (Nov 5) |
| every server is in exactly one split | `SplitLeak: N servers appear in more than one split` | Member A regenerates the split; the guard never reassigns rows |
| rows fit `max_seq_length` after clipping | `SequenceTooLong` | raise `model.max_seq_length` |

Override anything from the command line with dotted keys:

```bash
python -m guard.train --config configs/qwen3-0.6b-content.yaml \
    --set seed=1 train.epochs=1 output_dir=outputs
```

## Train

```bash
python -m guard.train --config configs/qwen3-0.6b-content.yaml
```

1. Seeds are fixed. Rows are loaded from `data.path` and validated against the schema.
2. Rows from `train_split` and `eval_split` are selected. Rows without a split stop
   the run; intent-aware runs skip rows without a request-call pair.
3. The model is loaded (`guard/modeling.py`). Qwen3 uses TRL `SFTTrainer` with
   prompt-completion records, so the loss is on the label word only. ModernBERT uses
   the transformers `Trainer`.
4. Every row is fitted to `model.max_seq_length` **in tokens** before it reaches the
   trainer (see [input-formats.md](input-formats.md#long-rows-token-budget)). The
   tokenizer is never allowed to truncate, so the label word is always inside the
   sequence and the tail of a long description is kept. The log line
   `N/M rows clipped in tokens` tells you how many rows were shortened.
5. Train, evaluate on `eval_split`, then save.

### Choosing `max_seq_length`

| Format | Typical prompt | Suggested `max_seq_length` |
|---|---|---|
| content-only | system prompt (~90 tokens) + server, tool name, description | 1024 (default) |
| intent-aware | system prompt + request + description + call JSON | 1024; raise to 1536 or 2048 if many rows are clipped |

Raising it costs memory roughly linearly for QLoRA on Qwen3. If a row cannot fit
even after clipping (only possible with a tiny `max_seq_length`), training stops
with `SequenceTooLong` and names the row.

Add `--set model.use_unsloth=true` to load Qwen3 through Unsloth (CUDA only;
`pip install unsloth` first).

### Run directory

```
<output_dir>/<run_name>/
  run_config.yaml        resolved config (used again by guard.predict)
  run_info.json          seed, git commit, start time, rows/servers/labels per split
  train_metrics.json     final train and eval loss (+ accuracy for ModernBERT)
  adapter/               LoRA adapter + tokenizer   (model/ for full fine-tunes,
                         causal or classifier; guard.predict reloads from there)
  trainer/               intermediate checkpoints (save_total_limit kept)
  wandb_run.json         W&B run id, only with train.report_to=wandb
```

### Tracking with Weights & Biases (optional)

Off by default. With `--set train.report_to=wandb` (and `pip install -e ".[track]"`, a
`WANDB_API_KEY`), each training run becomes one W&B run (`guard/tracking.py`):

- named after `run_name`, tagged with the backbone, format and seed, with the resolved
  config;
- the Trainer's loss and eval curves;
- after `guard.predict`, that split's precision, recall, F1, FPR, AUROC and threshold in
  the run summary (`validation/f1`, ...), so the W&B runs table is the results sheet.

The team's runs are in the private project [`toolwarden`](https://forge.coreweave.com/wandb/amaan784-columbia-university/toolwarden); each run's link is
also in the last table of [results.md](results.md). Only configs and metrics are sent: no data, predictions or weights (MCPTox text must not
be redistributed), so keep the project private. `WANDB_PROJECT` sets the project
(default `toolwarden`); `WANDB_MODE=offline` logs locally without an account.

## Predict

```bash
python -m guard.predict --run-dir <output_dir>/<run_name> --split validation
```

Scoring builds its inputs with the same token-budget function as training
(`guard.data.guard_inputs`) and tokenizes without truncation, so for causal guards
the last position is always the answer slot.

Writes `predictions_validation.jsonl` with `id, server, label, attack_type, score,
pred, threshold`, and prints a quick check (accuracy, precision, recall, F1, FPR,
AUROC) at `--threshold` (default 0.5; pass the tuned value from `<run>/threshold.json`
for the final numbers). `--split test` needs `--allow-test` and is
for the single final evaluation ([below](#final-evaluation-test-split-scored-once)).

`--results-csv <path>` also writes the rows in the baselines' results layout, so Member
C's `baselines/metrics.py` puts the guard in the same table as the baselines, on the
same rows, with bootstrap CIs and per-attack-type rows:

```bash
python -m guard.predict --run-dir <output_dir>/qwen3-0.6b-content --split validation \
    --results-csv results/qwen3-0.6b-content.csv
cp baselines/results/*.csv results/
# only if baselines/mcptox.csv is missing (it rebuilds the same file):
python baselines/prepare_data.py --clean data/processed/mcptox_clean.jsonl \
    --poisoned data/processed/mcptox_poisoned.jsonl \
    --registry data/processed/registry_benign.jsonl --out baselines/mcptox.csv
python baselines/metrics.py --data baselines/mcptox.csv --results-dir results \
    --out-dir results/tables_val --splits val \
    --baselines regex promptguard local_judge api_judge qwen3-0.6b-content
```

This works for content-only guards, whose row ids are the baselines' ids. That file
names the validation split `val`.

## Benchmark (Nov 3)

```bash
python -m guard.benchmark --seq-len 512 --batch-size 4 --configs \
    configs/modernbert-content.yaml configs/qwen3-0.6b-content.yaml configs/qwen3-1.7b-content.yaml
```

Runs a few optimizer steps per backbone on a synthetic batch and reports peak GPU
memory, step time, tokens/s and trainable parameters. This measures training cost
only. Inference latency on the T4 belongs to Member C.

Every model is placed on the GPU before timing (`guard.modeling.place_on_device`).
4-bit Qwen is already there via `device_map`; ModernBERT loads on the CPU and is
moved. The benchmark refuses to time a model that is not on CUDA and records the
`device` in its output. `--steps` must be at least 1 (step 0 is an untimed warm-up).
`GuardScorer` uses the same placement, so the proxy and latency runs score every
backbone on the GPU.

## Analysis (validation; CPU only)

| Command | What it does |
|---|---|
| `python -m guard.tune --run-dir <run> [...] [--objective f1\|recall] [--results-dir <dir>]` | threshold per run at validation FPR ≤ 5% (`--max-fpr`), lower FPR on a tie, placed mid-gap between scores: highest F1 (default, the team's rule, writes `<run>/threshold.json`) or highest recall (`--objective recall`, a sensitivity check, writes `<run>/threshold_recall.json`); `--results-dir` also writes tuned results CSVs |
| `python -m guard.results_sheet --runs-dir <output_dir> --out sheet.csv` | one row per run (config, commit, time, metrics at 0.5 and tuned) + `sheet_seeds.csv` with mean/std over seeds |
| `python -m guard.length baseline --data <guard_descriptions.jsonl> --results-csv length_only.csv` | Member A's length-only baseline (logistic regression on length), in the results layout |
| `python -m guard.length bins --data <guard_descriptions.jsonl> --results <csv> [...]` | recall on malicious / FPR on benign per length bin (< 100, < 300, ≥ 300 characters) |
| `python -m guard.significance --a <guard.csv> --b <baseline.csv> [...]` | McNemar's exact test on the rows only one defense gets right |
| `--set data.length_balance=true` in `guard.train` | oversample the rarer label inside each length bin of the training rows (cap `data.length_balance_cap`, 3x) |

All of them refuse the test split unless told otherwise (`--split test --allow-test` for
`guard.length`; `guard.tune` only reads validation predictions).

## Running on Modal

`scripts/modal_app.py` runs the same commands on a Modal GPU. Use `python -m modal`:
the `modal` command is often not on PATH (e.g. on Windows).

One-time setup:

```bash
pip install modal
python -m modal setup                                    # logs in through the browser
python -m modal secret create wandb WANDB_API_KEY=<key>  # only for W&B logging; type your own key
```

The code and Member A's four processed files are uploaded from your checkout, so put
the files in `data/processed/` first (it is git-ignored). Uncommitted changes run too.

```bash
python -m modal run scripts/modal_app.py --steps qwen3-0.6b-content,tune,length,sheet,compare
python -m modal run scripts/modal_app.py --steps qwen3-0.6b-content --seeds 1,2
python -m modal run scripts/modal_app.py --steps qwen3-0.6b-content --tag lenbal \
    --overrides "data.length_balance=true"            # run named qwen3-0.6b-content-v1-lenbal
python -m modal run --detach scripts/modal_app.py --steps qwen3-1.7b-intent  # survives closing the terminal
```

GPU steps: `smoke`, `<model>-content`, `<model>-intent` (models: `qwen3-0.6b`,
`qwen3-1.7b`, `modernbert`), `final-val`, `final-test`. CPU steps (no GPU billed): `tune`,
`length`, `sheet`, `compare`, `final-tables`. Environment variables: `GUARD_GPU=L4,A10G` falls back to an A10G when no L4 is
free (default `L4`); `GUARD_WANDB=1` logs to W&B through the `wandb` secret. Set them
before the command (`GUARD_GPU=L4,A10G python -m modal run ...` in bash,
`$env:GUARD_GPU="L4,A10G"` in PowerShell).

Everything lands in the volume `toolwarden-outputs` (`runs/`, `results/`,
`results/tables_val*`, `results/sheet/`). Download the results and rebuild
[results.md](results.md):

```bash
mkdir modal-outputs      # the download needs an existing folder
python -m modal volume get toolwarden-outputs results ./modal-outputs
python -m modal volume get toolwarden-outputs runs/qwen3-0.6b-content-v1 ./modal-outputs
python scripts/results_doc.py --results modal-outputs/results --out docs/results.md
```

`python -m modal billing report --for today` shows the spend; all 19 runs plus analysis
cost about $4 on A10Gs.

## Final evaluation (test split, scored once)

Every tuned run is scored at its validation threshold (`<run>/threshold.json`, the F1
rule), on data rebuilt with Member A's 35 hand-written rows
(`data/eval/stealthy_eval.jsonl`: 30 implicit-stealthy attacks, 5 benign twins). Train and
validation rows are unchanged by the extras. Run the same pipeline on validation first: a
bug then costs nothing, and its numbers must match `results/tables_val_tuned`. (They did:
the content-only guards made identical decisions on all 266 rows. Scores move slightly on
another GPU type, up to 0.09 here, L4 against the A10G used in training, so the intent-aware
guard swapped 2 of 1,069 borderline pairs, with the same F1.)

```bash
python -m modal run scripts/modal_app.py --steps final-val,final-tables \
    --runs qwen3-0.6b-content-v1,modernbert-content-v1,qwen3-1.7b-intent-v1   # dry run
python -m modal run scripts/modal_app.py --steps final-test,final-tables     # once
```

`final-test` refuses to run when test predictions already exist; delete
`results/final/test` from the volume only to redo it on purpose. The final steps never log
to W&B, so each run's W&B summary stays as trained. Outputs, under
`results/final/<split>/` in the volume:

| Path | Contents |
|---|---|
| `predictions/<run>.jsonl` | one row per scored row: `id, server, label, attack_type, score, pred, threshold` |
| `results/<run>.csv` | the same rows in the baselines' layout (`id, attack_type, label, score, pred, baseline, ...`), plus the baselines' CSVs and `length_only.csv` |
| `tables_mcptox/` | content-only guards and the baselines on the MCPTox description rows (the baselines did not score the hand-written rows) |
| `tables_all/`, `tables_stealthy/` | content-only guards and the length-only baseline on every description row, and on the hand-written rows alone |
| `tables_intent/` | intent-aware guards on the request-call pairs |
| `mcnemar.csv`, `seeds.csv`, `length_bins.md` | McNemar tests vs each baseline, mean ± std over seeds, length bins |

`final-tables` runs `python -m guard.final` (CPU only), which can also be run locally on a
downloaded folder. Predictions hold ids and scores, no text: join them on `id` with the
data files for error analysis. `scripts/results_doc.py` puts the test tables at the top of
[results.md](results.md).

## Tests

`pytest` runs CPU-only unit tests for the schema, formats, config, data records,
scoring maths and benchmark helpers. No model is downloaded. Model loading and
training are checked by the Colab smoke test.
