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

### Data checks before training

| Check | Error | Fix |
|---|---|---|
| file exists | `MissingPrerequisite` naming Member A's file | wait for the parser or use the smoke config |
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
```

## Predict

```bash
python -m guard.predict --run-dir <output_dir>/<run_name> --split validation
```

Scoring builds its inputs with the same token-budget function as training
(`guard.data.guard_inputs`) and tokenizes without truncation, so for causal guards
the last position is always the answer slot.

Writes `predictions_validation.jsonl` with `id, server, label, attack_type, score,
pred, threshold`. The default threshold is 0.5 until Dec 3 tuning. Real metrics come
from Member C's `eval/metrics.py` (see [team-dependencies.md](team-dependencies.md));
until then the script prints a **TEMPORARY** accuracy and confusion count.
`--split test` needs `--allow-test` and is for the single Dec 3 evaluation.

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

## Tests

`pytest` runs CPU-only unit tests for the schema, formats, config, data records,
scoring maths and benchmark helpers. No model is downloaded. Model loading and
training are checked by the Colab smoke test.
