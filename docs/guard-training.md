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

Validation rejects unknown keys, 4-bit or Unsloth on ModernBERT, and any config
whose `train_split` or `eval_split` is `test`.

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
4. Train, evaluate on `eval_split`, then save.

Add `--set model.use_unsloth=true` to load Qwen3 through Unsloth (CUDA only;
`pip install unsloth` first).

### Run directory

```
<output_dir>/<run_name>/
  run_config.yaml        resolved config (used again by guard.predict)
  run_info.json          seed, git commit, start time, rows/servers/labels per split
  train_metrics.json     final train and eval loss (+ accuracy for ModernBERT)
  adapter/               LoRA adapter + tokenizer   (model/ for full fine-tunes)
  trainer/               intermediate checkpoints (save_total_limit kept)
```

## Predict

```bash
python -m guard.predict --run-dir <output_dir>/<run_name> --split validation
```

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

## Tests

`pytest` runs CPU-only unit tests for the schema, formats, config, data records,
scoring maths and benchmark helpers. No model is downloaded. Model loading and
training are checked by the Colab smoke test.
