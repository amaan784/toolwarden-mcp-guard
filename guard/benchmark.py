"""Training memory/speed check for the candidate backbones (Nov 3 milestone).

    python -m guard.benchmark --configs configs/modernbert-content.yaml \
        configs/qwen3-0.6b-content.yaml configs/qwen3-1.7b-content.yaml --seq-len 512

For each config: load the model exactly as training does (4-bit + LoRA for Qwen3),
run a few optimizer steps on a synthetic batch and record peak GPU memory, step
time and tokens/s. This measures TRAINING cost on the Colab GPU only; per-check
inference latency on the T4 is Member C's latency harness (Nov 22 / Dec 1).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from guard.config import GuardConfig, load_config, set_seed
from guard.modeling import load_for_training, model_device, place_on_device, resolve_dtype


def parameter_counts(model: Any) -> dict[str, int]:
    total = trainable = 0
    for param in model.parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
    return {"total_params": total, "trainable_params": trainable}


def synthetic_batch(cfg: GuardConfig, tokenizer: Any, batch_size: int, seq_len: int) -> dict:
    import torch

    vocab = min(len(tokenizer), 30000)
    input_ids = torch.randint(100, vocab, (batch_size, seq_len))
    batch = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    if cfg.model.kind == "causal":
        batch["labels"] = input_ids.clone()
    else:
        batch["labels"] = torch.randint(0, 2, (batch_size,))
    return batch


def benchmark_config(cfg: GuardConfig, batch_size: int, seq_len: int, steps: int) -> dict:
    import torch

    if steps < 1:
        raise ValueError("steps must be >= 1 (step 0 is an untimed warm-up)")
    if not torch.cuda.is_available():
        raise RuntimeError("the benchmark measures GPU memory; run it on Colab (L4/A100/T4)")
    set_seed(cfg.seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    load_start = time.perf_counter()
    model, tokenizer = load_for_training(cfg)
    # ModernBERT (and any non-4-bit model) loads on the CPU; the Trainer would move
    # it, but this loop does not, so place it explicitly before timing.
    model = place_on_device(model)
    load_seconds = time.perf_counter() - load_start
    model.train()
    device = model_device(model)
    if device.type != "cuda":
        raise RuntimeError(f"{cfg.model.name} is on {device}, not the GPU; refusing to time it")
    raw_batch = synthetic_batch(cfg, tokenizer, batch_size, seq_len)
    batch = {k: v.to(device) for k, v in raw_batch.items()}
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.train.learning_rate
    )
    # Same mixed precision as the Trainer (bf16/fp16 autocast over fp32 trainable weights).
    amp_dtype = resolve_dtype(cfg.model.precision)

    times = []
    for step in range(steps + 1):  # step 0 is warm-up and not timed
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if step > 0:
            times.append(time.perf_counter() - start)

    step_seconds = sum(times) / len(times)
    result = {
        "run_name": cfg.run_name,
        "model": cfg.model.name,
        "kind": cfg.model.kind,
        "load_in_4bit": cfg.model.load_in_4bit,
        "lora": cfg.lora.enabled,
        "gpu": torch.cuda.get_device_name(0),
        "device": str(device),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "load_seconds": round(load_seconds, 2),
        "step_seconds": round(step_seconds, 4),
        "tokens_per_second": round(batch_size * seq_len / step_seconds, 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "final_loss": round(float(loss.detach()), 4),
        **parameter_counts(model),
    }
    del model, optimizer, batch
    torch.cuda.empty_cache()
    return result


def format_table(results: list[dict]) -> str:
    """Markdown table for the check-in notes and docs/status.md."""
    cols = ["model", "gpu", "seq_len", "batch_size", "peak_memory_gb",
            "step_seconds", "tokens_per_second", "trainable_params"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Training memory/speed per backbone")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--out", default="outputs/benchmark.json")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be >= 1 (step 0 is an untimed warm-up)")

    results = []
    for path in args.configs:
        cfg = load_config(path)
        print(f"benchmarking {cfg.model.name} ...", flush=True)
        results.append(benchmark_config(cfg, args.batch_size, args.seq_len, args.steps))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(format_table(results))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
