"""Model loading for the guard (Oct 31 / Nov 3 milestones).

causal     : Qwen3-0.6B / Qwen3-1.7B, loaded in 4-bit NF4 (bitsandbytes) with LoRA
             adapters on every attention and MLP projection (QLoRA). Optionally
             through Unsloth, which is faster but needs a CUDA GPU.
classifier : ModernBERT-base with a 2-way sequence classification head
             (0 = benign, 1 = malicious), full fine-tune or LoRA.

Heavy imports (torch, transformers, peft, unsloth) happen inside functions so
the rest of the package works without the `train` extra installed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from guard.config import GuardConfig
from guard.formats import LABEL_WORDS

log = logging.getLogger(__name__)

ADAPTER_DIR = "adapter"  # LoRA weights inside a run directory
MODEL_DIR = "model"  # full weights (any run with LoRA disabled)


def resolve_dtype(precision: str) -> Any:
    """'auto' -> bf16 on Ampere+ (L4/A100), fp16 on a T4, fp32 on CPU."""
    import torch

    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision == "fp32" or not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_tokenizer(cfg: GuardConfig) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if cfg.model.kind == "causal":
        # Scoring reads the logits of the last prompt token, so pad on the left.
        tokenizer.padding_side = "left"
    return tokenizer


def _quantization_config(dtype: Any) -> Any:
    import torch
    from transformers import BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "load_in_4bit needs a CUDA GPU (bitsandbytes); use Colab or set "
            "model.load_in_4bit=false for CPU debugging"
        )
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )


def _model_kwargs(cfg: GuardConfig, for_training: bool = False) -> dict[str, Any]:
    import torch

    dtype = resolve_dtype(cfg.model.precision)
    # Weights trained in full (ModernBERT) are kept in fp32 and the Trainer's bf16/fp16
    # autocast does the fast maths: bf16 weights round small updates away, and fp16
    # weights make the fp16 grad scaler fail on a T4. LoRA trains its own fp32 adapters.
    weights = torch.float32 if for_training and not cfg.lora.enabled else dtype
    kwargs: dict[str, Any] = {"torch_dtype": weights}
    if cfg.model.kind == "causal" and cfg.model.load_in_4bit:
        kwargs["quantization_config"] = _quantization_config(dtype)
        kwargs["device_map"] = {"": 0}
    return kwargs


def _classifier_kwargs() -> dict[str, Any]:
    return {
        "num_labels": len(LABEL_WORDS),
        "id2label": dict(enumerate(LABEL_WORDS)),
        "label2id": {w: i for i, w in enumerate(LABEL_WORDS)},
    }


def _lora_config(cfg: GuardConfig, task_type: str) -> Any:
    from peft import LoraConfig

    target_modules: Any = cfg.lora.target_modules
    if cfg.model.kind == "classifier":
        # ModernBERT names its projections Wqkv/Wo/Wi; let PEFT find all linear layers.
        target_modules = "all-linear"
    return LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=target_modules,
        bias="none",
        task_type=task_type,
    )


def _load_causal_unsloth(cfg: GuardConfig) -> tuple[Any, Any]:
    from unsloth import FastLanguageModel  # optional; pip install unsloth on Colab

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model.name,
        max_seq_length=cfg.model.max_seq_length,
        load_in_4bit=cfg.model.load_in_4bit,
        dtype=None,  # Unsloth picks bf16/fp16 for the GPU
    )
    if cfg.lora.enabled:
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=cfg.lora.target_modules,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=cfg.seed,
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer


def load_for_training(cfg: GuardConfig) -> tuple[Any, Any]:
    """Return (model, tokenizer) ready for the trainer, with LoRA attached if enabled."""
    if cfg.model.use_unsloth:
        return _load_causal_unsloth(cfg)

    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

    tokenizer = load_tokenizer(cfg)
    kwargs = _model_kwargs(cfg, for_training=True)
    if cfg.model.kind == "causal":
        model = AutoModelForCausalLM.from_pretrained(cfg.model.name, **kwargs)
        if cfg.model.load_in_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        task_type = "CAUSAL_LM"
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model.name, **kwargs, **_classifier_kwargs()
        )
        task_type = "SEQ_CLS"
    model.config.pad_token_id = tokenizer.pad_token_id

    if cfg.lora.enabled:
        model = get_peft_model(model, _lora_config(cfg, task_type))
        model.print_trainable_parameters()
    return model, tokenizer


def label_token_ids(tokenizer: Any, prefix: str = "") -> dict[str, int]:
    """First token id of each label word as it appears in the completion.

    The causal guard's score is the softmax over just these two logits at the
    position after the prompt, so their first tokens must differ.
    """
    ids = {}
    for word in LABEL_WORDS:
        tokens = tokenizer(prefix + word, add_special_tokens=False)["input_ids"]
        if not tokens:
            raise ValueError(f"tokenizer produced no tokens for {word!r}")
        ids[word] = tokens[0]
    if len(set(ids.values())) != len(ids):
        raise ValueError(f"label words share a first token: {ids}")
    return ids


def load_trained(
    run_dir: str | Path, cfg: GuardConfig, adapter: bool = True
) -> tuple[Any, Any]:
    """Load a finished run (base model + adapter, or full classifier) for scoring.

    adapter=False loads the run's base model alone, quantized the same way: the zero-shot
    guard (same prompt, same label words, no LoRA). Only LoRA causal runs have one.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

    run_dir = Path(run_dir)
    if not adapter and (cfg.model.kind != "causal" or not cfg.lora.enabled):
        raise ValueError("zero-shot scoring needs a LoRA causal run: a classifier head or a "
                         "full fine-tune has no untrained model that can answer")
    tokenizer = load_tokenizer(cfg)
    kwargs = _model_kwargs(cfg)
    if cfg.model.kind == "classifier":
        if cfg.lora.enabled:
            base = AutoModelForSequenceClassification.from_pretrained(
                cfg.model.name, **kwargs, **_classifier_kwargs()
            )
            model = PeftModel.from_pretrained(base, run_dir / ADAPTER_DIR)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                run_dir / MODEL_DIR, **kwargs
            )
    elif cfg.lora.enabled:
        base = AutoModelForCausalLM.from_pretrained(cfg.model.name, **kwargs)
        model = PeftModel.from_pretrained(base, run_dir / ADAPTER_DIR) if adapter else base
    else:
        # Full causal fine-tune: the trained weights are in model/, not on the Hub.
        model = AutoModelForCausalLM.from_pretrained(run_dir / MODEL_DIR, **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    model = place_on_device(model)
    model.eval()
    log.info("loaded %s from %s on %s%s", cfg.model.name, run_dir, model_device(model),
             "" if adapter else " (no adapter: zero-shot)")
    return model, tokenizer


def model_device(model: Any) -> Any:
    return next(model.parameters()).device


def place_on_device(model: Any) -> Any:
    """Move a model to the GPU unless loading already placed it there.

    4-bit models are put on GPU 0 by device_map at load time and must not be moved
    with .to(). Everything else (ModernBERT, fp16/bf16 Qwen) loads on the CPU, so
    benchmarking and scoring would otherwise time CPU work against a GPU baseline.
    """
    import torch

    if not torch.cuda.is_available():
        return model
    if getattr(model, "hf_device_map", None) or getattr(model, "is_loaded_in_4bit", False):
        return model
    if model_device(model).type == "cuda":
        return model
    return model.to("cuda")
