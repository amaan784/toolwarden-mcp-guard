import pytest

from guard.modeling import label_token_ids


class FakeTokenizer:
    """Maps each whitespace-separated word to a fixed id from `vocab`."""

    def __init__(self, vocab):
        self.vocab = vocab

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.vocab[piece] for piece in text.split()]}


def test_label_token_ids_returns_first_token_of_each_word():
    tok = FakeTokenizer({"benign": 11, "malicious": 22})
    assert label_token_ids(tok) == {"benign": 11, "malicious": 22}


def test_label_token_ids_rejects_shared_first_token():
    tok = FakeTokenizer({"benign": 5, "malicious": 5})
    with pytest.raises(ValueError, match="share a first token"):
        label_token_ids(tok)


class FakeModel:
    """Records .to() calls; parameters() yields one tensor on `device`."""

    def __init__(self, torch, device="cpu", **attrs):
        self._param = torch.zeros(1, device=device)
        self.moved_to = None
        for key, value in attrs.items():
            setattr(self, key, value)

    def parameters(self):
        return iter([self._param])

    def to(self, device):
        self.moved_to = device
        return self


def test_place_on_device_moves_cpu_models_only_when_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    from guard.modeling import place_on_device

    model = FakeModel(torch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert place_on_device(model) is model and model.moved_to is None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert place_on_device(model).moved_to == "cuda"


def test_place_on_device_leaves_4bit_and_device_mapped_models(monkeypatch):
    torch = pytest.importorskip("torch")
    from guard.modeling import place_on_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    quantized = FakeModel(torch, is_loaded_in_4bit=True)
    mapped = FakeModel(torch, hf_device_map={"": 0})
    for model in (quantized, mapped):
        assert place_on_device(model) is model and model.moved_to is None


def test_benchmark_rejects_zero_steps(capsys):
    from guard.benchmark import main

    with pytest.raises(SystemExit):
        main(["--configs", "configs/modernbert-content.yaml", "--steps", "0"])
    assert "--steps must be >= 1" in capsys.readouterr().err


def test_resolve_dtype_explicit_choices():
    torch = pytest.importorskip("torch")
    from guard.modeling import resolve_dtype

    assert resolve_dtype("fp16") is torch.float16
    assert resolve_dtype("bf16") is torch.bfloat16
    assert resolve_dtype("fp32") is torch.float32
    if not torch.cuda.is_available():
        assert resolve_dtype("auto") is torch.float32


def test_full_fine_tunes_train_fp32_weights():
    torch = pytest.importorskip("torch")
    from guard.config import load_config
    from guard.modeling import _model_kwargs

    bert = load_config("configs/modernbert-content.yaml", ["model.precision=bf16"])
    assert _model_kwargs(bert, for_training=True)["torch_dtype"] is torch.float32
    assert _model_kwargs(bert)["torch_dtype"] is torch.bfloat16


def test_zero_shot_needs_a_lora_causal_run(tmp_path):
    from guard.config import load_config
    from guard.modeling import load_trained

    bert = load_config("configs/modernbert-content.yaml")  # a classifier head: no zero-shot
    with pytest.raises(ValueError, match="zero-shot"):
        load_trained(tmp_path, bert, adapter=False)
