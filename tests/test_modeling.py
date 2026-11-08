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


def test_resolve_dtype_explicit_choices():
    torch = pytest.importorskip("torch")
    from guard.modeling import resolve_dtype

    assert resolve_dtype("fp16") is torch.float16
    assert resolve_dtype("bf16") is torch.bfloat16
    assert resolve_dtype("fp32") is torch.float32
    if not torch.cuda.is_available():
        assert resolve_dtype("auto") is torch.float32
