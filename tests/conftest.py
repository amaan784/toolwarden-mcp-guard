import pytest


class CharTokenizer:
    """One token per character: exact round trips and easy-to-check lengths.

    No chat template, so guard.data uses the plain-text prompt ending in "Answer:".
    add_special_tokens adds a CLS and a SEP token, like ModernBERT.
    """

    chat_template = None

    def __call__(self, text, add_special_tokens=False):
        ids = [ord(c) for c in text]
        if add_special_tokens:
            ids = [1, *ids, 2]
        return {"input_ids": ids}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


@pytest.fixture
def char_tokenizer():
    return CharTokenizer()
