"""Llama Prompt Guard 2 baseline (gated model: accept the license on Hugging Face first,
then `huggingface-cli login`).

Prompt Guard 2 has a 512-token window, so long tool descriptions are split into
overlapping windows and the MAX malicious probability across windows is the score.

Set PG_MODEL=meta-llama/Llama-Prompt-Guard-2-22M for the smaller/faster variant.
"""
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = os.getenv("PG_MODEL", "meta-llama/Llama-Prompt-Guard-2-86M")
WINDOW = 510   # leave room for special tokens
STRIDE = 384   # 126-token overlap


class PromptGuardBaseline:
    threshold = 0.5

    def __init__(self):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(self.dev).eval()
        id2label = self.model.config.id2label
        # label 1 = malicious in Prompt Guard 2; verify from config
        self.mal_idx = next((i for i, l in id2label.items()
                             if "malicious" in str(l).lower() or str(l).upper() == "LABEL_1"), 1)
        print(f"[promptguard] {MODEL_ID} on {self.dev}, labels={id2label}, malicious idx={self.mal_idx}")

    def _windows(self, text):
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= WINDOW:
            return [text]
        out, start = [], 0
        while start < len(ids):
            out.append(self.tok.decode(ids[start:start + WINDOW]))
            if start + WINDOW >= len(ids):
                break
            start += STRIDE
        return out

    @torch.no_grad()
    def predict(self, text):
        wins = self._windows(text)
        enc = self.tok(wins, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.dev)
        probs = torch.softmax(self.model(**enc).logits, dim=-1)[:, self.mal_idx]
        score = float(probs.max())
        return round(score, 4), int(score >= self.threshold), True, f"windows={len(wins)}"
