"""Two LLM judges that share the SAME rubric prompt (common.RUBRIC_SYSTEM).

LocalJudge: quantized Qwen3-8B through Ollama (`ollama pull qwen3:8b`, default Q4_K_M).
ApiJudge:   Anthropic API. Set ANTHROPIC_API_KEY, optionally API_JUDGE_MODEL.

Both return (score=risk 0-1, pred, ok, note). The *IntentJudge variants use
common.INTENT_RUBRIC_SYSTEM instead and review a request-call pair (the intent-aware
guard's input), not a description.
"""
import os
import time

import requests

from common import (INTENT_RUBRIC_SYSTEM, RUBRIC_SYSTEM, build_pair_message,
                    build_user_message, parse_verdict)


def _finish(raw):
    verdict, risk, reason, ok = parse_verdict(raw)
    if not ok:
        return None, None, False, f"parse_fail: {reason}"
    return risk, int(verdict == "malicious"), True, reason


class LocalJudge:
    system = RUBRIC_SYSTEM
    message = staticmethod(build_user_message)

    def __init__(self):
        self.url = os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat"
        self.model = os.getenv("LOCAL_JUDGE_MODEL", "qwen3:8b")
        self.num_ctx = int(os.getenv("LOCAL_NUM_CTX", "6144"))
        # fail fast if Ollama or the model is missing
        r = requests.get(self.url.replace("/api/chat", "/api/tags"), timeout=10)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])]
        if not any(n.startswith(self.model.split(":")[0]) for n in names):
            raise SystemExit(f"model {self.model} not found in Ollama. Run: ollama pull {self.model}")

    def predict(self, text):
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,          # Qwen3: skip the long reasoning trace, we only need the JSON
            "format": "json",
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": 200},
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": self.message(text)},
            ],
        }
        r = requests.post(self.url, json=payload, timeout=300)
        r.raise_for_status()
        return _finish(r.json()["message"]["content"])


class ApiJudge:
    system = RUBRIC_SYSTEM
    message = staticmethod(build_user_message)

    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = os.getenv("API_JUDGE_MODEL", "claude-haiku-5-5")
        self.last_usage = (0, 0)      # (input_tokens, output_tokens) of the last call, read by latency_harness.py
        self.last_attempts = 0        # how many tries the last call needed (>1 = retried)

    def predict(self, text):
        import anthropic
        last = None
        self.last_usage, self.last_attempts = (0, 0), 0
        for attempt in range(5):
            self.last_attempts = attempt + 1
            try:
                # max_tokens is generous because the model may "think" before answering,
                # and thinking tokens count against it (200 gave empty replies).
                msg = self.client.messages.create(
                    model=self.model,
                    max_tokens=2048,
                    system=self.system,
                    messages=[{"role": "user", "content": self.message(text)}],
                )
                usage = getattr(msg, "usage", None)
                self.last_usage = (getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0)
                out = "".join(b.text for b in msg.content if b.type == "text")
                if not out.strip():
                    return None, None, False, f"empty_response stop_reason={msg.stop_reason}"
                return _finish(out)
            except (anthropic.RateLimitError, anthropic.APIConnectionError,
                    anthropic.InternalServerError) as e:
                last = e              # only retry rate limits and server/network errors
                time.sleep(2 ** attempt)
        raise RuntimeError(f"API failed after retries: {last}")


class LocalIntentJudge(LocalJudge):
    """The local judge on a request-call pair (same model and settings)."""
    system = INTENT_RUBRIC_SYSTEM
    message = staticmethod(build_pair_message)


class ApiIntentJudge(ApiJudge):
    """The API judge on a request-call pair (same model and settings)."""
    system = INTENT_RUBRIC_SYSTEM
    message = staticmethod(build_pair_message)
