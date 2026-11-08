"""Turn schema rows into training records for the guard.

PREREQUISITES FROM MEMBER A (dataset):
  * data/processed/mcptox.jsonl - parsed MCPTox rows in the shared schema (Nov 3)
  * the `split` column filled with server-level splits, ~31/7/7 servers (Nov 5)
  * user_request / proposed_call pairs for the intent-aware format (Nov 3)
Until those land, use the dummy file from `python -m guard.dummy_data`.
This module never assigns splits itself, so test servers cannot leak in.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

from data.schema import ToolRow, load_jsonl
from guard.formats import build_messages, classifier_text, supports, target_id, target_word

log = logging.getLogger(__name__)


class MissingPrerequisite(FileNotFoundError):
    """A file owned by another team member is not available yet."""


def load_rows(path: str | Path) -> list[ToolRow]:
    path = Path(path)
    if not path.exists():
        raise MissingPrerequisite(
            f"{path} not found. This file comes from Member A's MCPTox parser "
            "(data/processed/mcptox.jsonl). For a smoke run generate dummy data with "
            "`python -m guard.dummy_data` and pass --set data.path=data/dummy/dummy.jsonl"
        )
    return load_jsonl(path)


def select(rows: list[ToolRow], split: str, fmt: str) -> list[ToolRow]:
    """Rows of one split that can be rendered in `fmt`; refuses unsplit data."""
    unsplit = sum(1 for r in rows if r.split is None)
    if unsplit:
        raise ValueError(
            f"{unsplit} rows have no split. Server-level splits come from Member A "
            "(Nov 5); the guard never invents its own split."
        )
    in_split = [r for r in rows if r.split == split]
    chosen = [r for r in in_split if supports(r, fmt)]
    if len(chosen) < len(in_split):
        log.warning(
            "%s/%s: skipped %d rows without user_request/proposed_call",
            split,
            fmt,
            len(in_split) - len(chosen),
        )
    if not chosen:
        raise ValueError(f"no usable rows in split {split!r} for format {fmt!r}")
    return chosen


def summarize(rows: list[ToolRow]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "servers": len({r.server for r in rows}),
        "labels": dict(Counter(r.label for r in rows)),
        "attack_types": dict(Counter(r.attack_type for r in rows if r.attack_type)),
    }


def render_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Chat-template the messages, ending where the label word should start.

    Qwen3 is rendered with enable_thinking=False so the answer comes straight after
    the assistant tag. Tokenizers without a chat template (used in CPU tests) get a
    plain-text fallback.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    body = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
    return f"{body}\n\nAnswer:"


def completion_prefix(tokenizer: Any) -> str:
    """Plain-text prompts end in 'Answer:', so the label word needs a leading space."""
    return "" if getattr(tokenizer, "chat_template", None) else " "


def causal_records(rows: list[ToolRow], fmt: str, tokenizer: Any) -> list[dict[str, str]]:
    """Prompt-completion records for TRL's SFTTrainer (loss on the completion only)."""
    prefix = completion_prefix(tokenizer)
    return [
        {
            "id": row.id,
            "prompt": render_prompt(tokenizer, build_messages(row, fmt)),
            "completion": prefix + target_word(row),
        }
        for row in rows
    ]


def classifier_records(rows: list[ToolRow], fmt: str) -> list[dict[str, Any]]:
    """Text/label records for the ModernBERT classifier head."""
    return [
        {"id": row.id, "text": classifier_text(row, fmt), "label": target_id(row)}
        for row in rows
    ]
