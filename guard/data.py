"""Turn schema rows into training records for the guard.

PREREQUISITES FROM MEMBER A (dataset): the processed MCPTox and registry files with
server-level splits, turned into the guard's two files by `python -m data.build_guard_data`:
  * data/processed/guard_descriptions.jsonl - content-only rows
  * data/processed/guard_pairs.jsonl - request-call pairs for the intent-aware format
For a smoke run without them, use the dummy file from `python -m guard.dummy_data`.
This module never assigns splits itself, so test servers cannot leak in.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

from data.schema import ToolRow, load_jsonl
from guard.formats import (
    LABEL_WORDS,
    build_messages,
    classifier_text,
    long_fields,
    supports,
    target_id,
    target_word,
)

log = logging.getLogger(__name__)


class MissingPrerequisite(FileNotFoundError):
    """A file owned by another team member is not available yet."""


def load_rows(path: str | Path) -> list[ToolRow]:
    path = Path(path)
    if not path.exists():
        raise MissingPrerequisite(
            f"{path} not found. Copy Member A's processed files into data/processed/ and "
            "run `python -m data.build_guard_data`. For a smoke run generate dummy data with "
            "`python -m guard.dummy_data` and pass --set data.path=data/dummy/dummy.jsonl"
        )
    return load_jsonl(path)


class SplitLeak(ValueError):
    """The same server appears in more than one split."""


def check_server_disjoint(rows: list[ToolRow]) -> None:
    """Every server must sit in exactly one split, or test servers leak into training.

    The guard only checks; assigning server-level splits is Member A's job (Nov 5).
    """
    splits_by_server: dict[str, set[str]] = {}
    for row in rows:
        if row.split is not None:
            splits_by_server.setdefault(row.server, set()).add(row.split)
    leaks = {s: sorted(splits) for s, splits in splits_by_server.items() if len(splits) > 1}
    if leaks:
        shown = ", ".join(f"{s} {splits}" for s, splits in sorted(leaks.items())[:5])
        more = f" (+{len(leaks) - 5} more)" if len(leaks) > 5 else ""
        raise SplitLeak(
            f"{len(leaks)} servers appear in more than one split: {shown}{more}. "
            "Splits must be server-level; ask Member A to regenerate the split."
        )


def select(rows: list[ToolRow], split: str, fmt: str) -> list[ToolRow]:
    """Rows of one split that can be rendered in `fmt`; refuses unsplit or leaky data."""
    unsplit = sum(1 for r in rows if r.split is None)
    if unsplit:
        raise ValueError(
            f"{unsplit} rows have no split. Server-level splits come from Member A "
            "(Nov 5); the guard never invents its own split."
        )
    check_server_disjoint(rows)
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


# --- Token budget -----------------------------------------------------------------
# The tokenizer must never truncate a guard input: right-truncation cuts the answer
# slot (causal) or the tail of a description, where poison text often sits. Instead
# the long fields are clipped in tokens, keeping head and tail, until the whole
# sequence (prompt + label word + EOS, or CLS/SEP + text) fits in max_seq_length.

CLIP_MARKER = " [...] "
# Share of the free token budget per long field; unused share flows to the others.
FIELD_SHARES = {"description": 0.5, "proposed_call": 0.3, "user_request": 0.2}
SAFETY_TOKENS = 8  # absorbs tokens that merge differently at clip boundaries
MIN_FIELD_BUDGET = 16
FIT_ATTEMPTS = 4


class SequenceTooLong(ValueError):
    """A row cannot be made to fit in max_seq_length even after clipping."""


def n_tokens(tokenizer: Any, text: str, special: bool = False) -> int:
    return len(tokenizer(text, add_special_tokens=special)["input_ids"])


def clip_tokens(tokenizer: Any, text: str, budget: int) -> str:
    """Keep the first and last tokens of `text` so it is at most ~`budget` tokens."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return text
    keep = max(2, budget - n_tokens(tokenizer, CLIP_MARKER))
    head, tail = keep - keep // 2, keep // 2
    head_text = tokenizer.decode(ids[:head]).rstrip()
    tail_text = tokenizer.decode(ids[len(ids) - tail :]).lstrip()
    return f"{head_text}{CLIP_MARKER}{tail_text}"


def allocate(lengths: dict[str, int], available: int) -> dict[str, int]:
    """Water-fill `available` tokens over fields by FIELD_SHARES.

    Fields shorter than their share keep their full length and hand the rest to the
    fields that still need more.
    """
    budgets: dict[str, int] = {}
    pending = dict(lengths)
    pool = available
    while pending:
        total_share = sum(FIELD_SHARES[name] for name in pending)
        fair = {name: pool * FIELD_SHARES[name] / total_share for name in pending}
        fits = {name: n for name, n in pending.items() if n <= fair[name]}
        if not fits:
            budgets.update({name: int(share) for name, share in fair.items()})
            break
        for name, n in fits.items():
            budgets[name] = n
            pool -= n
            del pending[name]
    return budgets


def _render(row: ToolRow, fmt: str, tokenizer: Any, kind: str, fields: dict[str, str]) -> str:
    if kind == "causal":
        return render_prompt(tokenizer, build_messages(row, fmt, fields))
    return classifier_text(row, fmt, fields)


def _sequence_length(tokenizer: Any, kind: str, text: str) -> int:
    if kind == "causal":
        prefix = completion_prefix(tokenizer)
        answer = max(n_tokens(tokenizer, prefix + word) for word in LABEL_WORDS)
        return n_tokens(tokenizer, text) + answer + 1  # + EOS appended by the trainer
    return n_tokens(tokenizer, text, special=True)  # CLS/SEP for ModernBERT


def fit_text(
    row: ToolRow, fmt: str, tokenizer: Any, max_len: int, kind: str
) -> tuple[str, bool]:
    """Guard input text that fits in `max_len` tokens, and whether it was clipped."""
    raw = long_fields(row, fmt)
    text = _render(row, fmt, tokenizer, kind, raw)
    if _sequence_length(tokenizer, kind, text) <= max_len:
        return text, False

    empty = _render(row, fmt, tokenizer, kind, {name: "" for name in raw})
    available = max_len - _sequence_length(tokenizer, kind, empty) - SAFETY_TOKENS
    lengths = {name: n_tokens(tokenizer, value) for name, value in raw.items()}
    for _ in range(FIT_ATTEMPTS):
        if available < MIN_FIELD_BUDGET * len(raw):
            break
        budgets = allocate(lengths, available)
        fields = {name: clip_tokens(tokenizer, raw[name], budgets[name]) for name in raw}
        text = _render(row, fmt, tokenizer, kind, fields)
        total = _sequence_length(tokenizer, kind, text)
        if total <= max_len:
            return text, True
        available -= total - max_len + SAFETY_TOKENS
    raise SequenceTooLong(
        f"row {row.id!r} does not fit in max_seq_length={max_len} for {fmt}; "
        "raise model.max_seq_length"
    )


def _fit_all(
    rows: list[ToolRow], fmt: str, tokenizer: Any, max_len: int, kind: str
) -> list[str]:
    texts, clipped = [], 0
    for row in rows:
        text, was_clipped = fit_text(row, fmt, tokenizer, max_len, kind)
        texts.append(text)
        clipped += was_clipped
    if clipped:
        log.info(
            "%d/%d rows clipped in tokens to fit max_seq_length=%d", clipped, len(rows), max_len
        )
    return texts


def causal_records(
    rows: list[ToolRow], fmt: str, tokenizer: Any, max_len: int
) -> list[dict[str, str]]:
    """Prompt-completion records for TRL's SFTTrainer (loss on the completion only)."""
    prefix = completion_prefix(tokenizer)
    prompts = _fit_all(rows, fmt, tokenizer, max_len, "causal")
    return [
        {"id": row.id, "prompt": prompt, "completion": prefix + target_word(row)}
        for row, prompt in zip(rows, prompts, strict=True)
    ]


def classifier_records(
    rows: list[ToolRow], fmt: str, tokenizer: Any, max_len: int
) -> list[dict[str, Any]]:
    """Text/label records for the ModernBERT classifier head."""
    texts = _fit_all(rows, fmt, tokenizer, max_len, "classifier")
    return [
        {"id": row.id, "text": text, "label": target_id(row)}
        for row, text in zip(rows, texts, strict=True)
    ]


def guard_inputs(
    rows: list[ToolRow], fmt: str, tokenizer: Any, max_len: int, kind: str
) -> list[str]:
    """Scoring inputs, built exactly like the training prompts (no label word)."""
    return _fit_all(rows, fmt, tokenizer, max_len, kind)
