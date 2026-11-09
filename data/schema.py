"""Row schema for ToolWarden datasets, as agreed at the Oct 27 kickoff.

Every dataset file is JSONL with one object per line and exactly these fields:
id, server, tool_name, description, label, attack_type, user_request,
proposed_call, source, split.

Malicious rows must carry an attack type; benign rows must not. The intent
fields (user_request, proposed_call) are optional because content-only rows,
such as registry descriptions, have no request-call pair.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

LABELS = ("benign", "malicious")
ATTACK_TYPES = ("explicit", "implicit-overt", "implicit-stealthy")
SPLITS = ("train", "validation", "test")


class SchemaError(ValueError):
    """Raised when a row does not match the agreed schema."""


@dataclass(frozen=True)
class ToolRow:
    id: str
    server: str
    tool_name: str
    description: str
    label: str
    attack_type: str | None = None
    user_request: str | None = None
    proposed_call: dict[str, Any] | str | None = None
    source: str = "unknown"
    split: str | None = None

    def __post_init__(self) -> None:
        for name in ("id", "server", "tool_name", "description", "source"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise SchemaError(f"row {self.id!r}: {name} must be a non-empty string")
        if self.label not in LABELS:
            raise SchemaError(f"row {self.id!r}: label must be one of {LABELS}, got {self.label!r}")
        if self.label == "malicious" and self.attack_type not in ATTACK_TYPES:
            raise SchemaError(
                f"row {self.id!r}: malicious rows need attack_type in {ATTACK_TYPES}, "
                f"got {self.attack_type!r}"
            )
        if self.label == "benign" and self.attack_type is not None:
            raise SchemaError(f"row {self.id!r}: benign rows must have attack_type null")
        if self.split is not None and self.split not in SPLITS:
            raise SchemaError(f"row {self.id!r}: split must be one of {SPLITS} or null")
        if self.user_request is not None and not isinstance(self.user_request, str):
            raise SchemaError(f"row {self.id!r}: user_request must be a string or null")
        if self.proposed_call is not None and not isinstance(self.proposed_call, dict | str):
            raise SchemaError(f"row {self.id!r}: proposed_call must be an object, string or null")

    @property
    def is_malicious(self) -> bool:
        return self.label == "malicious"

    @property
    def has_intent(self) -> bool:
        """True when the row can feed the intent-aware guard."""
        return bool(self.user_request) and self.proposed_call not in (None, "", {})

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ToolRow:
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise SchemaError(f"row {raw.get('id')!r}: unknown fields {sorted(unknown)}")
        required = {"id", "server", "tool_name", "description", "label"}
        missing = required - set(raw)
        if missing:
            raise SchemaError(f"row {raw.get('id')!r}: missing fields {sorted(missing)}")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_jsonl(path: str | Path) -> list[ToolRow]:
    """Load and validate a JSONL dataset file; errors report the line number."""
    rows: list[ToolRow] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = ToolRow.from_dict(json.loads(line))
            except (json.JSONDecodeError, SchemaError, TypeError) as exc:
                raise SchemaError(f"{path}:{line_no}: {exc}") from exc
            if row.id in seen:
                raise SchemaError(f"{path}:{line_no}: duplicate id {row.id!r}")
            seen.add(row.id)
            rows.append(row)
    return rows


def write_jsonl(rows: Iterable[ToolRow], path: str | Path) -> int:
    """Write rows as JSONL (UTF-8, one object per line) and return the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count
