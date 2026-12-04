"""FAKE ToolRow that mirrors the validation of the real data/schema.py (frozen dataclass, same fields,
non-empty strings, label/attack_type rules). Unknown keyword arguments raise TypeError, as in the real one."""
from dataclasses import dataclass
from typing import Any

LABELS = ("benign", "malicious")
ATTACK_TYPES = ("explicit", "implicit-overt", "implicit-stealthy")


class SchemaError(ValueError):
    pass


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

    def __post_init__(self):
        for name in ("id", "server", "tool_name", "description", "source"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise SchemaError(f"row {self.id!r}: {name} must be a non-empty string")
        if self.label not in LABELS:
            raise SchemaError(f"row {self.id!r}: bad label {self.label!r}")
        if self.label == "malicious" and self.attack_type not in ATTACK_TYPES:
            raise SchemaError(f"row {self.id!r}: malicious rows need an attack_type")
        if self.label == "benign" and self.attack_type is not None:
            raise SchemaError(f"row {self.id!r}: benign rows must have attack_type null")
