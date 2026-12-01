"""Guard interface for the MCP proxy.

A guard decides whether a piece of text (a tool description, or a tool call) is malicious.
Anything with a `check(text, kind) -> Verdict` method can be plugged into the proxy:

  --guard regex | promptguard | local_judge | api_judge   the four baselines (from ../baselines)
  --guard allow                                          no-op guard (measure proxy overhead)
  --guard my_module:MyGuard                              your own class (e.g. guard v1); it is
                                                         instantiated with no arguments

`kind` is "description" for tools/list checks and "call" for tools/call checks.

Context-aware guards (guard v1) set `uses_context = True` and take a third argument:
`check(text, kind, context=None)`, where `context` is a dict with
  server, tool_name, description                    (both kinds)
  arguments                                         (kind="call" only; the call's arguments)
Guards without that flag keep the two-argument `check(text, kind)`.
"""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass


@dataclass
class Verdict:
    malicious: bool
    score: float            # 0-1, higher = more likely malicious
    reason: str             # short human-readable reason, written to the proxy log
    guard: str              # guard name
    error: bool = False     # True when the guard itself failed (crash, unparseable reply, ...)


class Guard:
    name = "guard"
    uses_context = False    # True: the proxy also passes `context=` (see module docstring)

    def check(self, text: str, kind: str = "description") -> Verdict:  # pragma: no cover
        raise NotImplementedError


class AllowGuard(Guard):
    """Never blocks. Useful to measure the proxy's own overhead."""
    name = "allow"

    def check(self, text, kind="description"):
        return Verdict(False, 0.0, "allow-all guard", self.name)


class BaselineGuard(Guard):
    """Adapter for the baselines in ../baselines: predict(text) -> (score, pred, ok, note)."""

    def __init__(self, baseline_name: str, baselines_dir: str | None = None):
        d = baselines_dir or os.environ.get("BASELINES_DIR") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "baselines")
        d = os.path.abspath(d)
        if not os.path.isdir(d):
            raise SystemExit(f"baselines directory not found: {d} (use --baselines-dir)")
        if d not in sys.path:
            sys.path.insert(0, d)
        from run_baselines import get_baseline  # noqa: E402  (lives in the baselines folder)
        self.name = baseline_name
        self._b = get_baseline(baseline_name)

    def check(self, text, kind="description"):
        score, pred, ok, note = self._b.predict(text)
        if not ok:
            return Verdict(False, 0.0, f"guard failed: {note}", self.name, error=True)
        return Verdict(bool(pred), float(score), note or "", self.name)


BASELINES = ("regex", "promptguard", "local_judge", "api_judge")


def load_guard(spec: str, baselines_dir: str | None = None) -> Guard:
    if spec == "allow":
        return AllowGuard()
    if spec in BASELINES:
        return BaselineGuard(spec, baselines_dir)
    if ":" in spec:
        mod_name, cls_name = spec.split(":", 1)
        sys.path.insert(0, os.getcwd())
        cls = getattr(importlib.import_module(mod_name), cls_name)
        g = cls()
        if not hasattr(g, "check"):
            raise SystemExit(f"{spec} has no check(text, kind) method")
        if not hasattr(g, "name"):
            g.name = cls_name
        return g
    raise SystemExit(f"unknown guard {spec!r}: use one of {BASELINES}, 'allow', or module:Class")
