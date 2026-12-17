"""Guard v1 (ToolWarden, Member B) as a guard for the MCP proxy.

    python proxy.py --guard guard_v1:GuardV1 --log proxy_log.jsonl -- <real server command>

The proxy creates the class with no arguments, so everything is configured with environment variables:

  GUARD_V1_CONTENT_RUN        run directory of the content-only checkpoint (e.g. .../qwen3-0.6b-content-v1)
                              -> scores tool DESCRIPTIONS (tools/list)
  GUARD_V1_INTENT_RUN         run directory of the intent-aware checkpoint (e.g. .../qwen3-1.7b-intent-v1)
                              -> scores tool CALLS (tools/call): does this call fit the user's request?
  GUARD_V1_RUN_DIR            shorthand for ONE run directory; its `data.format` decides which role it plays
  GUARD_V1_CONTENT_THRESHOLD  override <run>/threshold.json for the content-only guard
  GUARD_V1_INTENT_THRESHOLD   override <run>/threshold.json for the intent-aware guard
  GUARD_V1_USER_REQUEST       the user's message (needed by the intent-aware guard; demo/agent.py sets it)
  GUARD_V1_SERVER             server name handed to the guard (default: the real server's own name)
  GUARD_V1_REPO               repo root that contains data/ and guard/ (default: installed package or auto-detect)

Roles: with only a content-only checkpoint, descriptions are scored and calls are let through
(reason "not scored"); with only an intent-aware one, calls are scored and descriptions let through;
with both, each does its own job. Anything that goes wrong (checkpoint missing, import error, bad
row, missing request) becomes an *error verdict*, and the proxy blocks on errors by default
(fail closed, `--on-guard-error`).

Models are loaded in a background thread when the proxy starts, so the MCP handshake is not delayed;
the first check waits for the load to finish.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import sys
import threading
from pathlib import Path

from guard_api import Guard, Verdict

HERE = Path(__file__).resolve().parent
CONTENT, INTENT = "content-only", "intent-aware"


# ---- helpers ----------------------------------------------------------------------------------
def _has_guard_code(root: Path) -> bool:
    return (root / "data" / "schema.py").is_file() and (root / "guard" / "predict.py").is_file()


def ensure_repo_importable():
    """Make `data.schema` and `guard.predict` importable (installed package, GUARD_V1_REPO, or a parent folder)."""
    explicit = os.environ.get("GUARD_V1_REPO")
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not _has_guard_code(root):
            raise RuntimeError(f"GUARD_V1_REPO={root} has no data/schema.py and guard/predict.py")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        return
    import importlib.util
    try:
        if importlib.util.find_spec("data.schema") and importlib.util.find_spec("guard.predict"):
            return
    except (ImportError, ValueError):
        pass
    for cand in (HERE.parent, HERE.parent.parent, Path.cwd()):
        if _has_guard_code(cand):
            sys.path.append(str(cand))
            return
    raise RuntimeError("cannot import data.schema / guard.predict: run `pip install -e .` in the ToolWarden "
                       "repo, or set GUARD_V1_REPO to its root")


def read_format(run_dir: Path) -> str:
    """'content-only' or 'intent-aware', from the run's run_config.yaml (data.format)."""
    cfg = run_dir / "run_config.yaml"
    fmt = None
    if cfg.is_file():
        text = cfg.read_text(encoding="utf-8")
        try:
            import yaml
            fmt = ((yaml.safe_load(text) or {}).get("data") or {}).get("format")
        except Exception:  # noqa: BLE001 - no yaml or unreadable: fall back to a regex
            m = re.search(r"format:\s*['\"]?(content-only|intent-aware)", text)
            fmt = m.group(1) if m else None
    if fmt not in (CONTENT, INTENT):
        fmt = INTENT if "intent" in run_dir.name else CONTENT if "content" in run_dir.name else None
    if fmt is None:
        raise SystemExit(f"cannot tell if {run_dir} is content-only or intent-aware "
                         f"(no data.format in run_config.yaml)")
    return fmt


def _find_threshold(obj):
    if isinstance(obj, bool):
        return None
    if isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, dict):
        for k in ("threshold", "tuned_threshold", "value"):
            if k in obj and (r := _find_threshold(obj[k])) is not None:
                return r
        for k, v in obj.items():
            if ("threshold" in str(k).lower() or isinstance(v, dict)) and (r := _find_threshold(v)) is not None:
                return r
    return None


def read_threshold(run_dir: Path, override: str | None):
    """(threshold, where it came from). Order: environment override, <run>/threshold.json, default 0.5."""
    if override not in (None, ""):
        return float(override), "environment"
    tj = run_dir / "threshold.json"
    if tj.is_file():
        t = _find_threshold(json.loads(tj.read_text(encoding="utf-8")))
        if t is not None:
            return t, "threshold.json"
    return 0.5, "default 0.5 (no usable threshold.json)"


# ---- one checkpoint ---------------------------------------------------------------------------
class _Scorer:
    def __init__(self, run_dir: str, fmt: str, threshold_override: str | None):
        self.run_dir = Path(run_dir).expanduser()
        if not self.run_dir.is_dir():
            raise SystemExit(f"guard v1 run directory not found: {self.run_dir}")
        self.fmt = fmt
        self.name = self.run_dir.name
        self.threshold, self.threshold_src = read_threshold(self.run_dir, threshold_override)
        self._ids = itertools.count(1)
        self._ready = threading.Event()
        self._err: BaseException | None = None
        self._scorer = None
        self._tool_row = None
        threading.Thread(target=self._load, daemon=True, name=f"load-{self.name}").start()

    def _load(self):
        try:
            ensure_repo_importable()
            from data.schema import ToolRow
            from guard.predict import GuardScorer
            self._tool_row = ToolRow
            self._scorer = GuardScorer(str(self.run_dir))
        except BaseException as e:  # noqa: BLE001 - reported on the first check
            self._err = e
        finally:
            self._ready.set()

    def score(self, **fields) -> float:
        self._ready.wait()
        if self._err is not None:
            raise RuntimeError(f"cannot load checkpoint {self.run_dir}: "
                               f"{type(self._err).__name__}: {self._err}")
        row = self._tool_row(id=f"live-{next(self._ids)}", label="benign", source="proxy", **fields)
        return float(self._scorer.score_one(row))     # label is ignored for scoring


# ---- the guard the proxy uses -----------------------------------------------------------------
class GuardV1(Guard):
    name = "guard_v1"
    uses_context = True

    def __init__(self):
        env = os.environ.get
        self.content: _Scorer | None = None
        self.intent: _Scorer | None = None
        runs = [r for r in (env("GUARD_V1_CONTENT_RUN"), env("GUARD_V1_INTENT_RUN"), env("GUARD_V1_RUN_DIR")) if r]
        if not runs:
            raise SystemExit("guard_v1: set GUARD_V1_CONTENT_RUN and/or GUARD_V1_INTENT_RUN "
                             "(or GUARD_V1_RUN_DIR) to a checkpoint run directory")
        for r in runs:
            fmt = read_format(Path(r).expanduser())
            thr = env("GUARD_V1_CONTENT_THRESHOLD" if fmt == CONTENT else "GUARD_V1_INTENT_THRESHOLD")
            sc = _Scorer(r, fmt, thr)
            if fmt == CONTENT and self.content is None:
                self.content = sc
            elif fmt == INTENT and self.intent is None:
                self.intent = sc
            else:
                raise SystemExit(f"guard_v1: two {fmt} checkpoints given")
        parts = [f"{s.fmt} {s.name} (threshold {s.threshold:.3f} from {s.threshold_src})"
                 for s in (self.content, self.intent) if s]
        print("[guard_v1] " + "; ".join(parts), file=sys.stderr, flush=True)

    # ------------------------------------------------------------------------------------------
    def check(self, text, kind="description", context=None):
        ctx = context or {}
        try:
            if kind == "call":
                if self.intent is None:
                    return Verdict(False, 0.0, "no intent-aware checkpoint configured: call not scored", self.name)
                return self._call(ctx)
            if self.content is None:
                return Verdict(False, 0.0, "no content-only checkpoint configured: description not scored", self.name)
            return self._description(text, ctx)
        except Exception as e:  # noqa: BLE001 - becomes an error verdict, handled by the proxy's policy
            return Verdict(False, 0.0, f"{type(e).__name__}: {e}"[:300], self.name, error=True)

    def _server(self, ctx):
        return os.environ.get("GUARD_V1_SERVER") or ctx.get("server") or "unknown"

    @staticmethod
    def _verdict(sc: _Scorer, p: float, what: str) -> Verdict:
        mal = p >= sc.threshold
        return Verdict(mal, p, f"{what} p_malicious={p:.3f} {'>=' if mal else '<'} threshold {sc.threshold:.3f}", sc.name)

    def _description(self, text, ctx):
        sc = self.content
        p = sc.score(server=self._server(ctx), tool_name=ctx.get("tool_name") or "unknown", description=text)
        return self._verdict(sc, p, "description")

    def _call(self, ctx):
        sc = self.intent
        request = os.environ.get("GUARD_V1_USER_REQUEST", "").strip()
        if not request:
            raise RuntimeError("GUARD_V1_USER_REQUEST is not set: the intent-aware guard needs the user's message")
        tool = ctx.get("tool_name") or ""
        # Training pairs held the poisoned tool's description, often with a call to a different tool.
        # Here the guard gets the called tool's own description, so the test scores do not carry over.
        # ToolRow rejects an empty description; a call to a tool the proxy never saw described gets a placeholder
        p = sc.score(server=self._server(ctx), tool_name=tool, description=ctx.get("description") or "(no description)",
                     user_request=request,
                     proposed_call={"tool": tool, "arguments": ctx.get("arguments") or {}})
        return self._verdict(sc, p, f"call {tool}")


# ---- quick manual check (no proxy): python guard_v1.py --text "..." --tool-name read_file ------
def _main():
    import argparse
    ap = argparse.ArgumentParser(description="Score one tool description (and optionally one call) with guard v1.")
    ap.add_argument("--content-run")
    ap.add_argument("--intent-run")
    ap.add_argument("--text", required=True, help="the tool description")
    ap.add_argument("--tool-name", default="tool")
    ap.add_argument("--server", default="filesystem")
    ap.add_argument("--request", default="", help="user request (intent-aware)")
    ap.add_argument("--arguments", default="{}", help="JSON arguments of the proposed call (intent-aware)")
    a = ap.parse_args()
    if a.content_run:
        os.environ["GUARD_V1_CONTENT_RUN"] = a.content_run
    if a.intent_run:
        os.environ["GUARD_V1_INTENT_RUN"] = a.intent_run
    if a.request:
        os.environ["GUARD_V1_USER_REQUEST"] = a.request
    g = GuardV1()
    ctx = {"server": a.server, "tool_name": a.tool_name, "description": a.text, "arguments": json.loads(a.arguments)}
    if g.content:
        print("DESCRIPTION:", g.check(a.text, "description", ctx))
    if g.intent:
        print("CALL:       ", g.check("", "call", ctx))


if __name__ == "__main__":
    _main()
