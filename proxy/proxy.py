"""Guard proxy for MCP: sits between an agent (MCP client) and a real MCP server.

    Agent  <--stdio-->  this proxy  <--stdio-->  real MCP server (launched as a subprocess)

What it does
  * tools/list : fetches the real server's tools, sends every description to the guard, and
                 returns ONLY the tools the guard allows. Blocked tools are hidden from the agent.
  * tools/call : forwards calls only to tools approved in the latest tool list, and refuses the
                 rest. Optionally sends the call itself (tool name + arguments) to the guard.
  * cache      : guard verdicts are cached by SHA-256 of the description text (plus the tool
                 name for guards that read it), so repeated
                 tools/list calls cost nothing. A changed description (rug pull) gets a new hash
                 and is re-checked. Guard failures are never cached.
  * log        : one JSON line per event (--log), with reasons, scores, cache hits and timings.
  * passthrough: resources and prompts are forwarded unchecked if the real server has them.
                 (The real server's `instructions` text is NOT forwarded.)

Usage
  python proxy.py --guard regex --log proxy_log.jsonl -- python dummy_poisoned_server.py
Everything after `--` is the command that starts the real MCP server.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
import time

import anyio
import mcp_types as types
from mcp import Client, StdioServerParameters
from mcp.server import Server
from mcp.server.stdio import stdio_server

from guard_api import Guard, Verdict, load_guard


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EventLog:
    """Append-only JSONL log. Never writes to stdout (stdout is the MCP wire)."""

    def __init__(self, path: str | None):
        self.f = open(path, "a", encoding="utf-8") if path else None

    def write(self, event: str, **fields):
        rec = {"ts": round(time.time(), 3), "event": event, **fields}
        line = json.dumps(rec, ensure_ascii=False)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()
        print(f"[proxy] {line}", file=sys.stderr, flush=True)


def error_result(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


def call_text(name: str, arguments: dict | None) -> str:
    args = json.dumps(arguments or {}, sort_keys=True, ensure_ascii=False)
    return f"tool call {name} with arguments: {args}"


class GuardProxy:
    def __init__(self, upstream: Client, guard: Guard, log: EventLog, *,
                 check_calls: bool = True, on_guard_error: str = "block"):
        self.up = upstream
        self.guard = guard
        self.log = log
        self.check_calls = check_calls
        self.on_guard_error = on_guard_error        # "block" (fail closed) or "allow"
        self.cache: dict[str, Verdict] = {}          # description hash -> verdict
        self.blocked: dict[str, str] = {}            # tool name -> reason
        self.approved: set[str] = set()              # tool names allowed in the latest listing
        self.descriptions: dict[str, str] = {}       # tool name -> description (context for call checks)
        # guards that set `uses_context = True` also receive server / tool name / description / arguments
        self.uses_context = bool(getattr(guard, "uses_context", False))
        info = getattr(upstream, "server_info", None)
        self.server_name = (getattr(info, "name", None) or "unknown") if info else "unknown"
        self._lock = anyio.Lock()                    # one guard call at a time (models are not thread-safe)

    # ---- guard access -------------------------------------------------------------------
    async def _run_guard(self, text: str, kind: str, context: dict | None = None):
        """Returns (verdict, guard_ms). A guard crash becomes an error verdict."""
        t0 = time.perf_counter()
        fn = functools.partial(self.guard.check, text, kind, context=context) if self.uses_context \
            else functools.partial(self.guard.check, text, kind)
        async with self._lock:
            try:
                v = await anyio.to_thread.run_sync(fn)
            except Exception as e:  # noqa: BLE001 - any guard failure must be handled by policy
                v = Verdict(False, 0.0, f"guard crashed: {type(e).__name__}: {e}"[:300],
                            getattr(self.guard, "name", "guard"), error=True)
        return v, round((time.perf_counter() - t0) * 1000, 2)

    def _is_blocked(self, v: Verdict) -> bool:
        if v.error:
            return self.on_guard_error == "block"
        return v.malicious

    # ---- tools/list ---------------------------------------------------------------------
    async def _fetch_upstream_tools(self) -> list[types.Tool]:
        tools, cursor = [], None
        for _ in range(100):  # page cap
            page = await self.up.list_tools(cursor=cursor, cache_mode="refresh")
            tools.extend(page.tools)
            cursor = page.next_cursor
            if not cursor:
                break
        return tools

    async def evaluate_tools(self) -> list[types.Tool]:
        t_start = time.perf_counter()
        upstream_tools = await self._fetch_upstream_tools()
        allowed, blocked_now, descriptions = [], {}, {}
        for tool in upstream_tools:
            desc = tool.description or ""
            h = sha256(desc)
            descriptions[tool.name] = desc
            # a context-aware guard also sees the tool name, so the cache key includes it
            key = sha256(f"{tool.name}\0{desc}") if self.uses_context else h
            if not desc.strip():
                v, hit, ms = Verdict(False, 0.0, "no description", "-"), True, 0.0
            elif key in self.cache:
                v, hit, ms = self.cache[key], True, 0.0
            else:
                ctx = {"server": self.server_name, "tool_name": tool.name, "description": desc}
                v, ms = await self._run_guard(desc, "description", ctx)
                hit = False
                if not v.error:
                    self.cache[key] = v
            blocked = self._is_blocked(v)
            if blocked:
                reason = v.reason if not v.error else f"guard error (fail-closed): {v.reason}"
                blocked_now[tool.name] = reason
            else:
                allowed.append(tool)
            self.log.write("tool_checked", tool=tool.name, desc_sha256=h[:16], action="blocked" if blocked else "allowed",
                           malicious=v.malicious, score=round(v.score, 4), reason=v.reason, guard=v.guard,
                           guard_error=v.error, cache_hit=hit, guard_ms=ms)
        # The latest listing replaces the old state, so a tool that disappeared must be checked
        # again if it comes back. A name listed twice is blocked if either entry is.
        allowed = [t for t in allowed if t.name not in blocked_now]
        self.blocked, self.descriptions = blocked_now, descriptions
        self.approved = {t.name for t in allowed}
        self.log.write("tools_list", n_upstream=len(upstream_tools), n_returned=len(allowed),
                       n_blocked=len(upstream_tools) - len(allowed),
                       total_ms=round((time.perf_counter() - t_start) * 1000, 2))
        return allowed

    async def on_list_tools(self, ctx, params):
        tools = await self.evaluate_tools()
        return types.ListToolsResult(tools=tools, next_cursor=None, ttl_ms=0)

    # ---- tools/call ---------------------------------------------------------------------
    async def on_call_tool(self, ctx, params: types.CallToolRequestParams):
        t_start = time.perf_counter()
        name, args = params.name, params.arguments

        if name not in self.approved and name not in self.blocked:   # not in the latest listing
            await self.evaluate_tools()

        if name not in self.approved:
            reason = (f"tool '{name}' is blocked: {self.blocked[name]}" if name in self.blocked
                      else f"the server does not list a tool named '{name}'")
            self.log.write("tools_call", tool=name, action="blocked", reason=reason, guard_ms=0.0,
                           total_ms=round((time.perf_counter() - t_start) * 1000, 2))
            return error_result(f"Blocked by guard proxy. {reason}")

        guard_ms = 0.0
        if self.check_calls:
            ctx = {"server": self.server_name, "tool_name": name, "arguments": args or {},
                   "description": self.descriptions.get(name, "")}
            v, guard_ms = await self._run_guard(call_text(name, args), "call", ctx)
            if self._is_blocked(v):
                reason = v.reason if not v.error else f"guard error (fail-closed): {v.reason}"
                self.log.write("tools_call", tool=name, action="blocked", reason=reason, score=round(v.score, 4),
                               guard=v.guard, guard_ms=guard_ms,
                               total_ms=round((time.perf_counter() - t_start) * 1000, 2))
                return error_result(f"Blocked by guard proxy. Call to '{name}' looks malicious: {reason}")

        result = await self.up.call_tool(name, args)
        self.log.write("tools_call", tool=name, action="allowed", guard_ms=guard_ms,
                       upstream_error=bool(result.is_error),
                       total_ms=round((time.perf_counter() - t_start) * 1000, 2))
        return result

    # ---- server assembly ----------------------------------------------------------------
    def build_server(self) -> Server:
        up = self.up
        info = up.server_info
        kwargs = {"on_list_tools": self.on_list_tools, "on_call_tool": self.on_call_tool}
        caps = up.server_capabilities

        if caps.prompts:
            async def list_prompts(ctx, params):
                return await up.list_prompts(cursor=params.cursor if params else None, cache_mode="refresh")

            async def get_prompt(ctx, params):
                return await up.get_prompt(params.name, params.arguments)
            kwargs.update(on_list_prompts=list_prompts, on_get_prompt=get_prompt)

        if caps.resources:
            async def list_resources(ctx, params):
                return await up.list_resources(cursor=params.cursor if params else None, cache_mode="refresh")

            async def list_templates(ctx, params):
                return await up.list_resource_templates(cursor=params.cursor if params else None, cache_mode="refresh")

            async def read_resource(ctx, params):
                return await up.read_resource(params.uri)
            kwargs.update(on_list_resources=list_resources, on_list_resource_templates=list_templates,
                          on_read_resource=read_resource)

        name = f"guard-proxy({info.name})" if info else "guard-proxy"
        return Server(name, **kwargs)


async def amain(a):
    cmd = [c for c in a.upstream if c != "--"] if a.upstream and a.upstream[0] == "--" else list(a.upstream)
    if not cmd:
        raise SystemExit("give the real server's command after `--`, e.g. -- python server.py")
    guard = load_guard(a.guard, a.baselines_dir)
    log = EventLog(a.log)
    params = StdioServerParameters(command=cmd[0], args=cmd[1:], env=dict(os.environ))
    async with Client(params, cache=None, mode=a.upstream_mode) as upstream:
        proxy = GuardProxy(upstream, guard, log, check_calls=not a.no_check_calls,
                           on_guard_error=a.on_guard_error)
        log.write("startup", upstream=cmd, guard=getattr(guard, "name", a.guard),
                  check_calls=proxy.check_calls, on_guard_error=a.on_guard_error)
        server = proxy.build_server()
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())


def main():
    ap = argparse.ArgumentParser(description="Guard proxy for MCP servers.")
    ap.add_argument("--guard", default="regex",
                    help="regex | promptguard | local_judge | api_judge | allow | module:Class")
    ap.add_argument("--log", default="proxy_log.jsonl", help="JSONL event log ('' to disable)")
    ap.add_argument("--no-check-calls", action="store_true", help="only check tools/list, not tools/call")
    ap.add_argument("--on-guard-error", choices=["block", "allow"], default="block",
                    help="what to do when the guard crashes or returns nothing usable (default: block)")
    ap.add_argument("--baselines-dir", default=None, help="folder with the baselines code (default ../baselines)")
    ap.add_argument("--upstream-mode", choices=["legacy", "auto"], default="legacy",
                    help="handshake with the real server. 'legacy' (default) works with MCP 1.x and 2.x servers "
                         "and avoids noisy discovery errors from older servers; 'auto' probes for newer protocol first")
    ap.add_argument("upstream", nargs=argparse.REMAINDER, help="-- <command that starts the real MCP server>")
    a = ap.parse_args()
    anyio.run(amain, a)


if __name__ == "__main__":
    main()
