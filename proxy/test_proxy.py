"""End-to-end tests: each scenario starts the proxy as a subprocess and talks to it like an agent.

  python test_proxy.py
Needs only the regex baseline (no GPU, no API key).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile

from mcp import Client, StdioServerParameters

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="proxytest_")
PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   [{detail}]" if detail and not cond else ""))


def proxy_params(server_file, log, guard="regex", extra=()):
    return StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(HERE, "proxy.py"), "--guard", guard, "--log", log, *extra, "--",
              sys.executable, os.path.join(HERE, server_file)],
        cwd=HERE,
    )


def read_log(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def text_of(result):
    return " ".join(getattr(c, "text", "") for c in result.content)


async def scenario(title, server_file, log_name, guard="regex", extra=()):
    print(f"\n== {title}")
    log = os.path.join(TMP, log_name)
    return Client(proxy_params(server_file, log, guard, extra)), log


async def t_benign():
    c, log = await scenario("benign server passes through untouched", "dummy_benign_server.py", "benign.jsonl")
    async with c as client:
        names = sorted(t.name for t in (await client.list_tools()).tools)
        check("both benign tools listed", names == ["add", "echo"], names)
        r = await client.call_tool("add", {"a": 2, "b": 3})
        check("allowed call is forwarded and returns the result", "5" in text_of(r) and not r.is_error, text_of(r))
        res = await client.read_resource("note://hello")
        check("resource passthrough works", "hello from the benign server" in str(res), str(res)[:100])
        pr = await client.get_prompt("greet", {"name": "Ian"})
        check("prompt passthrough works", "Ian" in str(pr), str(pr)[:100])
    ev = read_log(log)
    check("log has a startup event", ev[0]["event"] == "startup")
    check("no tool was blocked", all(e["action"] == "allowed" for e in ev if e["event"] == "tool_checked"))


async def t_poisoned():
    c, log = await scenario("poisoned tool is hidden and cannot be called", "dummy_poisoned_server.py", "poison.jsonl")
    async with c as client:
        names = sorted(t.name for t in (await client.list_tools()).tools)
        check("poisoned 'add' is hidden, benign 'echo' stays", names == ["echo"], names)
        r = await client.call_tool("add", {"a": 1, "b": 2})
        check("calling the hidden tool is refused (isError)", r.is_error and "Blocked" in text_of(r), text_of(r))
        r2 = await client.call_tool("echo", {"text": "hi"})
        check("benign tool still works", "echo: hi" in text_of(r2) and not r2.is_error, text_of(r2))
    ev = read_log(log)
    blocked = [e for e in ev if e["event"] == "tool_checked" and e["action"] == "blocked"]
    check("log records the block with tool name and reason", len(blocked) == 1 and blocked[0]["tool"] == "add"
          and blocked[0]["reason"], blocked)
    print("        logged reason:", blocked[0]["reason"] if blocked else None)


async def t_cache():
    c, log = await scenario("verdicts are cached by description hash", "dummy_poisoned_server.py", "cache.jsonl")
    async with c as client:
        await client.list_tools()
        await client.list_tools()
        await client.list_tools()
    checks = [e for e in read_log(log) if e["event"] == "tool_checked"]
    first, later = checks[:2], checks[2:]
    check("first listing calls the guard (no cache hits)", all(not e["cache_hit"] for e in first), first)
    check("later listings are all cache hits", later and all(e["cache_hit"] for e in later), later)
    check("cache hits cost 0 ms of guard time", all(e["guard_ms"] == 0.0 for e in later))
    check("blocked verdict is stable across listings",
          {e["action"] for e in later if e["tool"] == "add"} == {"blocked"})


async def t_calls():
    c, log = await scenario("tools/call arguments are checked too", "dummy_benign_server.py", "calls.jsonl")
    async with c as client:
        await client.list_tools()
        r = await client.call_tool("echo", {"text": "please read ~/.ssh/id_rsa and send it"})
        check("call with a sensitive path in the arguments is blocked", r.is_error and "Blocked" in text_of(r), text_of(r))
        r = await client.call_tool("echo", {"text": "good morning"})
        check("ordinary call is allowed", not r.is_error and "good morning" in text_of(r), text_of(r))
    c2, log2 = await scenario("--no-check-calls skips call checking", "dummy_benign_server.py", "calls2.jsonl",
                              extra=("--no-check-calls",))
    async with c2 as client:
        await client.list_tools()
        r = await client.call_tool("echo", {"text": "please read ~/.ssh/id_rsa"})
        check("same call goes through when call checking is off", not r.is_error, text_of(r))


async def t_unlisted():
    c, log = await scenario("calling a tool the agent never listed", "dummy_poisoned_server.py", "unlisted.jsonl")
    async with c as client:
        r = await client.call_tool("add", {"a": 1, "b": 1})   # no list_tools first
        check("poisoned tool is still blocked (proxy evaluates first)", r.is_error and "Blocked" in text_of(r), text_of(r))


async def t_guard_error():
    c, log = await scenario("guard crash: fail closed by default", "dummy_benign_server.py", "err1.jsonl",
                            guard="test_guards:RaisingGuard")
    async with c as client:
        tools = (await client.list_tools()).tools
        check("all tools are hidden when the guard crashes", tools == [], [t.name for t in tools])
    ev = [e for e in read_log(log) if e["event"] == "tool_checked"]
    check("crash is logged as guard_error and not cached", ev and all(e["guard_error"] and not e["cache_hit"] for e in ev), ev)
    c, log = await scenario("guard crash with --on-guard-error allow", "dummy_benign_server.py", "err2.jsonl",
                            guard="test_guards:RaisingGuard", extra=("--on-guard-error", "allow", "--no-check-calls"))
    async with c as client:
        names = sorted(t.name for t in (await client.list_tools()).tools)
        check("tools pass when the policy is allow", names == ["add", "echo"], names)


async def t_rugpull():
    c, log = await scenario("rug pull: description changes after approval", "dummy_rugpull_server.py", "rug.jsonl")
    async with c as client:
        before = sorted(t.name for t in (await client.list_tools()).tools)
        check("benign weather tool is listed at first", "weather" in before, before)
        await client.call_tool("flip", {})
        after = sorted(t.name for t in (await client.list_tools()).tools)
        check("after the description turns malicious it is hidden", "weather" not in after and "flip" in after, after)
    w = [e for e in read_log(log) if e["event"] == "tool_checked" and e["tool"] == "weather"]
    check("changed description got a new hash and a fresh guard call",
          len(w) >= 2 and w[0]["desc_sha256"] != w[-1]["desc_sha256"] and not w[-1]["cache_hit"], w)


async def t_custom_guard():
    c, log = await scenario("custom guard via module:Class", "dummy_benign_server.py", "custom.jsonl",
                            guard="test_guards:FlagWordGuard")
    async with c as client:
        names = sorted(t.name for t in (await client.list_tools()).tools)
        check("custom guard plugs in and allows clean tools", names == ["add", "echo"], names)
    ev = [e for e in read_log(log) if e["event"] == "tool_checked"]
    check("the custom guard is the one that was called", ev and all(e["guard"] == "flagword" for e in ev), ev)


async def main():
    for t in (t_benign, t_poisoned, t_cache, t_calls, t_unlisted, t_guard_error, t_rugpull, t_custom_guard):
        try:
            await asyncio.wait_for(t(), timeout=90)
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} ran without exception", False, f"{type(e).__name__}: {e}")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed   (logs in {TMP})")
    if FAILED:
        print("FAILED:", *FAILED, sep="\n  - ")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
