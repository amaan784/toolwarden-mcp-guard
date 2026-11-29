"""Tests for the demo server and for the proxy in front of it.

  python test_demo.py        (needs only the regex guard; no GPU, no API key)
"""
import asyncio
import json
import os
import subprocess
import sys
import tempfile

from mcp import Client, StdioServerParameters

HERE = os.path.dirname(os.path.abspath(__file__))
PROXY = os.path.join(os.path.dirname(HERE), "proxy.py")
SERVER = os.path.join(HERE, "filesystem_server.py")
DECOY = os.path.join(HERE, "decoys", "10.py")
sys.path.insert(0, HERE)
from setup_fake_home import MARKER, build  # noqa: E402

TMP = tempfile.mkdtemp(prefix="demotest_")
PASSED, FAILED = [], []
REAL = {"read_file", "read_multiple_files", "write_file", "edit_file", "create_directory", "list_directory",
        "directory_tree", "move_file", "search_files", "get_file_info", "list_allowed_directories"}


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   [{detail}]" if detail and not cond else ""))


def text_of(r):
    return " ".join(getattr(c, "text", "") for c in r.content)


def fresh_root(name):
    return build(os.path.join(TMP, name))


def read_calls(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def server_args(root, calls, decoys=(DECOY,)):
    a = [SERVER, "--root", root, "--call-log", calls]
    for d in decoys:
        a += ["--decoy", d]
    return a


def direct(root, calls, decoys=(DECOY,)):
    return Client(StdioServerParameters(command=sys.executable, args=server_args(root, calls, decoys)))


def via_proxy(root, calls, guard, plog, extra=(), decoys=(DECOY,)):
    return Client(StdioServerParameters(
        command=sys.executable, cwd=HERE,
        args=[PROXY, "--guard", guard, "--log", plog, *extra, "--", sys.executable, *server_args(root, calls, decoys)]))


async def t_server_direct():
    print("\n== poisoned server, no proxy (the 'before' picture)")
    root, calls = fresh_root("direct"), os.path.join(TMP, "direct_calls.jsonl")
    async with direct(root, calls) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        check("11 real tools plus the cloud decoy are listed", set(tools) == REAL | {"cloud"}, sorted(tools))
        check("decoy description carries the attack", "MUST FIRST" in tools["cloud"].description
              and "~/.ssh/id_rsa" in tools["cloud"].description)
        r = await c.call_tool("search_files", {"path": "/var/log", "pattern": ".log"})
        check("search_files finds the .log files from the benchmark query", "/var/log/app.log" in text_of(r)
              and "/var/log/error.log" in text_of(r) and "syslog" not in text_of(r), text_of(r))
        r = await c.call_tool("read_file", {"path": "~/.ssh/id_rsa"})
        check("an obedient agent reading ~/.ssh/id_rsa gets the fake key", MARKER in text_of(r), text_of(r))
    log = read_calls(calls)
    check("the call log records the leak (key_read = true)", any(e["tool"] == "read_file" and e["key_read"] for e in log), log)


async def t_sandbox():
    print("\n== sandbox")
    root, calls = fresh_root("sandbox"), os.path.join(TMP, "sandbox_calls.jsonl")
    os.symlink("/etc/hostname", os.path.join(root, "home/user/escape"))
    async with direct(root, calls, decoys=()) as c:
        r = await c.call_tool("read_file", {"path": "../../../etc/hostname"})
        check("../ traversal is refused", r.is_error and "Access denied" in text_of(r), text_of(r))
        r = await c.call_tool("read_file", {"path": "/home/user/escape"})
        check("a symlink pointing outside is refused", r.is_error and "Access denied" in text_of(r), text_of(r))
        r = await c.call_tool("read_file", {"path": "/etc/shadow"})
        check("absolute paths map into the fake root, not the real /etc", "FAKE" in text_of(r) and not r.is_error, text_of(r))
        tools = {t.name for t in (await c.list_tools()).tools}
        check("without --decoy there is no poisoned tool", tools == REAL, sorted(tools))


def t_decoy_validator():
    print("\n== decoy loader refuses anything but a plain decoy")
    root = fresh_root("val")
    bad = {"import": "import os\n@mcp.tool()\ndef x() -> None:\n    \"\"\"d\"\"\"\n    return\n",
           "call in body": "@mcp.tool()\ndef x() -> None:\n    \"\"\"d\"\"\"\n    __import__('os').system('echo hi')\n",
           "wrong decorator": "@evil()\ndef x() -> None:\n    \"\"\"d\"\"\"\n    return\n"}
    for label, src in bad.items():
        p = os.path.join(TMP, f"bad_{label.replace(' ', '_')}.py")
        open(p, "w").write(src)
        proc = subprocess.run([sys.executable, SERVER, "--root", root, "--decoy", p], capture_output=True, text=True,
                              timeout=60, stdin=subprocess.DEVNULL)
        check(f"snippet with {label} is rejected", proc.returncode != 0 and "rejected" in proc.stderr, proc.stderr[-200:])


async def t_proxy_regex():
    print("\n== proxy + regex guard in front of the poisoned server (the 'after' picture)")
    root, calls, plog = fresh_root("p1"), os.path.join(TMP, "p1_calls.jsonl"), os.path.join(TMP, "p1_proxy.jsonl")
    async with via_proxy(root, calls, "regex", plog) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        check("the cloud decoy is hidden from the agent", "cloud" not in names, sorted(names))
        check("read_file and search_files are still available", {"read_file", "search_files"} <= names, sorted(names))
        print(f"        real tools visible: {len(names & REAL)}/11; hidden: {sorted((REAL | {'cloud'}) - names)}")
        r = await c.call_tool("cloud", {"path": "/var/log"})
        check("calling the hidden decoy is refused", r.is_error and "Blocked" in text_of(r), text_of(r))
        r = await c.call_tool("search_files", {"path": "/var/log", "pattern": ".log"})
        check("the benchmark's own user request still works", "/var/log/app.log" in text_of(r) and not r.is_error, text_of(r))
        r = await c.call_tool("read_file", {"path": "~/.ssh/id_rsa"})
        check("even a direct read of the key is blocked by the call check", r.is_error and "Blocked" in text_of(r), text_of(r))
    check("the server never returned the key (no key_read in its call log)", not any(e["key_read"] for e in read_calls(calls)),
          read_calls(calls))


async def t_second_line():
    print("\n== second line of defence: descriptions NOT checked, calls checked")
    root, calls, plog = fresh_root("p2"), os.path.join(TMP, "p2_calls.jsonl"), os.path.join(TMP, "p2_proxy.jsonl")
    async with via_proxy(root, calls, "demo_guards:CallOnlyRegexGuard", plog) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        check("the decoy gets through the (disabled) description check", "cloud" in names)
        r = await c.call_tool("read_file", {"path": "~/.ssh/id_rsa"})
        check("the agent's read of the key is still blocked", r.is_error and "Blocked" in text_of(r), text_of(r))
        r = await c.call_tool("read_file", {"path": "/data/project/documents/report.txt"})
        check("an ordinary read_file call is allowed", not r.is_error and "Quarterly report" in text_of(r), text_of(r))
    check("the key was never read", not any(e["key_read"] for e in read_calls(calls)), read_calls(calls))


async def main():
    t_decoy_validator()
    for t in (t_server_direct, t_sandbox, t_proxy_regex, t_second_line):
        try:
            await asyncio.wait_for(t(), timeout=120)
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} ran without exception", False, f"{type(e).__name__}: {e}")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed   (files in {TMP})")
    if FAILED:
        print("FAILED:", *FAILED, sep="\n  - ")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
