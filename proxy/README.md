# proxy/: MCP proxy demo (owner: Member C, Ian)git status

## Guard interface the proxy can call (provided by Member B)

```python
from data.schema import ToolRow
from guard.predict import GuardScorer

scorer = GuardScorer("/content/drive/MyDrive/toolwarden/checkpoints/<run_name>")
row = ToolRow(id="live-1", server="filesystem", tool_name="read_file",
              description=tool_description, label="benign",  # label is ignored for scoring
              user_request=user_message, proposed_call={"name": ..., "arguments": ...},
              source="proxy")
p_malicious = scorer.score_one(row)
blocked = p_malicious >= THRESHOLD  # final threshold from Member B on Dec 3
```

The run directory says which input format the guard expects (`data.format` in
`run_config.yaml`): content-only needs server, tool name and description;
intent-aware also needs `user_request` and `proposed_call`.
Checkpoints: content-only guard by Nov 22, intent-aware guard by Nov 29.


---

# Guard proxy for MCP

```
Agent (MCP client)  <--stdio-->  guard proxy  <--stdio-->  real MCP server (subprocess)
```

The proxy sits between an agent and an MCP server and lets a **guard** (a detector) decide what the
agent gets to see and do.

| Message | What the proxy does |
|---|---|
| `tools/list` | fetches the real server's tools, sends every **description** to the guard, returns only the allowed tools. Blocked tools are hidden. |
| `tools/call` | forwards calls only to tools approved in the server's latest tool list and refuses the rest; sends the call itself (`tool call <name> with arguments: {...}`) to the guard; returns the real result. A name that is not in that list triggers a fresh check first, so the agent cannot skip it by guessing a name. |
| everything else | resources and prompts are forwarded unchecked if the real server has them. |

Also: verdicts are **cached by SHA-256 of the description**, plus the tool name for context-aware guards such as guard v1 (a changed description, i.e. a rug pull, gets
a new hash and is re-checked; guard failures are never cached), every decision is written to a **JSONL
log** with reason, score, cache hit and timings, and a guard crash **fails closed** (tool blocked) unless
you pass `--on-guard-error allow`.

## Setup
The MCP Python SDK (v2) needs **Python 3.10 or newer**.
```bash
python3.11 -m venv .venv-proxy
source .venv-proxy/bin/activate
pip install -r requirements.txt
```
To use the real baselines as guards (not just `regex`), the environment also needs the baselines'
dependencies (`pip install -r ../baselines/requirements.txt`). The proxy finds them in `../baselines`
(override with `--baselines-dir`).

## Run
```bash
python proxy.py --guard regex --log proxy_log.jsonl -- python dummy_poisoned_server.py
```
Everything after `--` is the command that starts the real server. `--guard` is one of
`regex | promptguard | local_judge | api_judge | allow | my_module:MyGuard`.
Other flags: `--no-check-calls`, `--on-guard-error block|allow`, `--upstream-mode legacy|auto`.

To put it in front of a server in an MCP client's config, replace the server's command by the proxy:
```json
{"mcpServers": {"guarded": {"command": "python", "args": [
  "proxy.py", "--guard", "regex", "--log", "proxy_log.jsonl", "--", "python", "real_server.py"]}}}
```
The real server can use a different Python or SDK version than the proxy: give its own interpreter after
`--` (e.g. `-- /path/to/old-env/bin/python server.py`). Servers written for MCP 1.x
(`from mcp.server.fastmcp import FastMCP`) do **not** run in a 2.x environment, so run them from a
`pip install "mcp<2"` environment this way. The proxy was tested in front of both.

## Plug in guard v1
Any class with a `check(text, kind)` method returning a `Verdict` works (see `guard_api.py`, `test_guards.py`):
```python
from guard_api import Guard, Verdict
class GuardV1(Guard):
    name = "guard_v1"
    def check(self, text, kind="description"):      # kind: "description" or "call"
        score = ...                                   # your detector
        return Verdict(score >= 0.5, score, "why", self.name)
```
Then `--guard guard_v1_module:GuardV1` (instantiated with no arguments, module found in the current directory).
Note that `kind="call"` texts look like `tool call read_file with arguments: {"path": "..."}`; a guard
trained only on descriptions may behave differently on them. Use `--no-check-calls` to disable.

## Log
`proxy_log.jsonl`, one JSON object per line:
- `tool_checked`: `tool, desc_sha256, action (allowed|blocked), malicious, score, reason, guard, guard_error, cache_hit, guard_ms`
- `tools_list`: `n_upstream, n_returned, n_blocked, total_ms`
- `tools_call`: `tool, action, reason, guard_ms, total_ms, upstream_error`
- `startup`: configuration

`guard_ms` and `total_ms` can feed the latency harness (cache hit = 0 ms of guard time).

## Tests
```bash
python test_proxy.py        # 26 checks, needs only the regex guard (no GPU, no API key)
```
Covers passthrough, hiding/blocking a poisoned tool, cache hits, call-argument checking, unlisted-tool
calls, fail-closed on guard crash, rug pull (changed description), custom guards.

## Limits
- Only tool **descriptions** and call text are checked. Parameter/schema descriptions, tool results,
  resources and prompts are not. The real server's `instructions` text is not forwarded at all.
- Stdio transport only (no HTTP/SSE).
- A rug pull is only caught when the agent lists tools again; the proxy does not push list-changed events.
- Tested here with the `regex` guard and dummy servers only. PromptGuard 2 and the two judges go through
  the same adapter as in `run_baselines.py` but were not run behind the proxy in this environment.
- Tested on Python 3.13 with `mcp` 2.3.0; the 1.x compatibility check used `mcp` 1.30 for the upstream server.
- The regex guard also flags legitimate calls that mention sensitive paths (for example reading `.env`).
