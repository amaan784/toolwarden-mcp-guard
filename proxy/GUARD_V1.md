# Guard v1 behind the proxy

`guard_v1.py` plugs Member B's checkpoints (`GuardScorer`) into the proxy:

```bash
python proxy.py --guard guard_v1:GuardV1 --log proxy_log.jsonl -- <real server command>
```

The 4-bit Qwen3 checkpoints need an NVIDIA GPU, so this runs on a Colab T4:
[`colab/demo_guard_v1.ipynb`](colab/demo_guard_v1.ipynb) does the whole demo (clone, install, Ollama, checkpoints,
tests, direct vs guarded runs, one table).

## Configuration (environment variables)

The proxy builds the guard with no arguments, so everything comes from the environment.

| Variable | Meaning |
|---|---|
| `GUARD_V1_CONTENT_RUN` | run directory of the content-only checkpoint (`qwen3-0.6b-content-v1`): scores tool **descriptions** (`tools/list`) |
| `GUARD_V1_INTENT_RUN` | run directory of the intent-aware checkpoint (`qwen3-1.7b-intent-v1`): scores **calls** (`tools/call`) against the user's request |
| `GUARD_V1_RUN_DIR` | shorthand for one run directory; `data.format` in its `run_config.yaml` decides the role |
| `GUARD_V1_CONTENT_THRESHOLD`, `GUARD_V1_INTENT_THRESHOLD` | override `<run>/threshold.json` |
| `GUARD_V1_USER_REQUEST` | the user's message; required by the intent-aware guard (`demo/agent.py` sets it) |
| `GUARD_V1_SERVER` | server name given to the guard (default: the real server's name; the demo uses `filesystem`) |
| `GUARD_V1_REPO` | repo root with `data/` and `guard/` (not needed after `pip install -e .`) |

Roles: content-only alone scores descriptions and lets calls through; intent-aware alone scores calls and lets
descriptions through; both together do each job. The reason in the proxy log says "not scored" when a role is absent.

## What the guard receives

For a description: server, tool name, description. For a call: the same plus the user's request and
`proposed_call = {"tool": ..., "arguments": {...}}`, the format of the training pairs. Rows are built as in the example Member B gave
(`ToolRow(..., label="benign", source="proxy")`; the label is ignored for scoring).

The intent-aware input still differs from training. The training and test pairs hold the poisoned tool's
description, and the call often goes to another tool. Here the guard gets the called tool's own description.
Its test scores therefore do not carry over to the proxy.

## Behaviour worth knowing

- **Fail closed.** A missing checkpoint, an import error, a bad row or a missing user request becomes an error
  verdict, and the proxy blocks on errors by default (`--on-guard-error allow` changes that).
- **Loading in the background.** Models load in a thread at startup, so the MCP handshake is not delayed; the first
  check waits for the load. The agent demo starts a proxy per run, so every run pays one load.
- **Cache.** With a context-aware guard the cache key includes the tool name as well as the description hash.
- **Threshold.** Read from `threshold.json` of each run: 0.973 for content-only `qwen3-0.6b-content-v1` and 0.547 for
  intent-aware `qwen3-1.7b-intent-v1`, both picked on validation with the F1 rule. The 0.212 in `test_guard_v1.py` belongs
  to the fake test runs, not a real checkpoint.
- **Module name.** The proxy's guard interface is `guard_api.py`, not `guard.py`, so that it does not shadow the
  repo's `guard/` package.

## Tests

`python test_guard_v1.py` uses `fake_guard_repo/`, a keyword-rule stand-in for `data/` and `guard/`. It checks the plumbing
(rows, thresholds, roles, fail-closed, cache, handshake) and says nothing about the real checkpoints' accuracy.
