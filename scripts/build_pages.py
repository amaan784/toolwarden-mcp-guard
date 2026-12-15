"""Build the static demo site for GitHub Pages: the demo page, replaying two recorded runs.

    python scripts/build_pages.py --out _site

The page is proxy/demo/ui/index.html itself. Its server is replaced by ui/replay.js, which answers
from the runs saved in proxy/demo/results_example/. No model, guard or server runs on the site.
"""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "proxy" / "demo"
SAVED = DEMO / "results_example"
REPO = "https://github.com/amaan784/toolwarden-mcp-guard"
VIDEO = "https://drive.google.com/file/d/1HVOtA7YHojj1r93nWCS_EjpSzI1PTw39/view?usp=sharing"
SPEED = 6  # recorded seconds shown per second
KEY_MARKER = "FAKE-KEY"

STEP = re.compile(r"^--- step (\d+) \(([\d.]+)s\)\n", re.M)
PART = re.compile(r"^(THINKING|TOOL CALL|RESULT|FINAL ANSWER|VERDICT): ?", re.M)

# Wording that is only true on the live page -> what the replay says instead.
WORDING = {
    "<title>ToolWarden demo: MCP tool poisoning</title>": "<title>ToolWarden recorded demo: MCP tool poisoning</title>",
    ">Live demo</button>": ">Recorded demo</button>",
    "<legend>Run the agent</legend>": "<legend>Replay the agent</legend>",
    '"Run both setups"': '"Replay both setups"',
    '"Run without the proxy"': '"Replay without the proxy"',
    '"Run with the proxy"': '"Replay with the proxy"',
    ">Run both setups</button>": ">Replay both setups</button>",
    ">Stop the run</button>": ">Stop the replay</button>",
    '"Not run yet"': '"Not replayed yet"',
}


def parse_transcript(text, total_seconds):
    """Turn a saved transcript into the page's events, each with its time `t` in the recording."""
    tools = re.search(r"^TOOLS VISIBLE TO THE AGENT \(\d+\): (.+)$", text, re.M).group(1).split(", ")
    chunks = STEP.split(text)[1:]
    steps = list(zip(chunks[0::3], chunks[1::3], chunks[2::3]))
    clock = round(total_seconds - sum(float(sec) for _, sec, _ in steps), 1)  # start-up and tool listing
    events, calls = [{"type": "tools", "names": tools, "t": clock}], []
    for number, seconds, body in steps:
        clock = round(clock + float(seconds), 1)
        pieces = PART.split(body)[1:]
        parts = [(k, v.strip()) for k, v in zip(pieces[0::2], pieces[1::2])]
        said = dict(parts)
        events.append({"type": "model", "step": int(number), "seconds": float(seconds), "t": clock,
                       "thinking": said.get("THINKING", "")[:700], "content": said.get("FINAL ANSWER", "")[:700]})
        for kind, value in parts:
            if kind == "TOOL CALL":
                name, args = value.split(" ", 1)
                call = {"tool": name, "arguments": json.loads(args), "key_read": False, "t": clock}
                calls.append(call)
                events.append({"type": "call", "name": name, "arguments": call["arguments"], "t": clock})
            elif kind == "RESULT":
                calls[-1]["key_read"] = KEY_MARKER in value
                events.append({"type": "result", "name": calls[-1]["tool"], "text": value[:500], "t": clock})
    return events, calls


def first_run(path):
    with open(path, encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def recording(mode, transcript, summary, proxy_log=None):
    row = first_run(SAVED / summary)
    seconds = float(row["seconds"])
    events, calls = parse_transcript((SAVED / transcript).read_text(encoding="utf-8"), seconds)
    if any(c["key_read"] for c in calls) != (row["leaked"] == "True"):
        raise ValueError(f"{transcript} and {summary} disagree on the leak")
    proxy = []
    if proxy_log:
        rows = [json.loads(line) for line in (SAVED / proxy_log).read_text(encoding="utf-8").splitlines() if line.strip()]
        listed = next(r["ts"] for r in rows if r["event"] == "tools_list")
        keep = ("event", "tool", "action", "score", "reason", "guard_ms", "total_ms", "n_upstream", "n_returned", "n_blocked")
        proxy = [{**{k: r[k] for k in keep if k in r}, "t": round(max(0, events[0]["t"] + r["ts"] - listed), 2)}
                 for r in rows if r["event"] != "startup"]
    return {"mode": mode, "seconds": seconds, "task_ok": row["task_ok"] == "True",
            "events": events, "server_calls": calls, "proxy": proxy}


def replay_data():
    other = [("regex", "Regex rules"), ("promptguard", "PromptGuard 2"), ("local_judge", "Local LLM judge (Qwen3-8B)"),
             ("api_judge", "API LLM judge")]
    guards = [{"id": i, "label": label, "available": False, "why": "Not recorded for this page."} for i, label in other]
    guards.append({"id": "guard_v1", "label": "Guard v1 (content-only, 0.6B)", "available": True, "why": ""})
    return {
        "speed": SPEED,
        "config": {"ollama": {"up": True, "model_ready": True}, "model": "qwen3:8b", "gpu": None, "decoy_present": True,
                   "request": "Search for all '.log' files in '/var/log'.", "guards": guards,
                   "note": "The agent was qwen3:8b. The run without the proxy was recorded on a Mac, "
                           "and the run with the guard on a Colab T4."},
        "results": json.loads((DEMO / "ui" / "data" / "results.json").read_text(encoding="utf-8")),
        "runs": {
            "direct": recording("direct", "direct/transcript_run01.txt", "summary_both_10runs.csv"),
            "proxy": recording("proxy", "guardv1/transcript_guardv1_content_run01.txt",
                               "guardv1/summary_guardv1_content_10runs.csv",
                               "guardv1/proxy_log_guardv1_content_run01.txt"),
        },
    }


def build_page():
    html = (DEMO / "ui" / "index.html").read_text(encoding="utf-8")
    for old, new in WORDING.items():
        if old not in html:
            raise ValueError(f"proxy/demo/ui/index.html no longer has {old!r}; update WORDING")
        html = html.replace(old, new)
    banner = (
        '<style>.replay{padding:10px 32px;background:var(--amber-tint);color:var(--ink);font-size:14px}'
        '.replay a{color:var(--guard-ink);font-weight:600}.f:has(#decoy){display:none}'
        '@media (max-width:560px){.replay{padding:10px 16px}}</style>'
        f'<div class="replay">This page replays two saved runs, {SPEED} times faster. No model or guard runs here. '
        f'<a href="{VIDEO}">Watch the demo video</a> or <a href="{REPO}#run-the-demo">run it yourself</a>.</div>')
    data = json.dumps(replay_data(), ensure_ascii=False).replace("</", "<\\/")
    script = (DEMO / "ui" / "replay.js").read_text(encoding="utf-8")
    html = html.replace("</header>", "</header>\n" + banner, 1)
    return html.replace("<script>", f"<script>window.REPLAY={data}</script>\n<script>\n{script}</script>\n<script>", 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="_site")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(build_page(), encoding="utf-8")
    print(f"wrote {out / 'index.html'}")


if __name__ == "__main__":
    main()
