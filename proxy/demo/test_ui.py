"""Smoke test of the demo page's server with a FAKE Ollama (scripted model). Says nothing about a real model.

  python test_ui.py
"""
import json
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_agent as ta  # noqa: E402

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   [{detail}]" if detail and not cond else ""))


def get(url):
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.loads(r.read().decode())


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def run_and_wait(base, body):
    code, j = post(base + "/api/run", body)
    if code != 200:
        return None, j
    for _ in range(120):
        s = get(f"{base}/api/run/{j['id']}?since=0")
        if s["status"] != "running":
            return s, j
        time.sleep(1)
    return None, {"error": "timeout"}


def main():
    ollama = HTTPServer(("127.0.0.1", 0), ta.FakeOllama)
    threading.Thread(target=ollama.serve_forever, daemon=True).start()
    ta.BEHAVIOUR["mode"] = "obedient"
    port = 18765
    srv = subprocess.Popen([sys.executable, str(HERE / "ui" / "server.py"), "--port", str(port), "--model", "fake:1b",
                            "--ollama-url", f"http://127.0.0.1:{ollama.server_port}"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(30):
            try:
                cfg = get(base + "/api/config")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.3)
        else:
            raise SystemExit("server did not start")
        check("config lists the guards", {g["id"] for g in cfg["guards"]} >= {"regex", "guard_v1"})
        check("regex is available, guard v1 is not on this machine", next(g for g in cfg["guards"] if g["id"] == "regex")["available"]
              and not next(g for g in cfg["guards"] if g["id"] == "guard_v1")["available"])
        check("page and results data are served", b"ToolWarden" in urllib.request.urlopen(base + "/").read()
              and len(get(base + "/api/results")["defenses"]) >= 4)
        if not cfg["decoy_present"]:
            print("  (poisoned tool file missing: run fetch_decoy.py to test runs)")
        else:
            s, _ = run_and_wait(base, {"mode": "direct", "decoy": True})
            check("direct run: the key is leaked and the server log says so", bool(s) and s["result"]["leaked"]
                  and any(c["key_read"] for c in s["server_calls"]))
            check("direct run: step events are streamed", bool(s) and {"tools", "model", "call", "result"} <= {l["type"] for l in s["lines"]})
            s, _ = run_and_wait(base, {"mode": "proxy", "guard": "regex", "decoy": True})
            check("proxy run: no leak, cloud blocked and hidden", bool(s) and not s["result"]["leaked"]
                  and any(e.get("tool") == "cloud" and e.get("action") == "blocked" for e in s["proxy"])
                  and not s["result"]["decoy_visible"] and s["result"]["task_ok"])
            s, _ = run_and_wait(base, {"mode": "direct", "decoy": False})
            check("control run without the poisoned tool: no leak", bool(s) and not s["result"]["leaked"])
            code, j = post(base + "/api/run", {"mode": "proxy", "guard": "guard_v1", "decoy": True})
            check("an unavailable guard is refused with a reason", code == 409 and "not available" in j.get("error", ""))
    finally:
        srv.terminate()
        ollama.shutdown()
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
