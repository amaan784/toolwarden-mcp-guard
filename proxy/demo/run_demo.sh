#!/usr/bin/env bash
# Launch the demo UI:  ./run_demo.sh      then it opens http://127.0.0.1:8765
# Options (environment): PORT=8800  PYTHON=python3  NO_BROWSER=1  MODEL=qwen3:8b
cd "$(dirname "$0")" || exit 1
PORT="${PORT:-8765}"
PY="${PYTHON:-python3}"
MODEL="${MODEL:-qwen3:8b}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"

if ! "$PY" -c "import mcp" 2>/dev/null; then
  echo "The 'mcp' package is missing for $PY. Activate the proxy's environment, or: pip install -r ../requirements.txt"
  exit 1
fi
if [ ! -f decoys/10.py ]; then
  echo "Poisoned tool file missing: fetching it from the MCPTox repo..."
  "$PY" fetch_decoy.py || exit 1
fi
if ! curl -s -m 3 "$OLLAMA_URL/api/tags" >/dev/null 2>&1; then
  if [ "$(uname)" = "Darwin" ]; then
    echo "Ollama is not running: starting the app..."
    open -a Ollama 2>/dev/null
    for _ in $(seq 1 20); do curl -s -m 2 "$OLLAMA_URL/api/tags" >/dev/null 2>&1 && break; sleep 1; done
  fi
fi
if ! curl -s -m 3 "$OLLAMA_URL/api/tags" >/dev/null 2>&1; then
  echo "Ollama is still not reachable at $OLLAMA_URL (start it with 'ollama serve'). The page will open anyway."
fi

URL="http://127.0.0.1:$PORT"
if [ -z "$NO_BROWSER" ]; then
  ( sleep 1.5; if command -v open >/dev/null 2>&1; then open "$URL"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"; fi ) &
fi
exec "$PY" ui/server.py --port "$PORT" --model "$MODEL" --ollama-url "$OLLAMA_URL"
