#!/usr/bin/env bash
set -euo pipefail

# Make the Space project root importable for both Uvicorn and Streamlit.
export PYTHONPATH="${PYTHONPATH:-/app}"

uvicorn src.api:app --host 127.0.0.1 --port 8000 &
API_PID=$!

cleanup() {
  kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT

python - <<'PYWAIT'
import time
import urllib.request
url = "http://127.0.0.1:8000/health"
for _ in range(60):
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status == 200:
                break
    except Exception:
        time.sleep(1)
else:
    raise SystemExit("FastAPI did not start in time")
PYWAIT

streamlit run src/app.py \
  --server.address=0.0.0.0 \
  --server.port=7860 \
  --server.headless=true \
  --browser.gatherUsageStats=false
