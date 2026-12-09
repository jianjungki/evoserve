#!/usr/bin/env bash
# Continuous adoption: a trainer drops checkpoint 101 while the server keeps
# serving. The watcher must reload it and prove the engine still generates.
set -euo pipefail

export PATH=/opt/vllm/bin:$PATH
export HF_HUB_OFFLINE=1

ROOT=/work/ckpts
SERVER=http://127.0.0.1:8000
MODEL=qwen25-7b
OUT=/work/results/live-upgrade

py_http() {
  /opt/vllm/bin/python - "$@" <<'PY'
import sys, urllib.request, json
method, url = sys.argv[1], sys.argv[2]
body = sys.argv[3].encode() if len(sys.argv) > 3 else None
req = urllib.request.Request(url, data=body, method=method,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=600) as r:
    print(r.read().decode()[:300])
PY
}

echo "== watcher starts with step-0100 live =="
setsid nohup /opt/vllm/bin/python -m evoserve.cli watch \
  --checkpoints "$ROOT" \
  --current-model "$ROOT/step-0100" \
  --server "$SERVER" \
  --served-model-name "$MODEL" \
  --poll 5 --settle-polls 1 --max-polls 40 \
  --out "$OUT/watch.json" \
  > "$OUT/watch.log" 2>&1 < /dev/null &
WATCHER=$!

sleep 8

echo "== trainer publishes step-0101 =="
rm -rf "$ROOT/step-0101"
mkdir -p "$ROOT/step-0101"
for file in "$ROOT/step-0100"/*; do
  target=$(readlink -f "$file")
  ln -sf "$target" "$ROOT/step-0101/$(basename "$file")"
done
echo done > "$ROOT/step-0101/.ready"

wait $WATCHER || true

echo "== watcher log =="
cat "$OUT/watch.json"
echo
echo "== still serving =="
py_http POST "$SERVER/v1/completions" \
  '{"model":"qwen25-7b","prompt":"The capital of Italy is","max_tokens":12,"temperature":0}'
echo
echo "== process count (must still be 1 engine) =="
ls /proc | grep -E '^[0-9]+$' | while read p; do
  c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null || true)
  case "$c" in *"vllm serve"*) echo "PID $p";; esac
done
