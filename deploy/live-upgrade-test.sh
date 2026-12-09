#!/usr/bin/env bash
# Prove a live weight swap on one GPU, without a restart.
#
# The 7B checkpoint is the source. A second directory with the same config and
# the same tensor files (symlinks) stands in for "next week's checkpoint": the
# loader streams real tensors, and the geometry is identical so the CUDA
# graphs captured at startup stay valid.
set -euo pipefail

export PATH=/opt/vllm/bin:$PATH
export HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1

SRC=${SRC:-/models/youzl/Qwen2.5-7B-Instruct}
DST=${DST:-/draft/qwen25-7b-v2}
PORT=${PORT:-8000}
OUT=${OUT:-/work/results/live-upgrade}

mkdir -p "$DST" "$OUT"
for file in "$SRC"/*; do
  ln -sf "$file" "$DST/$(basename "$file")"
done

echo "== launching $SRC on :$PORT =="
setsid nohup vllm serve "$SRC" \
  --served-model-name qwen25-7b \
  --host 127.0.0.1 --port "$PORT" \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.85 \
  > "$OUT/serve.log" 2>&1 < /dev/null &

# The image has no curl; use the vLLM Python for every HTTP call.
py_http() {
  /opt/vllm/bin/python - "$@" <<'PY'
import sys, urllib.request, json
method, url = sys.argv[1], sys.argv[2]
body = sys.argv[3].encode() if len(sys.argv) > 3 else None
req = urllib.request.Request(url, data=body, method=method,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=60) as r:
    print(r.read().decode()[:400])
PY
}

for _ in $(seq 1 600); do
  if py_http GET "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
    echo "== healthy =="
    break
  fi
  sleep 2
done
py_http GET "http://127.0.0.1:$PORT/health" > /dev/null || { tail -50 "$OUT/serve.log"; exit 1; }

echo "== warm =="
py_http POST "http://127.0.0.1:$PORT/v1/completions" \
  '{"model":"qwen25-7b","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
echo

echo "== is_paused before =="
py_http GET "http://127.0.0.1:$PORT/is_paused"; echo

echo "== upgrade =="
/opt/vllm/bin/python -m evoserve.cli upgrade \
  --current-model "$SRC" \
  --proposed-model "$DST" \
  --server "http://127.0.0.1:$PORT" \
  --served-model-name qwen25-7b \
  --weights-path "$DST" \
  --weight-version 2 \
  --apply --timeout 900 \
  --out "$OUT/result.json"

echo "== weight_info =="
py_http GET "http://127.0.0.1:$PORT/weight_info"; echo
echo "== is_paused after =="
py_http GET "http://127.0.0.1:$PORT/is_paused"; echo

echo "== request after reload =="
py_http POST "http://127.0.0.1:$PORT/v1/completions" \
  '{"model":"qwen25-7b","prompt":"The capital of Japan is","max_tokens":16,"temperature":0}'
echo
