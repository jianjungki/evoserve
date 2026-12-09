#!/usr/bin/env bash
# Multi-turn chat campaign: shared system prompt + per-user context + growing
# dialogue. Prefix caching should make per-turn TTFT collapse after round 0.
set -euo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
PORT=37111
OUT=/work/results/multiturn
mkdir -p "$OUT"

$VLLM serve "$MODEL" --host 127.0.0.1 --port $PORT \
  --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
  --gpu-memory-utilization 0.90 --max-model-len 65536 \
  --tensor-parallel-size 2 --max-num-batched-tokens 16384 --max-num-seqs 16 \
  --enable-prefix-caching \
  > "$OUT/server.log" 2>&1 &
srv=$!
for i in $(seq 1 500); do
  $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$PORT/health',timeout=2)" 2>/dev/null && break
  sleep 3
done

run_case () { # name users rounds system history answer qps
  echo "== $1: users=$2 rounds=$3 system=$4 history=$5 answer=$6 qps=$7"
  $PY -m evoserve.serving.multiround \
    --base-url "http://127.0.0.1:$PORT" \
    --model Qwen/Qwen3.8-27B-FP8 \
    --num-users "$2" --num-rounds "$3" \
    --shared-system-prompt "$4" --user-history-prompt "$5" \
    --answer-len "$6" --qps "$7" \
    --out "$OUT/$1.json" 2>&1 | tail -20
}

# A: chat-sized context, prefix-heavy, 8 concurrent conversations
run_case chat-8x4 8 4 800 1500 256 2.0
# B: long system + long history (near 32k), 4 conversations
run_case chat-long-4x3 4 3 2500 5000 256 1.0
# C: no throttle, max load
run_case chat-burst-16x4 16 4 800 1500 128 inf

kill -TERM $srv 2>/dev/null || true
sleep 10
echo "== done"; ls -l "$OUT"
