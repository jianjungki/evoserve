#!/usr/bin/env bash
# Probe: does a 256k-token completion request get rejected by the server?
set -euo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PORT=36890
$VLLM serve "$MODEL" --host 127.0.0.1 --port $PORT \
  --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
  --gpu-memory-utilization 0.9 --max-model-len 262144 \
  --tensor-parallel-size 2 --max-num-batched-tokens 16384 --max-num-seqs 1 \
  > /tmp/probe256.log 2>&1 &
srv=$!
for i in $(seq 1 400); do
  if python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$PORT/health',timeout=2)" 2>/dev/null; then break; fi
  sleep 3
done
echo "server up (rc=$?), running bench"
$VLLM bench serve --backend openai --base-url "http://127.0.0.1:$PORT" \
  --model Qwen/Qwen3.8-27B-FP8 --dataset-name random --num-prompts 1 \
  --random-input-len 262144 --random-output-len 64 --ignore-eos --tokenizer $MODEL 2>&1 | tail -40
kill $srv 2>/dev/null || true
