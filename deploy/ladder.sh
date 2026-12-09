#!/usr/bin/env bash
# Context ladder: 4k -> 256k on TP2, one server per context length.
set -euo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/ctx-ladder
mkdir -p "$OUT"

run () { # ctx input prompts out_len seqs batched name
  local ctx="$1" input="$2" prompts="$3" olen="$4" seqs="$5" batched="$6" name="$7"
  local port=$((37000 + RANDOM % 900))
  echo "== $name : ctx=$ctx ${prompts}x${input}in/${olen}out seqs=$seqs"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port $port \
    --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
    --gpu-memory-utilization 0.90 --max-model-len "$ctx" \
    --tensor-parallel-size 2 --max-num-batched-tokens "$batched" --max-num-seqs "$seqs" \
    > "$OUT/$name.server.log" 2>&1 &
  local srv=$!
  for i in $(seq 1 500); do
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && break
    sleep 3
  done
  $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" \
    --model Qwen/Qwen3.8-27B-FP8 --tokenizer "$MODEL" \
    --dataset-name random --num-prompts "$prompts" \
    --random-input-len "$input" --random-output-len "$olen" \
    --ignore-eos --save-result --save-detailed \
    --result-filename "$OUT/$name.json" 2>&1 | tail -22
  kill -TERM $srv 2>/dev/null || true
  sleep 12
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p 2>/dev/null || true; done
  sleep 15
}

run 16384 512    16 64  8 4096  a-4k-s8
run 16384 512    16 512 8 4096  a2-4k-512out-s8
run 32768 8192   1  64  1 16384 b-8k
run 32768 32768  1  64  1 16384 b-32k
run 262144 131072 1 64  1 16384 b-128k
run 262144 261120 1 64  1 16384 b-256k
echo "== done"
ls -l "$OUT"
