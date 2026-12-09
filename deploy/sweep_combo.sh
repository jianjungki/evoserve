#!/usr/bin/env bash
# Round 3: combine the two independent wins and find the concurrency knee.
#
#   A. bf16 KV, 32 concurrent 4k requests  -> where does seq scaling stop?
#   B. fp8 KV + DFlash2 draft=4, 16 concurrent -> best interactive profile
#   C. fp8 KV, two 128k requests at once    -> deep-context concurrency proof
#
# Runs in a pod with both /models and /draft (evoserve-dflash).
set -euo pipefail
export PATH=/opt/vllm/bin:$PATH
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/combo
mkdir -p "$OUT"

cleanup_gpu () {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    kill -9 "$p" 2>/dev/null || true
  done
  sleep 12
}

start_server () { # port label ctx extra...
  local port="$1"; shift
  local label="$1"; shift
  local ctx="$1"; shift
  echo "== start $label (ctx=$ctx)"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port "$port" \
    --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
    --gpu-memory-utilization 0.90 --max-model-len "$ctx" \
    --tensor-parallel-size 2 --max-num-batched-tokens 32768 \
    "$@" > "$OUT/$label.server.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 500); do
    kill -0 $pid 2>/dev/null || { echo "$label DIED"; tail -20 "$OUT/$label.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && break
    sleep 3
  done
  grep -aE "GPU KV cache size" "$OUT/$label.server.log" | tail -1
}

bench () { # port label prompts in out
  local port="$1" label="$2" prompts="$3" input="$4" output="$5"
  echo "== bench $label : ${prompts}x${input}in/${output}out"
  $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" \
    --model Qwen/Qwen3.8-27B-FP8 --tokenizer "$MODEL" \
    --dataset-name random --num-prompts "$prompts" --request-rate inf \
    --random-input-len "$input" --random-output-len "$output" \
    --ignore-eos --save-result --save-detailed \
    --result-filename "$OUT/$label.json" 2>&1 \
    | grep -aE "Output token throughput|Mean TTFT|Mean TPOT|Mean acceptance" || true
}

# A: does throughput keep scaling from 16 to 32 concurrent?
start_server 38201 seqs32 32768 --max-num-seqs 32
bench 38201 seqs32-4k-32p 32 512 512
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

# B: fp8 KV + DFlash2 draft=4, 16 concurrent (the campaign's headline shape)
start_server 38202 combo 32768 --max-num-seqs 16 --kv-cache-dtype fp8 \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":4}'
bench 38202 combo-fp8kv-dflash4-16p 16 512 512
bench 38202 combo-fp8kv-dflash4-32p 32 512 512
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

# C: fp8 KV, two 128k requests in flight at once
start_server 38203 deep 262144 --max-num-seqs 4 --kv-cache-dtype fp8
bench 38203 fp8kv-2x128k 2 131072 128
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

echo "== combo done"
ls -l "$OUT"
