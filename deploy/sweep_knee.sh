#!/usr/bin/env bash
# Round 4: separate the fp8-KV effect from the DFlash effect and find the
# concurrency knee that round 3 exposed (606 tok/s at 32 in flight, still up).
#
#   A. bf16 KV, 64 concurrent        -> does seq scaling keep going?
#   B. fp8 KV, 16 and 32 concurrent  -> isolate KV dtype from speculation
#   C. fp8 KV + DFlash4, 8 concurrent -> confirm spec wins only when latency-bound
set -euo pipefail
export PATH=/opt/vllm/bin:$PATH
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/knee
mkdir -p "$OUT"

cleanup_gpu () {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    kill -9 "$p" 2>/dev/null || true
  done
  sleep 12
}

start_server () { # port label seqs extra...
  local port="$1"; shift
  local label="$1"; shift
  local seqs="$1"; shift
  echo "== start $label (seqs=$seqs)"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port "$port" \
    --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
    --gpu-memory-utilization 0.90 --max-model-len 32768 \
    --tensor-parallel-size 2 --max-num-batched-tokens 32768 \
    --max-num-seqs "$seqs" "$@" > "$OUT/$label.server.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 500); do
    kill -0 $pid 2>/dev/null || { echo "$label DIED"; tail -20 "$OUT/$label.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && break
    sleep 3
  done
  grep -aE "GPU KV cache size" "$OUT/$label.server.log" | tail -1
}

bench () { # port label prompts
  local port="$1" label="$2" prompts="$3"
  echo "== bench $label : ${prompts}x512in/512out"
  $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" \
    --model Qwen/Qwen3.8-27B-FP8 --tokenizer "$MODEL" \
    --dataset-name random --num-prompts "$prompts" --request-rate inf \
    --random-input-len 512 --random-output-len 512 \
    --ignore-eos --save-result --save-detailed \
    --result-filename "$OUT/$label.json" 2>&1 \
    | grep -aE "Output token throughput|Mean TTFT|Mean TPOT" || true
}

start_server 38301 seqs64 64
bench 38301 bf16-64p 64
bench 38301 bf16-128p 128
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

start_server 38302 fp8kv 32 --kv-cache-dtype fp8
bench 38302 fp8kv-16p 16
bench 38302 fp8kv-32p 32
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

start_server 38303 fp8kv-dflash4 8 --kv-cache-dtype fp8 \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":4}'
bench 38303 fp8kv-dflash4-8p 8
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

echo "== knee done"
ls -l "$OUT"
