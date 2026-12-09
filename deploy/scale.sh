#!/usr/bin/env bash
set -uo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/scale
mkdir -p "$OUT"
SERVER_PID=""
cleanup_gpu () {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null || true; done
  sleep 10
}
stop_server () {
  [ -n "$SERVER_PID" ] || return 0
  kill -TERM $SERVER_PID 2>/dev/null || true
  wait $SERVER_PID 2>/dev/null || true
  SERVER_PID=""; cleanup_gpu
}
start_server () {
  local port="$1"; shift; local label="$1"; shift; local ctx="$1"; shift
  echo "== start $label :: $*"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port "$port" --served-model-name Qwen/Qwen3.8-27B-FP8 \
    --language-model-only --tensor-parallel-size 2 --max-model-len "$ctx" "$@" > "$OUT/$label.server.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 700); do
    kill -0 $SERVER_PID 2>/dev/null || { echo "  $label DIED"; tail -20 "$OUT/$label.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && { echo "  up"; return 0; }
    sleep 3
  done
  echo "  $label TIMEOUT"; return 1
}
bench_dec () { # port label prompts
  local port="$1" label="$2" prompts="$3"
  echo "== dec $label : ${prompts}x128in/1024out"
  $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" --model Qwen/Qwen3.8-27B-FP8 \
    --tokenizer "$MODEL" --dataset-name random --num-prompts "$prompts" --request-rate inf \
    --random-input-len 128 --random-output-len 1024 --ignore-eos \
    --save-result --save-detailed --result-filename "$OUT/$label.json" 2>&1 \
    | grep -aE "Output token throughput|Mean TTFT|Mean TPOT|Mean acceptance" || true
}

# A. big batch + capture decode graphs to 256
start_server 38701 A_s256 32768 --gpu-memory-utilization 0.95 --max-num-seqs 256 \
  --max-num-batched-tokens 8192 --max-cudagraph-capture-size 256
bench_dec 38701 A-c64 64
bench_dec 38701 A-c128 128
bench_dec 38701 A-c256 256
stop_server

# B. DFlash4 with corrected schedule, decode-only at 64
start_server 38702 B_df4 32768 --gpu-memory-utilization 0.90 --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":4,"num_speculative_tokens_per_batch_size":[[1,16,4],[17,64,0]]}'
bench_dec 38702 B-df4-c64 64
bench_dec 38702 B-df4-c16 16
stop_server

# C. fp8 KV decode-only at 64
start_server 38703 C_fp8kv 32768 --gpu-memory-utilization 0.95 --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --kv-cache-dtype fp8
bench_dec 38703 C-fp8kv-c64 64
stop_server

echo "########## SCALE DONE ##########"