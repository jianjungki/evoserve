#!/usr/bin/env bash
set -uo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/final
mkdir -p "$OUT"
SERVER_PID=""
cleanup_gpu () {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null || true; done
  sleep 10
}
stop_server () {
  [ -n "$SERVER_PID" ] || return 0
  kill -TERM $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true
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
bench_dec () {
  local port="$1" label="$2" prompts="$3"
  echo "== dec $label : ${prompts}x128in/1024out"
  $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" --model Qwen/Qwen3.8-27B-FP8 \
    --tokenizer "$MODEL" --dataset-name random --num-prompts "$prompts" --request-rate inf \
    --random-input-len 128 --random-output-len 1024 --ignore-eos \
    --save-result --save-detailed --result-filename "$OUT/$label.json" 2>&1 \
    | grep -aE "Output token throughput|Mean TTFT|Mean TPOT|Mean acceptance" || true
}

# A. DFlash4 held at batch 32 with corrected policy
start_server 38801 A_df4_32 32768 --gpu-memory-utilization 0.90 --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":4,"num_speculative_tokens_per_batch_size":[[1,16,4],[17,64,4]]}'
bench_dec 38801 A-df4-c32 32
bench_dec 38801 A-df4-c48 48
bench_dec 38801 A-df4-c64 64
stop_server

# B. fp8 KV decode-only (only 0.93 gmu to avoid OOM)
start_server 38802 B_fp8kv 32768 --gpu-memory-utilization 0.92 --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --kv-cache-dtype fp8
bench_dec 38802 B-fp8kv-c64 64
stop_server

# C. 4k-context production shape with best c64 setting
start_server 38803 C_prod 32768 --gpu-memory-utilization 0.95 --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --max-cudagraph-capture-size 128
$VLLM bench serve --backend openai --base-url http://127.0.0.1:38803 --model Qwen/Qwen3.8-27B-FP8 \
  --tokenizer "$MODEL" --dataset-name random --num-prompts 128 --request-rate inf \
  --random-input-len 4096 --random-output-len 512 --ignore-eos \
  --save-result --save-detailed --result-filename "$OUT/C-prod-128p.json" 2>&1 \
  | grep -aE "Output token throughput|Mean TTFT|Mean TPOT" || true
stop_server
echo "########## FINAL DONE ##########"