#!/usr/bin/env bash
set -uo pipefail
export PATH=/opt/vllm/bin:$PATH
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/roofline
mkdir -p "$OUT"
SERVER_PID=""

cleanup_gpu () {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    kill -9 "$p" 2>/dev/null || true
  done
  sleep 12
}

start_server () { # port label ctx extra...
  local port="$1"; shift; local label="$1"; shift; local ctx="$1"; shift
  echo "== start $label"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port "$port" --served-model-name Qwen/Qwen3.8-27B-FP8 \
    --language-model-only --tensor-parallel-size 2 --max-model-len "$ctx" "$@" > "$OUT/$label.server.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 600); do
    kill -0 $SERVER_PID 2>/dev/null || { echo "$label DIED"; tail -25 "$OUT/$label.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && { echo "  up (pid $SERVER_PID)"; return 0; }
    sleep 3
  done
  echo "$label TIMEOUT"; return 1
}

stop_server () {
  [ -n "$SERVER_PID" ] || return 0
  kill -TERM $SERVER_PID 2>/dev/null || true
  wait $SERVER_PID 2>/dev/null || true
  SERVER_PID=""
  cleanup_gpu
}

bench () { # port label prompts in out
  local port="$1" label="$2" prompts="$3" input="$4" output="$5"
  echo "== bench $label : ${prompts}x${input}in/${output}out"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -lms 500 > "$OUT/$label.gpu.csv" 2>/dev/null &
  local gpid=$!
  $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" --model Qwen/Qwen3.8-27B-FP8 \
    --tokenizer "$MODEL" --dataset-name random --num-prompts "$prompts" --request-rate inf \
    --random-input-len "$input" --random-output-len "$output" --ignore-eos \
    --save-result --save-detailed --result-filename "$OUT/$label.json" 2>&1 \
    | grep -aE "Output token throughput|Mean TTFT|Mean TPOT|Mean ITL" || true
  kill $gpid 2>/dev/null || true
  $PY - "$OUT/$label.gpu.csv" <<'PYEOF'
import sys,csv
rows=[r for r in csv.reader(open(sys.argv[1])) if r and r[0].strip().isdigit()]
if rows:
    u=[int(r[1]) for r in rows]
    print(f"  gpu_util mean={sum(u)/len(u):.1f}% max={max(u)}%")
PYEOF
}

echo "########## ARM 1: reference seqs=64 gmu=0.90 ##########"
start_server 38401 ref64 32768 --gpu-memory-utilization 0.90 --max-num-seqs 64 --max-num-batched-tokens 32768
bench 38401 ref64-64p 64 512 512
bench 38401 ref64-128p 128 512 512
stop_server

echo "########## ARM 2: gmu=0.95 seqs=128 ##########"
start_server 38402 s128 32768 --gpu-memory-utilization 0.95 --max-num-seqs 128 --max-num-batched-tokens 32768
bench 38402 s128-128p 128 512 512
bench 38402 s128-256p 256 512 512
stop_server

echo "########## ARM 3: async scheduling ##########"
start_server 38403 async 32768 --gpu-memory-utilization 0.95 --max-num-seqs 128 --max-num-batched-tokens 32768 --async-scheduling
bench 38403 async-128p 128 512 512
bench 38403 async-256p 256 512 512
stop_server

echo "########## ARM 4: max-num-batched-tokens=8192 ##########"
start_server 38404 mnbt8k 32768 --gpu-memory-utilization 0.95 --max-num-seqs 128 --max-num-batched-tokens 8192
bench 38404 mnbt8k-128p 128 512 512
bench 38404 mnbt8k-256p 256 512 512
stop_server

echo "########## ARM 5: fp8 KV + DFlash corrected schedule ##########"
start_server 38405 df16 32768 --gpu-memory-utilization 0.90 --max-num-seqs 32 --max-num-batched-tokens 32768 --kv-cache-dtype fp8 \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":4,"num_speculative_tokens_per_batch_size":[[1,16,4],[17,64,0]]}'
bench 38405 df16-c16 16 512 512
bench 38405 df16-c32 32 512 512
stop_server

echo "########## ARM 6: fp8 KV seqs=64 ##########"
start_server 38406 fp8s64 32768 --gpu-memory-utilization 0.95 --max-num-seqs 64 --max-num-batched-tokens 32768 --kv-cache-dtype fp8
bench 38406 fp8s64-64p 64 512 512
bench 38406 fp8s64-128p 128 512 512
stop_server

echo "########## DONE ##########"
ls -l "$OUT"