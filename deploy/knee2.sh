#!/usr/bin/env bash
set -uo pipefail
export PATH=/opt/vllm/bin:$PATH
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/knee2
mkdir -p "$OUT"
SERVER_PID=""
cleanup () { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null||true; done; sleep 10; }
stop () { [ -n "$SERVER_PID" ]||return 0; kill -TERM $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null; SERVER_PID=""; cleanup; }
start () { local port=$1 lbl=$2; shift 2
  echo "== start $lbl :: $*"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port $port --served-model-name Qwen/Qwen3.8-27B-FP8 \
    --language-model-only --tensor-parallel-size 2 --max-model-len 32768 "$@" > "$OUT/$lbl.server.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 700); do
    kill -0 $SERVER_PID 2>/dev/null||{ echo "  DIED"; tail -12 "$OUT/$lbl.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null&&{ echo "  up"; return 0; }
    sleep 3
  done; echo "  TIMEOUT"; return 1; }
dec () { local port=$1 lbl=$2 n=$3
  $VLLM bench serve --backend openai --base-url http://127.0.0.1:$port --model Qwen/Qwen3.8-27B-FP8 \
    --tokenizer "$MODEL" --dataset-name random --num-prompts $n --request-rate inf \
    --random-input-len 128 --random-output-len 1024 --ignore-eos \
    --save-result --save-detailed --result-filename "$OUT/$lbl.json" >/dev/null 2>&1
  $PY -c "
import json;d=json.load(open('$OUT/$lbl.json'))
print(f'  {\"$lbl\":14s} n=$n  {d[\"output_throughput\"]:8.1f} tok/s  TPOT {d[\"mean_tpot_ms\"]:6.2f} ms  TTFT {d[\"mean_ttft_ms\"]:8.1f} ms')"
}

cleanup
echo "########## 1. batch scaling, default compile=NONE ##########"
start 39001 base --gpu-memory-utilization 0.95 --max-num-seqs 64 --max-num-batched-tokens 8192 --max-cudagraph-capture-size 128
for n in 1 2 4 8 16 32 48 64; do dec 39001 base-c$n $n; done
stop

echo "########## 2. torch.compile mode=default (fusion) ##########"
start 39002 comp --gpu-memory-utilization 0.95 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --max-cudagraph-capture-size 128 -O3 2>/dev/null || \
start 39002 comp --gpu-memory-utilization 0.95 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --max-cudagraph-capture-size 128 --compilation-config '{"mode":"default"}'
for n in 16 64; do dec 39002 comp-c$n $n; done
stop

echo "########## 3. async scheduling + fp8 KV at 64 and 128 ##########"
start 39003 async --gpu-memory-utilization 0.92 --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --max-cudagraph-capture-size 128 --kv-cache-dtype fp8 --async-scheduling
for n in 64 128 192; do dec 39003 async-c$n $n; done
stop
echo "########## KNEE2 DONE ##########"