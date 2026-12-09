#!/usr/bin/env bash
set -uo pipefail
export PATH=/opt/vllm/bin:$PATH
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/compile
mkdir -p "$OUT"
SERVER_PID=""
cleanup () { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null||true; done; sleep 10; }
stop () { [ -n "$SERVER_PID" ]||return 0; kill -TERM $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null; SERVER_PID=""; cleanup; }
start () { local port=$1 lbl=$2; shift 2
  echo "== start $lbl"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port $port --served-model-name Qwen/Qwen3.8-27B-FP8 \
    --language-model-only --tensor-parallel-size 2 --max-model-len 32768 "$@" > "$OUT/$lbl.server.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 900); do
    kill -0 $SERVER_PID 2>/dev/null||{ echo "  DIED"; tail -15 "$OUT/$lbl.server.log"; return 1; }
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
print(f'  $lbl  {d[\"output_throughput\"]:8.1f} tok/s  TPOT {d[\"mean_tpot_p50_ms\"] if \"mean_tpot_p50_ms\" in d else d[\"mean_tpot_ms\"]:6.2f} ms')" 2>/dev/null || \
  $PY -c "
import json;d=json.load(open('$OUT/$lbl.json'))
print(f'  $lbl  {d[\"output_throughput\"]:8.1f} tok/s  TPOT {d[\"mean_tpot_ms\"]:6.2f} ms')"
}
cleanup
echo "########## torch.compile mode=default, full CUDA graphs ##########"
start 39101 c_def --gpu-memory-utilization 0.95 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --max-cudagraph-capture-size 64 --compilation-config '{"mode":"VLLM_COMPILE"}'
grep -aoE "'mode': <CompilationMode\.[A-Z_]+: [0-9]+>" "$OUT/c_def.server.log" | head -1
dec 39101 cdef-c64 64
dec 39101 cdef-c16 16
stop
echo "########## COMPILE DONE ##########"