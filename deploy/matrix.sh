#!/usr/bin/env bash
# Direct perf matrix on 2x L20. Measures prefill and decode separately so a
# prefill-only regression (clock/contention) cannot hide inside one number.
set -uo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/matrix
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
  SERVER_PID=""
  cleanup_gpu
}
start_server () {
  local port="$1"; shift; local label="$1"; shift; local ctx="$1"; shift
  echo "== start $label :: $*"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port "$port" --served-model-name Qwen/Qwen3.8-27B-FP8 \
    --language-model-only --tensor-parallel-size 2 --max-model-len "$ctx" "$@" > "$OUT/$label.server.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 600); do
    kill -0 $SERVER_PID 2>/dev/null || { echo "  $label DIED"; tail -20 "$OUT/$label.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && { echo "  up"; return 0; }
    sleep 3
  done
  echo "  $label TIMEOUT"; return 1
}
sample_gpu () { # label
  python3 - "$1" <<'PY'
import subprocess,sys,threading,time,csv
lbl=sys.argv[1]; rows=[]; stop=False
def loop():
    while not stop:
        o=subprocess.run(["nvidia-smi","--query-gpu=index,utilization.gpu,clocks.sm,power.draw","--format=csv,noheader"],capture_output=True,text=True).stdout
        for line in o.strip().splitlines():
            p=[x.strip() for x in line.split(",")]
            rows.append(p)
        time.sleep(0.5)
th=threading.Thread(target=loop); th.start()
try: globals()["_stop_fn"]=lambda: None
except: pass
import builtins; builtins._stopflag=lambda: setattr(sys.modules[__name__],"stop",True)
PY
}
bench () { # port label prompts in out
  local port="$1" label="$2" prompts="$3" input="$4" output="$5"
  echo "== bench $label : ${prompts}x${input}in/${output}out"
  nvidia-smi --query-gpu=index,utilization.gpu,clocks.sm,power.draw --format=csv,noheader -lms 400 > "$OUT/$label.gpu.csv" 2>/dev/null &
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
    u=[float(r[1].strip(" %")) for r in rows]; c=[float(r[2].strip()) for r in rows]; pw=[float(r[3].strip(" W")) for r in rows]
    print(f"  gpu util={sum(u)/len(u):.0f}% sm_clk={sum(c)/len(c):.0f}MHz (max {max(c):.0f}) power={sum(pw)/len(pw):.0f}W")
PYEOF
}

# A. Reference decode-heavy shape (1024 in / 256 out) to isolate continuation perf
start_server 38501 a_ref 32768 --gpu-memory-utilization 0.90 --max-num-seqs 64 --max-num-batched-tokens 32768
bench 38501 a-64p 64 1024 256
bench 38501 a-128p 128 1024 256
stop_server

# B. Pure decode: short in / long out -> bandwidth bound
start_server 38502 b_dec 32768 --gpu-memory-utilization 0.90 --max-num-seqs 64 --max-num-batched-tokens 32768
bench 38502 b-64p 64 128 1024
stop_server

# C. Pure prefill: long in / 16 out -> compute bound
start_server 38503 c_pre 32768 --gpu-memory-utilization 0.90 --max-num-seqs 64 --max-num-batched-tokens 32768
bench 38503 c-64p 64 8192 16
stop_server

echo "########## MATRIX DONE ##########"