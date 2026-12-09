#!/usr/bin/env bash
set -euo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
PORT=37222
OUT=/work/results/dflash
mkdir -p "$OUT"

echo "== launching target + DFlash2 drafter (method=dflash, 7 draft tokens)"
$VLLM serve "$MODEL" --host 127.0.0.1 --port $PORT \
  --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
  --gpu-memory-utilization 0.90 --max-model-len 16384 \
  --tensor-parallel-size 2 --max-num-batched-tokens 16384 --max-num-seqs 8 \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":7}' \
  > "$OUT/server.log" 2>&1 &
pid=$!
for i in $(seq 1 500); do
  if ! kill -0 $pid 2>/dev/null; then echo "SERVER DIED"; tail -40 "$OUT/server.log"; exit 1; fi
  $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$PORT/health',timeout=2)" 2>/dev/null && break
  sleep 3
done
echo "== server ready"
$VLLM bench serve --backend openai --base-url "http://127.0.0.1:$PORT" \
  --model Qwen/Qwen3.8-27B-FP8 --tokenizer "$MODEL" \
  --dataset-name random --num-prompts 16 --random-input-len 512 --random-output-len 512 \
  --ignore-eos --save-result --save-detailed --result-filename "$OUT/bench.json" 2>&1 | tail -20
grep -aE "Acceptance|acceptance|spec_decode|Draft" "$OUT/server.log" | tail -8
kill -TERM $pid 2>/dev/null || true
