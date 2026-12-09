#!/usr/bin/env bash
set -euo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PORT=36891
$VLLM serve "$MODEL" --host 127.0.0.1 --port $PORT \
  --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
  --gpu-memory-utilization 0.9 --max-model-len 262144 \
  --tensor-parallel-size 2 --max-num-batched-tokens 16384 --max-num-seqs 1 \
  > /tmp/err256.log 2>&1 &
srv=$!
for i in $(seq 1 400); do
  python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$PORT/health',timeout=2)" 2>/dev/null && break
  sleep 3
done
/opt/vllm/bin/python - "$PORT" <<'PY'
import json, sys, urllib.request, urllib.error
port = sys.argv[1]
n = 262000
prompt = " ".join("w%d" % i for i in range(n))
body = json.dumps({"model": "Qwen/Qwen3.8-27B-FP8", "prompt": prompt,
                   "max_tokens": 64, "temperature": 0.0, "ignore_eos": True}).encode()
req = urllib.request.Request("http://127.0.0.1:%s/v1/completions" % port, data=body,
                             headers={"Content-Type": "application/json"}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=1200) as r:
        out = json.load(r)
        print("OK usage:", out.get("usage"))
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
    print(e.read().decode()[:1500])
PY
kill $srv 2>/dev/null || true
