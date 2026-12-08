#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/Administrator/Documents/Codex/2026-12-07/bang/tkcc-infrarsi-repro
PY=.venv/Scripts/python.exe
TMP=$(mktemp -d)
export PYTHONPATH=src
"$PY" -m evoserve.serving.baseline --launcher mock --model tiny \
  --num-prompts 4 --input-len 32 --output-len 8 \
  --knob max_num_seqs=1 --out "$TMP/baseline.json" --key "$TMP/key"
"$PY" -m evoserve.cli evolve --launcher mock --model tiny \
  --baseline "$TMP/baseline.json" --builtin-model qwen3.5-9b \
  --manual-seed enable_prefix_caching=true --gpus 1 --num-prompts 4 \
  --input-len 32 --output-len 8 --max-candidates 3 --explores 1 \
  --out "$TMP/evolve" --key "$TMP/key" --min-relative-gain 0.02
"$PY" - "$TMP/evolve/evolve_campaign.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
print("backend", p["backend"], "auth", p["promotion_authorized"], "promoted", p["promoted"])
print("candidates", [(c["candidate"]["id"], c["candidate"]["origin"], c["verified"]) for c in p["candidates"]])
print("final_retest", p["final_retest"] is not None)
PY
