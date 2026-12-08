# Campaign #4 — Qwen3.8-27B-FP8 on one L20

Recorded 2026-12-08 on `ai-services/node190`, image
`test-harbor.vzoom.com/library/evoserve:0.1.11`. Every number comes from a real
`vllm serve` process measured by `vllm bench serve`; the receipts are
HMAC-signed and `promotion_authorized: true`. Round 1 is the RISE loop from
`evolve_campaign.json`; round 2 is the follow-up `serve` sweep in
`campaign-round2.json` that combines the two independent winners.

![campaign](campaign.png)

## Conditions

| | |
| :--- | :--- |
| Engine | upstream vLLM `0.35.0rc1.dev133+gf0f2effc1`, CUDA 13.2 |
| GPU | 1× NVIDIA L20 (46 GiB), HAMI vGPU `gpumem=44000` / `gpucores=100` |
| Model | `Qwen3.8-27B-FP8`, 28.75 GiB, FP8 e4m3 block-quantised VLM, `--language-model-only` |
| Resident weights | 27.9 GiB; KV cache 52,370 tokens (12.79× at 4096 context) |
| Workload | 16 prompts × 512 input / 64 output, request rate `inf`, 2 repeats per arm |
| Frozen baseline | `max_num_seqs=1`, `enforce_eager=true` → **12.61 tok/s**, TPOT 76.15 ms, TTFT 38.1 s |

The baseline is deliberately unoptimised. vLLM 0.35 already enables prefix
caching and chunked prefill, so the search no longer spends an arm re-asserting
them.

## Result

| Arm | Output tok/s | Gain | Mean TPOT | p95 TPOT | Mean TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: |
| baseline (seqs=1, eager) | 12.61 | — | 76.15 ms | 78.4 ms | 38.1 s |
| seqs=4 | 40.27 | +219% | 86.54 ms | 90.5 ms | 10.6 s |
| seqs=8 | 73.27 | +481% | 78.83 ms | 88.6 ms | 5.6 s |
| seqs=4 + CUDA Graph | 69.08 | +448% | 43.84 ms | 47.9 ms | 6.6 s |
| seqs=4 + MTP(2) | 68.27 | +442% | 48.38 ms | 92.8 ms | 6.0 s |
| seqs=6 + Graph | 83.85 | +565% | 44.20 ms | 51.3 ms | 5.1 s |
| seqs=8 + MTP(2) | 93.46 | +641% | 52.75 ms | 114.4 ms | 4.1 s |
| **seqs=8 + Graph** | **105.13** | **+734%** | **44.97 ms** | **54.6 ms** | **4.5 s** |
| seqs=8 + Graph + MTP(2) | 110.94 | +780% | 44.99 ms | 102.2 ms | 3.8 s |

All arms completed 16/16 requests. The promoted round-1 arm was
`max_num_seqs=8` (+481%, fresh-process retest reproduced +478%); round 2 then
found that adding CUDA Graph nearly doubles it again.

## What the three levers actually do

**Batching is the dominant lever, and it saturates at 8.** Decode reads all
27.9 GiB of weights once per step regardless of batch size, so the step cost
barely moves while each step emits `batch` tokens. 1 → 4 gave 3.2×, 4 → 8 gave
another 1.8×, and TPOT stayed flat (76 → 79 ms) — the signature of a bandwidth
wall, not a compute wall.

**CUDA Graph is worth more than batching per token.** At `seqs=4`, dropping
`enforce_eager` halved TPOT (86.5 → 43.8 ms) at unchanged throughput. Removing
per-step Python launches is the single largest latency win measured here.

**The 6 → 8 jump is a capture-size effect, not a smooth curve.** The engine log
shows `decode_cudagraph_capture_request_sizes: [1, 2, 4, 6]` at `max_num_seqs=6`
but `[1, 2, 3, 4, 6, 8]` at 8, with `max_decode_cudagraph_capture_requests`
rising 6 → 8. Throughput jumps 84 → 105 tok/s (+25%) while TPOT is unchanged at
~45 ms, so the gain is real replays instead of graph-free fallback.

**MTP buys throughput and spends tail latency.** The checkpoint ships an FP8
MTP head (`mtp_num_hidden_layers=1`) and vLLM 0.35 resolves
`method="mtp"` → `Qwen3_5MTP` with no draft model. At `seqs=8` it adds
+6% throughput (105 → 111 tok/s) but doubles p95 TPOT (55 → 102 ms): drafts
that are rejected still cost verification work. vLLM also warns that
`num_speculative_tokens > 1` re-runs the same MTP layer, which matches the
spread between repeats. With one MTP layer only, 1 speculative token is the
safer setting and has not been measured yet.

**KV cache is not the constraint.** 52,370 tokens allows 12.8 concurrent
4096-token requests; the workload used at most 8, and KV occupancy stayed in
the low single digits.

## Honest limits

- One card, one workload shape (512 in / 64 out), 16 prompts. Arrival-rate
  sweeps and long decode lengths will move the knee.
- Round-1 MTP arms ran with `enforce_eager=true` and are therefore only
  comparable to other eager arms, not to graph arms.
- The L20 has no FP8 tensor cores, so vLLM uses Marlin weight-only
  dequantisation. These numbers say nothing about Blackwell/Hopper FP8 rates.
- The `+780%` arm is the throughput winner, not the recommended default: its
  p95 TPOT is 2× the graph-only arm.
- Startup dominates iteration: 280–298 s cold from JuiceFS, 7.6–7.9 s once the
  page cache is warm.

## Reproduce

```powershell
kubectl apply -f deploy/k8s.yaml
kubectl -n ai-services get pod -l app=evoserve -w
.\.venv\Scripts\python.exe deploy\tools\plot_campaign.py `
  results\k8s-evolve-004\evolve_campaign.json `
  results\k8s-evolve-004\campaign-round2.json
```

## Files

- `evolve_campaign.json` — round 1: arms, signed receipts, verdicts, retest.
- `campaign-round2.json` — round 2: combined-arm sweep against the same baseline.
- `baseline.json` — the frozen signed baseline receipt.
- `campaign.png` — four-panel summary generated from both JSON files.
- `logs.tar` — the `vllm serve` log for every attempt (extract with
  `tar xf logs.tar`).
