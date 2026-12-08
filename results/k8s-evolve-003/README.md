# Campaign #3 — authoritative real-hardware run

Recorded 2026-12-08 from the `ai-services/evoserve-evolve` Job on `node190`.
This is the run to cite: it is the only campaign that also records
`hardware: L20`.

## Conditions

| | |
| :--- | :--- |
| Engine | upstream vLLM `0.35.0rc1.dev133+gf0f2effc1`, CUDA 13.2, `enforce_eager` |
| GPU | 1× NVIDIA L20 (46 GiB), HAMI vGPU `gpumem=44000`, `gpucores=100` |
| Model | Qwen3.5-9B, bf16, hybrid GDN + full attention, `/models/qwen35-9b` |
| Workload | 16 prompts × 512 input / 64 output, request rate `inf`, 2 repeats |
| Image | `test-harbor.vzoom.com/library/evoserve:0.1.7` |
| Baseline | 33.27 tok/s, mean TTFT 14.51 s, mean TPOT 29.11 ms, 16/16 completed |

## Result

`manual-seed-max-num-seqs-2` (`--max-num-seqs 2`, everything else unchanged)
won the search at a **+87.31%** throughput median and was **promoted** after a
fresh-process retest reproduced **+89.68%**.

| Arm | Output tok/s | Mean TTFT | Mean TPOT | Decision |
| :--- | ---: | ---: | ---: | :--- |
| baseline | 33.27 | 14,508 ms | 29.11 ms | — |
| prefix caching | 34.21 | 14,183 ms | 28.32 ms | rejected (below noise) |
| **max_num_seqs=2** | **62.32** | **7,420 ms** | **30.52 ms** | **promoted** |
| TKCC TP1EP1DP1CP1 | 33.90 | 14,269 ms | 28.57 ms | rejected (below noise) |
| chunked prefill | 33.77 | 14,354 ms | 28.70 ms | rejected (below noise) |
| retest `max_num_seqs=2` | 63.11 | 7,296 ms | 30.13 ms | reproduced |

Every run completed 16/16 requests. TPOT rose ~5%, inside the 20% guardrail;
TTFT roughly halved because two requests are prefilled concurrently instead of
serially. The `vllm serve` command for the winner's search runs is in
`logs/20261208T072816Z-0290d611.log`; the fresh-process retest is in
`logs/20261208T073723Z-9c999c05.log`.

## What this proves

- The real loop works on hardware: launch → measure → verify → noise-gate →
  select → fresh-process retest → promote.
- For this single-card, short-output workload, the win comes from request
  concurrency, not from a compile or precision trick.

It does **not** demonstrate the papers' training speedups, multi-chip layout
gains, TKCC hot reload, or Omni quality.

## Files

- `evolve_campaign.json` — every candidate, signed receipt, verdict, and decision.
- `baseline.json` — the signed baseline receipt.
- `logs/` — full `vllm serve` logs for every attempt.

Reproduce with [`../../deploy/README.md`](../../deploy/README.md). Read the
report with `deploy/tools/show_campaign.py`.
