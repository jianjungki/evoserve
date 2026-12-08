# Fidelity: what is reproduced, what is simulated

EvoServe's algorithmic core is an **independent reproduction of the two papers**.
The paper tables below were produced by a calibrated CPU simulator on a machine
with no NVIDIA GPU, so they cannot measure real H100/H200/B200 kernels. Separately,
the `serving` package drives a real vLLM server, and it has been run end to end on
a real GPU cluster; those measurements are labelled as such and are never mixed
with the simulated tables. The honest boundary is below.

## Fully reproduced (real code, deterministic)

| Mechanism | Where | Evidence |
| :--- | :--- | :--- |
| 16-item, five-layer verifier with first-failed-layer attribution | `verifier.py` | 7 verifier tests; each hack family lands on its paper layer |
| HMAC-SHA256 receipt signing and tamper detection | `contracts.py` | `test_receipt_signature_detects_edit` |
| Cholesky Bayesian time surrogate with prior-variance floor | `infrarsi/models.py` | posterior uncertainty shrinks with observations |
| Right-censored Tobit memory ledger (exact / censored / interval) | `infrarsi/models.py` | OOM pushes prediction past the card and feasibility → 0 |
| Multi-start initialization, contrarian probing, empirical prior revision | `infrarsi/search.py` | recovers `compile=on` from a vetoing zero-shot prior |
| Failure blame attribution and bundle completion | `infrarsi/search.py` | Gemma OOM recovery through Liger-off + recompute-off + compile |
| Trust-region escape, tabu dedup, patch stacking | `infrarsi/search.py` | deterministic seed-replay test |
| Cross-hardware experience schema, distance, retrieval | `infrarsi/experience.py` | cold vs. cross-SKU ablation |
| Parallel-layout legality (`tp*ep <= world_size`, EP only for MoE) | `infrarsi/sim.py`, `infrarsi/search.py` | every accepted trial is deployable |
| Parallelism cost model (compute/memory/collective, TPM, SLA pruning) | `tkcc/cost_model.py` | TP/EP crossovers; head-divisibility and HBM pruning |
| Tiered persistent engine, hot reload, binary/prefix caches | `tkcc/engine.py` | tier statistics; data-dependent jobs route to slow tier |
| Parallel-agent continual loop with noise gating and repeat-to-promote | `tkcc/loop.py` | no-communication and no-tiering ablations separate |

## Calibrated simulation (mechanism-faithful, not hardware-faithful)

| Quantity | How it is produced | Calibration target |
| :--- | :--- | :--- |
| Training step time | baseline × exp(−Σ mechanism gains), sub-additive composition, OOM/compiler cliffs | InfraRSI Table 4 base step times and final speedups |
| Peak memory | baseline GiB ± per-setting GiB (Table 3-style) | published shortfalls (e.g. recompute-off +18 GiB, Liger-off −14 GiB) |
| Noise | per-run offset + per-step CV; quiet 0.04–0.10%, shared host >6% | Sec. 2.2 noise range |
| MFU | `base_mfu × speedup` against 989.5 TFLOP/s BF16 peak | Table 4 MFU column |
| Engine TPS | stock TPS × exp(bundle gain), capped per model class | TKCC Fig. 6 (Llama 1B) and InferenceX frontier numbers |
| Engine latency | tier median + variance jitter + compile/reload terms | TKCC Table 1b |
| Parallel-layout ranking | compute/memory/collective model over 1–4096 chips, cross-node link penalty | TKCC Sec. 4.3; all model×hardware pairs rank |
| Seed experience packs | five verified observations plus 14 effect rows; warm start reads observations, prior transfer reads effects | InfraRSI Sec. 5 pack layout |

The simulator is intentionally transparent: all coefficients live in
`infrarsi/sim.py` (`WORKLOADS`) and `tkcc/loop.py` (`STOCK_TPS`, `proposal_gain`).
Every reported number is computed by the search loop at runtime — no row of a
paper table is copied into a result.

## Measured on real hardware (not simulated)

`deploy/` runs the serving loop on a Kubernetes cluster with a real
`vllm serve` process and vLLM's own benchmark. The model is Qwen3.5-9B
(hybrid GDN + full attention, bf16) on **one NVIDIA L20 (46 GiB)**. Every
number below is a median over repeated runs, read from signed receipts.

| Run | Baseline | Winner | Result |
| :--- | :--- | :--- | :--- |
| Campaign #1 (`results/k8s-evolve-001`) | 33.45 tok/s, TTFT 14.5 s, TPOT 28.9 ms | none | **Negative result.** The old decision scored TPOT only, so `max_num_seqs=2` (which doubled throughput) was rejected at −3.3%. Evidence kept as-is. |
| Campaign #2 (`results/k8s-evolve-002`) | 33.71 tok/s, TTFT 14.3 s, TPOT 28.7 ms | `max_num_seqs=2` | **Promoted.** Search median +85.2% throughput (62.4 tok/s), TTFT halved to 7.4 s, TPOT +6% (inside the 20% guardrail); a fresh-process retest reproduced +83.8% (62.0 tok/s). 16/16 requests completed in every run. |
| Campaign #3 (`results/k8s-evolve-003`) | 33.27 tok/s, TTFT 14.5 s, TPOT 29.1 ms | `max_num_seqs=2` | **Promoted, hardware recorded as L20.** Search median +87.3% throughput (62.3 tok/s), TTFT 7.4 s, TPOT +5%; fresh-process retest reproduced +89.7% (63.1 tok/s). This is the authoritative run for the hardware label. |

What this does and does not establish:

- It establishes that the full path works on hardware — launch, measure, verify,
  noise-gate, select, and reproduce in a fresh process — and that concurrency
  (not a compile trick) is what wins on a single card for this workload.
- It does **not** establish the papers' training speedups, multi-chip layout
  gains, TKCC hot reload, or Omni quality. Those remain simulated or unclaimed.
- Campaign #3 records `hardware: L20`; campaigns #1–#2 were labelled `H100` (the
  cost-model SKU). Their serving measurements are unaffected, but the label was
  wrong, so #3 is the run to cite. The CLI now derives its choices from
  `HARDWARE`, and a test fails if a SKU is added there but rejected by argparse.

## Not reproduced (requires hardware)

- Real CUDA/HIP kernel execution, CUDA-graph capture, PDL, L2 prefetch.
- Real Megatron-Core / FSDP2 / DeepSpeed / TensorRT-LLM / SGLang integration.
- Real MoE routing imbalance, MTP acceptance statistics, collective stragglers.
- GPU-hour and dollar costs of the published campaigns.
- The 1,212-execution historical corpus and its exact 67.0% acceptance rate.
- The paper's exact trial budgets and stopping points; EvoServe uses one
  20-trial budget for all four workloads and reports the mean of 3 seeds.
- The paper's trials-to-90%-log-speedup ordering (cold >15, all >17, cross-SKU 9).
  Final speedup transfer reproduces, but at this budget the cold arm starts near
  the threshold, so the convergence-speed claim is reported as not reproduced.
- The paper's mild strict-tolerance penalty (13/16 valid). The simulator's
  per-run offset is larger, so 0.10% tolerance rejects most trials (6/20).

## Why the numbers are still meaningful

The claims under test are about **search behaviour**, not about a specific
kernel's cycles: does a verified harness avoid reward hacking, does a global
memory model recover from OOM cliffs, does cross-SKU experience shorten time to
90% of peak, does a persistent engine buy more experiments per hour. Those
mechanisms are implemented and measured directly; only the cost of one
experiment is simulated.

## Reproducing on GPUs

`TrainingSim.run()` returns the same signed receipt shape a real harness would
collect (`per_step`, `invariants`, `memory`, `events`, `step_time`). To move to
hardware, replace `TrainingSim` with an adapter that launches torchrun and fills
that receipt; `Verifier`, `CompositionalSearch`, and `TKCC` need no changes.
