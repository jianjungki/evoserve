# Method-to-code map

Every mechanism the two papers credit for their results, and where it lives.

## InfraRSI (arXiv:2611.11558)

| Paper location | Claim | Implementation |
| :--- | :--- | :--- |
| §3, Table 8 | Five-layer, 16-item deterministic verifier | `verifier.Verifier.verify` |
| §3.2 | Failed-trial cost accounting (GPU-h + tokens) | `TrialRecord`, `SearchResult.gpu_hours/tokens` |
| §3.3 | Source-path audit and frozen-file hashes | `TaskContract.frozen_files`, L2 `frozen_files` |
| §3.4 | Promotion via fresh back-to-back re-runs | `CompositionalSearch._promote`, `speed_reproduces` |
| §4.1 | Paired-noise calibration `max(0.02, 2σ_pair)` | `Verifier.promote_margin`, `_paired_noise` |
| §4.1 | Multi-start full-configuration initialization | `CompositionalSearch._multi_start` |
| §4.1 | Cholesky Bayesian linear time surrogate | `CholeskyTimeModel` |
| §4.1 | Right-censored Tobit peak-memory ledger | `TobitMemoryLedger` |
| §4.2 | Prior spread `σ0 ≥ max(σ_min, 0.5|μ0|)` | `CholeskyTimeModel.__init__` |
| §4.2 | Contrarian big-knob probing | `_contrarian_probes` |
| §4.2 | Empirical prior revision from live runs | `time_model.add` / `memory_model.add` in `_learn` |
| §4.2 | Failure blame across memory/conflicts/patches | `_learn` branches |
| §4.2 | Bundle completion with memory savers | `_bundle_completion`, `_high_upside_bundles` |
| §4.3 | Big-knob set `K_big` at `max(0.02, 2σ_pair)` | `_best_feature_move`, `big_knobs` |
| §4.3 | Trust-region escape after two stalled trials | `_escape`, `stall` counter in `run` |
| §4.3 | Tabu dedup and pre-execution rejection | `visited`, `tabu` |
| §4.3 | Code-patch stacking / group testing | `_try_stack`, `_frontier_bundles` |
| §5 | Environment / Observation / Effect schema | `infrarsi/experience.py` |
| §5.2 | Environment distance and coverage grading | `Environment.distance`, `ExperienceBank.retrieve` |
| §5.3 | Warm start + prior seeding from experience | `ExperienceBank.best_knobs`, `_initial_priors` |
| §5.3 | Distance-weighted priors with sign-flip discount | `ExperienceBank._weighted_effect` |
| §5.3 | Pack = verified observation + effect row; `all` vs. cross-SKU retrieval | `seed_bank_from_table`, `best_observation` |
| Table 3 | Cross-SKU sign flips | `seed_bank_from_table` |

## TKCC (arXiv:2611.14681)

| Paper location | Claim | Implementation |
| :--- | :--- | :--- |
| §4.1 | Traffic/model/hardware → persistent engine | `TKCCOptimizer.run` |
| §4.2 | Hot reload without engine restart | `PersistentEngine.reload` |
| §4.2 | Fast/slow tiers, slow for data-dependent ops | `TIERS`, `TieredEnginePool.submit` |
| §4.2 | Fast tier traces kernels; slow tier higher fidelity | `TierSpec.fidelity`, `Measurement.kernel_trace` |
| §4.2 | Prefix-cache reuse (2.6× on Kimi K3) | `PersistentEngine.prefix_cache` |
| §4.2 | Kernel-binary reuse | `PersistentEngine.binary_cache` |
| §4.2 | Parallel agents with shared queue depth | `Agent`, `TieredEnginePool.depth` |
| §4.2 | Prefill/decode split and measured-layer tuning | `TierSpec.variance`, `TIERS` layer counts |
| §4.3 | Search space EP/TP/DP/CP | `CostModel.candidates` |
| §4.3 | Prune by weights, divisibility, TTFT/TPS SLA | `CostModel.passes` |
| §4.3 | Multi-node layouts up to 4096 chips, cross-node link penalty | `CostModel.candidates`, `_link_gbs` |
| §4.3 | Tiered hardware/software performance estimates | `measured_efficiency`, `collective_efficiency` |
| §4.3 | `T_pass = Σ max(T_compute, D/BW) + T_comm` | `CostModel._layer_time` |
| §4.3 | `TPM = 60(ISL+OSL)/(τ_P+τ_D)` | `CostModel.estimate` |
| §4.4 | Bitter lesson: no knowledge hub, no expert strategies | `TKCCConfig.communication` ablation |
| Fig. 6 | Beat hand-written Megakernels by up to 1.7× | `proposal_gain` cap for <10B models |
| InferenceX | Up to 2.6× on frontier models | `proposal_gain` cap for frontier models |

## Shared design choice

Both papers reduce to one question: **how many trustworthy experiments can you
afford per hour, and what do you learn from each one?** InfraRSI answers it for
training (expensive multi-GPU steps, wide noise, memory cliffs); TKCC answers it
for inference (many cheap candidates, high variance, engine start-up). EvoServe
keeps one contract/verifier for both so their trust assumptions are identical.

## Unified serving integration

`evoserve rsi` combines InferRSI's engineering boundary with the two papers'
search mechanisms on a real vLLM server. InfraRSI and TKCC remain the source
paper names; EvoServe is the engine that runs the RISE loop:

| Source mechanism | Real-serving status | Code |
| :--- | :--- | :--- |
| Agent proposal boundary | real, file/command-based | `serving/proposals.py` |
| Frozen baseline + signed receipts | real | `serving/evolution.py`, `contracts.py` |
| Independent final retest | real, fresh process | `serving/evolution.py` |
| Multi-start initialization | real, TKCC + agent + exploration seeds | `serving/evolution.py:build_candidates` |
| Cholesky time surrogate | real updates from measured TPOT | `infrarsi/models.py` |
| Experience observation bank | real updates; cross-hardware transfer only when seeded | `infrarsi/experience.py` |
| Noise-gated promotion | real, repeat median | `serving/verify.py` |
| TKCC TPM layout ranking | real ranking, then real vLLM measurement | `tkcc/cost_model.py` |
| TKCC hot reload | **not claimed**; launch changes use a fresh process | `VLLMBackend.run_repeated` |
| Tobit memory update | **not wired**; needs a real GPU memory probe | `infrarsi/models.py` |

See [EVOLUTION.md](EVOLUTION.md) for the exact CLI and evidence
schema.
