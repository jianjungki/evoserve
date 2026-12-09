# Related work: InferRSI vs. EvoServe

This note compares [InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI)
with **EvoServe**. The short version: **they operate in the same problem
family, but they are not the same system, and InferRSI is not a reproduction of
either paper integrated into EvoServe.**

Two other projects shaped the live-upgrade path and are covered separately in
[RSINFER_SPECPILOT.md](RSINFER_SPECPILOT.md):
[RSInfer](https://github.com/open-agent-infra/RSInfer) (state/logic split) and
[SpecPilot](https://github.com/StargazerX0/SpecPilot) (verify an accelerated path
against the stock one). Neither is vendored here.

## What each project is

**InferRSI** is an engineering platform for inference optimization. It helps a
coding agent or engineer profile a real engine checkout, try a candidate change,
measure it against a frozen baseline, and gate adoption on output quality. Its
documented targets include vLLM/vLLM-Omni on CUDA, ROCm, Ascend/NPU, and MLX.
The external agent chooses and edits candidates between round submissions; the
harness freezes inputs, runs the rounds, records evidence, and performs an
independent final retest.

**EvoServe** is an algorithmic reproduction of two papers:

- **InfraRSI** (arXiv:2611.11558), on recursive self-improvement for *training*
  infrastructure.
- **Together Compiler / TKCC** (arXiv:2611.14681), on continual compilation for
  *inference*.

The search controllers, verifier, statistical models, cost model, and engine
scheduler are implemented directly from the papers. GPU step times and
throughput are produced by a calibrated simulator on a CPU-only machine; the
exact boundary is documented in [FIDELITY.md](../FIDELITY.md).

## What is genuinely shared

- A measured baseline, candidate generation, verification, and retention loop.
- A frozen protocol so baseline and candidate see the same inputs.
- Quality and correctness gates before a performance claim is accepted.
- Evidence retained for audit rather than a single headline number.

Both projects therefore answer a similar question: *how do you run trustworthy
optimization experiments and keep what you learn?*

## Where they differ

| Dimension | InferRSI | EvoServe |
| :--- | :--- | :--- |
| Primary goal | Production inference optimization and model bring-up | Mechanism-level reproduction and controlled ablation |
| Workloads | Real engine checkouts, including vLLM/vLLM-Omni and NPU/GPU deployments | Four training workloads and six TKCC model/hardware pairs |
| Candidate source | External coding agent edits engine or model code | Deterministic paper controllers (multi-start, probes, bundles, escape) |
| Execution | Real accelerators and real kernels | Calibrated CPU simulator with paper-table calibration |
| Inference compiler | Not implemented; treats the engine as the object to optimize | TKCC tiered persistent engine, hot reload, caches, TPM cost model |
| Training infrastructure | Not the focus | InfraRSI verifier, Cholesky time model, Tobit memory ledger, experience transfer |
| Evidence | Run directory, dashboard, quality checks, final retest | Signed receipts, 16-item verifier, seed-replay tests, fidelity boundary |
| License | Apache-2.0 | MIT for this independent implementation |

## Factual check performed

A repository-wide search of the InferRSI checkout found no occurrence of
`TKCC`, `Together Compiler`, `arXiv:2611.14681`, or `arXiv:2611.11558`.
Its three packaged engineering benchmarks are `moe-forward-npu`,
`qwen21-denoise-npu`, and `qwen3-tts-npu`, all targeting NPU execution.

InferRSI does contain general harness ideas such as budgets, rounds, promotion,
tolerance, and retained evidence. Those are engineering primitives shared by
many optimization loops. It does **not** contain the specific mechanisms this
repository implements from the papers, including:

- Cholesky Bayesian time surrogate or right-censored Tobit memory ledger.
- Multi-start initialization, contrarian probing, trust-region escape, or
  cross-hardware experience transfer.
- TKCC's tiered persistent engine, hot reload, prefix/binary caches, or
  parallelism/TPM cost model.

## Conclusion

InferRSI and EvoServe are **complementary, not interchangeable**:

- Use InferRSI when the goal is to optimize a real inference stack and measure
  the result on the target hardware.
- Use EvoServe when the goal is to inspect, test, and ablate the specific
  mechanisms claimed by the InfraRSI and TKCC papers under a transparent,
  reproducible boundary.

Their numbers should not be compared directly: one measures real engine
latency/throughput, while the other reports simulated speedup ratios and MFU
against published tables.

## If integrating later

The clean integration point is an execution adapter, not a replacement of the
deterministic controller. A real harness can fill the same receipt shape used
by `TrainingSim.run()` (`per_step`, `invariants`, `memory`, `events`,
`step_time`), leaving `Verifier`, `CompositionalSearch`, and the TKCC loop
unchanged. If InferRSI code is reused, preserve its Apache-2.0 `LICENSE` and
`NOTICE` obligations.

That adapter now exists for inference serving: `evoserve evolve` consumes
InferRSI-style external proposals and runs them through a real vLLM server,
while using InfraRSI's Cholesky/experience mechanisms and TKCC's layout ranking.
It is an integration at the **boundary**, not a copy of InferRSI's code or a
claim that InferRSI implements these papers. See
[EVOLUTION.md](EVOLUTION.md).
