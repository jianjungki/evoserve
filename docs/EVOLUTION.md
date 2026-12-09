# EvoServe evolution loop: InferRSI + InfraRSI + TKCC

`evoserve evolve` is the single measured loop that combines the three source
projects. EvoServe is the product; **RISE** is the loop it runs:

```
Propose → Measure → Verify → Learn → Retest
```

It is deliberately narrower than each source's marketing claim: the controller
runs on a real vLLM server, but this machine has no GPU, so all numbers produced
here are either mock plumbing or CPU-simulated paper tables.

## What each source contributes

| Source | Mechanism used | Code |
| :--- | :--- | :--- |
| InferRSI | External agent proposals, no hidden in-controller LLM | `serving/proposals.py` |
| InferRSI | Frozen baseline, signed receipts, retained evidence | `serving/evolution.py`, `contracts.py` |
| InferRSI | Independent final retest | `serving/evolution.py` (`fresh_process`) |
| InfraRSI | Multi-start initialization | `serving/evolution.py:build_candidates` |
| InfraRSI | Cholesky Bayesian time surrogate | `infrarsi/models.py`, updated in `serving/evolution.py` |
| InfraRSI | Experience bank / cross-hardware observation schema | `infrarsi/experience.py` |
| InfraRSI | Noise-gated promotion | `serving/verify.py:campaign_decision` |
| TKCC | Parallel-layout cost model and TPM ranking | `tkcc/cost_model.py` |
| TKCC | Legal layout → vLLM flags | `serving/model_spec.py` |
| TKCC | Persistent measurement session | `VLLMBackend.run_repeated` |

## Candidate order

1. External agent proposals (highest priority: they carry a human/agent
   hypothesis).
2. TKCC top parallel layouts, ranked by TPM, legalized for vLLM.
3. One exploration candidate that is not already covered.

After the first measured round the controller re-ranks the remaining candidates
by the Cholesky posterior upper bound. This is a small, auditable version of
InfraRSI's acquisition step, not a full reproduction of its search loop.

## TKCC mapping

| TKCC layout | vLLM knob |
| :--- | :--- |
| `tp` | `--tensor-parallel-size` |
| `ep * dp` | `--data-parallel-size` |
| `ep > 1` on a MoE spec | `--enable-expert-parallel` |
| `cp > 1` | rejected; no supported serving mapping |

The adapter also rejects TP that does not divide attention heads, EP on a dense
model, and an EP group (`tp * dp`) that does not divide the expert count. It
never invents model geometry: supply `--model-spec-json` or use a built-in
paper spec. Folding TKCC EP into vLLM DP preserves the total chip count while
matching vLLM's EP-group semantics.

## What is *not* claimed

- **No general TKCC hot reload.** A checkpoint with the same geometry can now
  be reloaded in place (`evoserve upgrade`, rung 2); see
  [LIVE_UPGRADE.md](LIVE_UPGRADE.md). Everything else — parallel layout,
  quantisation, model family — still needs a new process, and the planner says
  so. Repeats of one candidate share a process; a new candidate and the final
  retest get a fresh process, and the evidence says
  `persistent_session: true` only for the repeated-same-config case.
- **No fabricated memory evidence.** The Tobit ledger is implemented and tested
  in the training simulator, but this serving path does not invent GPU memory
  readings. Memory-model updates require a real probe.
- **No Omni promotion.** The text verifier cannot judge image/audio/video
  quality. `evolve` refuses omni models; use vLLM-Omni plus a modality-specific
  quality gate separately.
- **No mock promotion.** Mock receipts are useful for plumbing and are recorded,
  but `promotion_authorized` is false and no winner can be promoted.

## Real GPU run

This path runs on hardware; three full campaigns on one L20 are recorded in
`results/k8s-evolve-00{1,2,3}`. Campaign #3 (the authoritative one, hardware
recorded as `L20`) promoted `max_num_seqs=2` at a repeated +87.3% throughput
median, with a fresh-process retest at +89.7%. Campaign #1 is kept as the
negative result that exposed the TPOT-only scoring bug. Use
[`../deploy/README.md`](../deploy/README.md) to rebuild and rerun it.

```bash
python -m evoserve.serving.baseline \
  --model Qwen/Qwen3-8B \
  --num-prompts 128 --input-len 1024 --output-len 128 \
  --out results/serving/baseline.json

evoserve evolve \
  --model Qwen/Qwen3-8B \
  --baseline results/serving/baseline.json \
  --proposals proposals.json \
  --builtin-model llama-1b --gpus 8 --hardware H100 \
  --repeats 2 --final-repeats 2 \
  --experience results/serving/experience.json \
  --out results/serving/evolve-001
```

`proposals.json` is a list of objects:

```json
[
  {
    "id": "prefix-cache",
    "hypothesis": "Prefix caching reduces repeated-prefix TTFT",
    "knobs": {"enable_prefix_caching": true},
    "source": "agent"
  }
]
```

An external agent can instead be invoked with
`--proposal-command "python agent.py"`; it receives `--context PATH` and must
print a JSON list (or `{"proposals": [...]}`).

## Output

`evolve_campaign.json` contains:

- the signed baseline and its verification;
- every candidate, its knobs, repeat receipts, verifier verdicts, and decision;
- the Cholesky posterior summary and experience-bank counts;
- the selected candidate and the independent final-retest evidence;
- `promoted` and `promotion_reason`.
