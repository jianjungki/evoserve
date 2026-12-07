# Paper notes: numbers this repo calibrates against

Short quotations of the tables used to calibrate the simulator and to check the
reproduction. Full text: [InfraRSI](https://arxiv.org/abs/2611.11558),
[TKCC](https://arxiv.org/abs/2611.14681).

## InfraRSI Table 4 (end-to-end)

| Workload / hardware | Base step | Base MFU | InfraRSI | Final MFU |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B, 8×H100 | 1.62 s | 25.3% | 1.73× | 43.8% |
| Gemma-4-26B-A4B MoE, 8×H200 | 3.38 s | 6.4% | 2.75× | 17.6% |
| Qwen3.8-27B, 8×H200 | 4.50 s | 29.3% | 1.55× | 45.4% |
| Qwen3.5-35B-A3B MoE, 16×H100 / 2 nodes | 1.89 s | 8.7% | 1.51× | 13.2% |
| Geomean × / mean MFU | | 17.4% | 1.83× | 30.0% |

Comparison arms on the same table: OptiCo 1.23× (21.3% MFU), Auto-Research
1.34× (24.5%), RE-Bench 1.37× (25.1%).

## InfraRSI Table 5 (cross-hardware transfer, Qwen3.5-9B on 8×H100)

| Condition | First trial | Final speedup | Trials to 90% log-speedup |
| :--- | ---: | ---: | ---: |
| Cold start | 1.22× (trial 2) | 1.70× | >15 (censored) |
| All eligible packs | 1.24× (trial 1) | 1.70× | >17 (censored) |
| Cross-SKU transfer | 1.23× (trial 1) | 1.82× | 9 |

Cross-SKU filters packs **and** the transfer brief to evidence from other GPU
SKUs, excluding same-task/same-SKU history.

## InfraRSI Table 6 (verifier audit and tolerance)

- Part A: 40/40 agreement on the offline receipt matrix (28 perturbed rejected,
  12 benign accepted); 400/1,212 stored executions rejected (33.0%).
- Part B: tolerance 0.10% / 3.00% / 50.00% and a fixed 2.00% noise floor all
  converge within 10–11 trials to 1.70–1.75×; valid/completed counts are
  13/16, 14/17, 13/17, and 11/15 respectively.

## TKCC headline numbers

- Llama-3.2-1B: up to **1.7×** over hand-written Megakernels (2,100 TPS).
- Frontier models: up to **2.6×** on InferenceX; 1,111 TPS on MiniMax M3.1
  Flash (B200) and 1,205 TPS on DeepSeek v4.1 Flash (GB300), batch size 1.
- Table 1a: engine start-up can exceed ten minutes; the tiered persistent engine
  removes it from the measurement loop.
- Table 1b: the slow tier uses more layers for higher-fidelity measurement of
  data-dependent ops (MoE).
