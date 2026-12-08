# Real vLLM backend: vLLM vs. vLLM-Omni

## Decision

**Default to upstream vLLM.** Use vLLM-Omni only when the workload's output is
not text (image, video, audio, speech, action) or the model is a multi-stage
omni pipeline.

This is not a performance preference. It follows from what each project is:

| | vLLM | vLLM-Omni |
| :--- | :--- | :--- |
| Scope | Text/LLM inference, OpenAI-compatible serving | Extends vLLM to omni-modality and non-autoregressive models |
| Model families | LLM, VLM, embedding, pooling | TTS, diffusion/image/video, speech, omni pipelines |
| CLI | `vllm serve` | `vllm serve <model> --omni` |
| Benchmark tool | `vllm bench serve` (text/OpenAI) | Omni adds its own duplex/multimodal benchmark options |
| Install | `vllm==0.34.0` | `vllm==0.34.0` plus matching `vllm-omni` |
| Risk for an RSI loop | Lower: one engine, one measurement surface | Higher: multi-stage pipelines, modality-specific quality gates |

vLLM-Omni is an extension, not a replacement. Running a plain text workload
through `--omni` adds pipeline machinery and failure modes without buying
anything for that workload. Conversely, serving a diffusion or TTS model through
plain vLLM is not supported, so "Omni vs. vLLM" is really a question about the
**model class**, not about which engine is faster in general.

## What EvoServe now does

`evoserve.serving` drives a real server and measures it with vLLM's own
benchmark:

- Starts `vllm serve <model> ...` on a free local port.
- Waits for `/health` or `/v1/models`.
- Runs `vllm bench serve --save-detailed` against that endpoint.
- Signs the receipt (HMAC-SHA256) and records the exact command, knobs, and
  per-request TTFT/ITL/latency samples.
- Verifies the receipt, then promotes only when the **median** repeated-run
  gain clears the observed noise.

The module does not import vLLM. The controller can live on a laptop while the
engine runs on a GPU host, and a missing vLLM install cannot break the paper
reproduction harness.

## Omni guardrail

Omni models require `omni: true` in the candidate knobs. Without it, the backend
raises instead of silently starting the wrong engine:

```python
VLLMBackend("Qwen/Qwen3-Omni-30B-A3B").serve_command({}, port=8000)
# ValueError: ... needs 'omni: true'
```

The current verifier is a **text-serving** verifier. It checks request success,
TTFT/TPOT, configuration, and noise. It does not judge image fidelity, audio
quality, or video semantics. For Omni workloads, use the Omni benchmark and its
modality-specific quality checks; do not treat a passing text benchmark as
evidence that an Omni output is unchanged.

## Running on a GPU host

Install the matching pair (the versions must agree):

```bash
uv pip install vllm==0.34.0 --torch-backend=cu130
# Optional, only for omni-modality models:
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni && uv pip install -e .
```

Capture a baseline receipt:

```bash
python -m evoserve.serving.baseline \
  --model Qwen/Qwen3-8B \
  --num-prompts 128 --input-len 1024 --output-len 128 \
  --out results/serving/baseline.json
```

Then run candidates, each measured twice:

```bash
evoserve serve \
  --model Qwen/Qwen3-8B \
  --baseline results/serving/baseline.json \
  --candidate '{"enable_prefix_caching": true}' \
  --candidate '{"max_num_seqs": 256}' \
  --repeats 2 \
  --out results/serving/run-001
```

The command writes `campaign.json` with every receipt, verdict, and the final
decision. Only candidates whose median gain clears noise and whose TTFT does not
regress are eligible to win.

For an omni model:

```bash
evoserve serve \
  --model Qwen/Qwen3-Omni-30B-A3B \
  --launcher omni \
  --candidate '{"omni": true, "max_num_seqs": 64}' \
  --baseline results/serving/omni-baseline.json \
  --repeats 2
```

This only measures the text endpoint. Use vLLM-Omni's multimodal benchmarks for
the modality-specific claims.

## Honest boundary

The real vLLM path **has now been executed on hardware** (see
`results/k8s-evolve-002` and [../deploy/README.md](../deploy/README.md)): Qwen3.5-9B
on one L20, 16×512/64, where `max_num_seqs=2` was promoted at a repeated +85.2%
throughput and reproduced at +83.8% in a fresh process. The development machine
for the paper reproduction still has no NVIDIA GPU, so what is additionally
verified on CPU:

- The CLI/JSON contract was checked against vLLM v0.34.0 source
  (`vllm/benchmarks/serve.py`, `vllm/engine/arg_utils.py`).
- The full start/measure/sign/verify/decide pipeline runs against an offline
  stub, and that stub is rejected by the real-backend verifier.
- Unit tests cover flag mapping, JSON field parsing, Omni rejection, tamper
  detection, and the noise-gated decision.
- The real run adds what CPU tests cannot: FlashInfer JIT under the cluster's
  CUDA 13.2 driver, JuiceFS weight loading, and HAMI vGPU admission.

Any number produced by the stub is meaningless by construction. Real numbers
require a real `vllm` install and a GPU.
