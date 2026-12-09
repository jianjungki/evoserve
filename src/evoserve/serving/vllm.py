"""vLLM serving backend.

The backend drives a real ``vllm serve`` process and measures it with
``vllm bench serve``. It deliberately does not import vLLM: the two processes
may run in a different environment (the normal case on a laptop driving a GPU
host), and a missing optional dependency must not break the reproduction.

Only measurements reported by vLLM's own benchmark are used. No simulator is
involved, so a receipt from this module can be used directly for integration
work and for audits, but it is not comparable to the CPU-simulated paper tables.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..contracts import ReceiptSigner, digest, new_attempt_id, utc_now


class ServingError(RuntimeError):
    """A serving backend could not start, run, or produce a valid result."""


SPECULATIVE_VALIDATION_PROMPTS = (
    "The capital of France is",
    "Explain why the sky appears blue in one sentence.",
    "2 + 2 =",
    "Write a one-line Python function that returns its input.",
    "What is the next number: 1, 1, 2, 3, 5,",
    "Summarize the purpose of a cache in one sentence.",
    "Translate 'good morning' into Spanish.",
    "Name three colors in a comma-separated list.",
    "Complete this sentence: Reliable software should",
    "What does HTTP status code 404 mean?",
    "Give a concise definition of recursion.",
    "Convert 12 inches to feet.",
    "Return a JSON object with a single key named ok set to true.",
    "What is the opposite of transparent?",
    "Continue the sequence: 2, 4, 8, 16,",
    "In one sentence, describe a database index.",
)


def verify_speculative_equivalence(
    backend: Any,
    candidate_knobs: Mapping[str, Any],
    *,
    max_tokens: int = 24,
    timeout: float = 300.0,
    enabled: bool = True,
    _cache: dict[str, dict[str, Any]] = {},  # noqa: B006 — intentional module-level cache
) -> dict[str, Any]:
    """Require exact greedy-token parity with the same launch minus speculation."""


    # Early returns that do not need backend metadata must come first so that
    # callers passing `object()` as a stub backend are not broken.
    if "speculative_config" not in candidate_knobs:
        return {"required": False, "passed": True, "reason": "candidate is not speculative"}
    evidence: dict[str, Any] = {"required": True, "passed": False, "samples": []}
    if not enabled:
        return {**evidence, "reason": "token equivalence skipped for diagnostics"}

    # Cache successful verifications by drafter+target+schedule fingerprint so
    # a re-tested candidate does not pay two extra server launches (~82 s each).
    import hashlib as _hashlib
    from .upgrade import _config_fingerprint
    spec_cfg = candidate_knobs.get("speculative_config") or {}
    drafter_path = str(spec_cfg.get("model") or "")
    target_model = str(getattr(backend, "model", "") or "")
    target_fp = _config_fingerprint(target_model) or target_model
    drafter_fp = _config_fingerprint(drafter_path) or drafter_path
    _spec_digest = _hashlib.sha1(
        json.dumps(spec_cfg, sort_keys=True).encode()
    ).hexdigest()[:12]
    cache_key = drafter_fp + "|" + target_fp + "|" + str(max_tokens) + "|" + _spec_digest
    if enabled and cache_key in _cache:
        return {**_cache[cache_key], "from_cache": True}

    return _run_speculative_equivalence(backend, candidate_knobs, evidence, max_tokens, timeout, _cache, cache_key)


def _run_speculative_equivalence(
    backend: Any,
    candidate_knobs: Mapping[str, Any],
    evidence: dict[str, Any],
    max_tokens: int,
    timeout: float,
    _cache: dict[str, dict[str, Any]],
    cache_key: str,
) -> dict[str, Any]:
    spec = candidate_knobs["speculative_config"]
    if not isinstance(spec, Mapping):
        return {**evidence, "error": "speculative_config must be a JSON object"}
    try:
        schedule = spec.get("num_speculative_tokens_per_batch_size") or []
        boundaries = {int(boundary) for start, end, _ in schedule for boundary in (start, end)}
        max_num_seqs = int(candidate_knobs.get("max_num_seqs", max(16, max(boundaries, default=1))))
        if max_num_seqs < 1 or any(boundary < 1 or boundary > max_num_seqs for boundary in boundaries):
            raise ValueError("batch schedule exceeds max_num_seqs and cannot be fully validated")
        levels = sorted(level for level in {1, 4, 8, 9, 16, *boundaries} if level <= max_num_seqs)
    except (TypeError, ValueError) as exc:
        return {**evidence, "error": str(exc)}
    evidence.update(max_tokens=max_tokens, concurrency_levels=levels)
    model = str(candidate_knobs.get("served_model_name") or backend.model)
    baseline_knobs = {key: value for key, value in candidate_knobs.items() if key != "speculative_config"}
    outputs: list[dict[tuple[int, int], list[int]]] = []
    for mode, knobs in (("stock", baseline_knobs), ("speculative", candidate_knobs)):
        try:
            replica = backend.start_replica(knobs)
            try:
                samples: dict[tuple[int, int], list[int]] = {}
                for concurrency in levels:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [
                            pool.submit(
                                _greedy_token_ids,
                                replica.base_url,
                                model,
                                SPECULATIVE_VALIDATION_PROMPTS[index % len(SPECULATIVE_VALIDATION_PROMPTS)],
                                max_tokens=max_tokens,
                                timeout=timeout,
                            )
                            for index in range(concurrency)
                        ]
                        for index, future in enumerate(futures):
                            samples[concurrency, index] = future.result()
                outputs.append(samples)
            finally:
                replica.stop()
        except (ServingError, OSError, ValueError) as exc:
            return {**evidence, "error": f"{mode}: {exc}"}
    stock, speculative = outputs
    evidence["samples"] = [
        {
            "concurrency": concurrency,
            "sample": index,
            "token_ids_match": stock_ids == speculative[concurrency, index],
            "stock_tokens": len(stock_ids),
            "speculative_tokens": len(speculative[concurrency, index]),
        }
        for (concurrency, index), stock_ids in stock.items()
    ]
    evidence["passed"] = all(sample["token_ids_match"] for sample in evidence["samples"])
    if evidence["passed"]:
        _cache[cache_key] = {k: v for k, v in evidence.items() if k != "samples"}
    return evidence


def _greedy_token_ids(base_url: str, model: str, prompt: str, *, max_tokens: int, timeout: float) -> list[int]:
    payload = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0, "seed": 0, "top_p": 1,
        "stream": False, "return_token_ids": True,
    }).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions", data=payload,
        method="POST", headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ServingError(f"greedy token validation failed: {error}") from error
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ServingError("vLLM speculative validation returned an invalid completion")
    choice = choices[0]
    tokens = choice.get("token_ids")
    if (
        not isinstance(tokens, list)
        or not tokens
        or len(tokens) > max_tokens
        or any(type(token) is not int or token < 0 for token in tokens)
        or not isinstance(choice.get("text"), str)
        or choice.get("finish_reason") not in ("stop", "length")
    ):
        raise ServingError("vLLM did not return valid generated token IDs for speculative validation")
    return tokens


OMNI_ONLY_FAMILIES = (
    "Qwen/Qwen2.5-Omni",
    "Qwen/Qwen3-Omni",
    "OpenBMB/MiniCPM-o",
    "MiniMaxAI/MiniMax-H3",
    "Qwen/Qwen-Image",
    "Wan-AI/Wan",
    "Lightricks/LTX",
)


def load_signer(path: str | os.PathLike[str] | None = None) -> ReceiptSigner:
    """Load the local harness key, creating it on first use."""

    return ReceiptSigner.from_file(path or ".evoserve-harness-key")


def is_omni_model(model: str) -> bool:
    normalized = model.lower()
    return any(normalized.startswith(family.lower()) for family in OMNI_ONLY_FAMILIES)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def launch_prefix(value: str) -> tuple[str, ...]:
    """Resolve a launcher name into the command prefix used to start a server.

    ``omni`` is accepted for convenience because vLLM-Omni installs its model
    registrations behind the same ``vllm`` executable. It is not a separate
    engine and still needs ``omni: true`` in the candidate knobs.
    """

    if value == "omni":
        return ("vllm",)
    if value == "mock":
        return (sys.executable, "-m", "evoserve.serving.fake_server")
    return (value,)


def candidate_args(knobs: Mapping[str, Any]) -> list[str]:
    """Translate a candidate into ``vllm serve`` flags.

    The mapping is intentionally small and explicit. Every key below exists in
    vLLM v0.34.0's ``vllm serve`` CLI; unknown keys are rejected so a candidate
    can never silently claim a change it did not make.
    """

    args: list[str] = []
    allowed = {
        "tensor_parallel_size": "--tensor-parallel-size",
        "pipeline_parallel_size": "--pipeline-parallel-size",
        "data_parallel_size": "--data-parallel-size",
        "max_model_len": "--max-model-len",
        "gpu_memory_utilization": "--gpu-memory-utilization",
        "max_num_seqs": "--max-num-seqs",
        "max_num_batched_tokens": "--max-num-batched-tokens",
        "kv_cache_dtype": "--kv-cache-dtype",
        "quantization": "--quantization",
        "dtype": "--dtype",
        "served_model_name": "--served-model-name",
        "performance_mode": "--performance-mode",
    }
    # Launch-time switches this harness consumes itself, not vLLM flags.
    harness_only = {"dev_mode", "model"}
    # Flags whose value is a JSON object rather than a scalar. vLLM parses this
    # argument with ``json.loads``, so a Python ``repr`` would be rejected.
    json_flags = {
        "speculative_config": "--speculative-config",
    }
    flags = {
        "enforce_eager": "--enforce-eager",
        "enable_expert_parallel": "--enable-expert-parallel",
        "enable_prefix_caching": "--enable-prefix-caching",
        "enable_chunked_prefill": "--enable-chunked-prefill",
        "trust_remote_code": "--trust-remote-code",
        "language_model_only": "--language-model-only",
        "omni": "--omni",
    }
    for key, value in knobs.items():
        if key in harness_only:
            continue
        if key in flags:
            if value:
                args.append(flags[key])
            continue
        if key in json_flags:
            args.extend([json_flags[key], json.dumps(value, separators=(",", ":"))])
            continue
        if key not in allowed:
            raise ValueError(f"unsupported vLLM candidate knob: {key}")
        args.extend([allowed[key], str(value)])
    return args


def _run(cmd: Sequence[str], *, cwd: Path | None = None, timeout: float | None = None, capture: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            timeout=timeout,
            text=True,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ServingError(f"executable not found: {cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ServingError(f"command timed out after {timeout}s: {' '.join(cmd)}") from exc


def _http_json(url: str, timeout: float = 2.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def _wait_ready(base_url: str, process: subprocess.Popen[str], *, timeout: float, log_path: Path) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise ServingError(f"server exited with {process.returncode}\n{tail}")
        for path in ("/health", "/v1/models"):
            try:
                _http_json(base_url + path)
                return
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                pass
        time.sleep(0.5)
    raise ServingError(f"server did not become ready within {timeout}s")


@dataclasses.dataclass(frozen=True)
class VLLMBenchmark:
    """The fields of ``vllm bench serve`` this harness relies on."""

    duration_s: float
    output_throughput: float
    request_throughput: float
    mean_ttft_ms: float
    mean_tpot_ms: float
    mean_e2el_ms: float
    completed: int
    failed: int
    total_input: int
    total_output: int
    ttfts: tuple[float, ...] = ()
    itls: tuple[tuple[float, ...], ...] = ()
    e2els_s: tuple[float, ...] = ()

    @property
    def output_tokens_per_request(self) -> tuple[int, ...]:
        return tuple(len(row) + 1 for row in self.itls if row)

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "VLLMBenchmark":
        required = (
            "duration",
            "output_throughput",
            "request_throughput",
            "mean_ttft_ms",
            "mean_tpot_ms",
            "completed",
            "failed",
            "total_input_tokens",
            "total_output_tokens",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ServingError(f"benchmark result missing {missing}; got {sorted(payload)}")
        # Newer vLLM builds dropped ``mean_e2el_ms`` from the result file and
        # only keep the per-request ``latencies`` (seconds). Earlier builds had
        # both. Reconstruct the mean from the raw samples when it is absent so
        # the receipt is identical across versions instead of failing the run.
        e2els = tuple(float(x) for x in payload.get("latencies") or ())
        if "mean_e2el_ms" in payload:
            mean_e2el_ms = float(payload["mean_e2el_ms"])
        elif e2els:
            mean_e2el_ms = 1000.0 * (sum(e2els) / len(e2els))
        else:
            raise ServingError("benchmark result has neither mean_e2el_ms nor latencies")
        ttfts = tuple(float(x) for x in payload.get("ttfts") or ())
        itls = tuple(tuple(float(x) for x in row) for row in payload.get("itls") or ())
        return cls(
            duration_s=float(payload["duration"]),
            output_throughput=float(payload["output_throughput"]),
            request_throughput=float(payload["request_throughput"]),
            mean_ttft_ms=float(payload["mean_ttft_ms"]),
            mean_tpot_ms=float(payload["mean_tpot_ms"]),
            mean_e2el_ms=mean_e2el_ms,
            completed=int(payload["completed"]),
            failed=int(payload["failed"]),
            total_input=int(payload["total_input_tokens"]),
            total_output=int(payload["total_output_tokens"]),
            ttfts=ttfts,
            itls=itls,
            e2els_s=e2els,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["ttfts"] = list(self.ttfts)
        payload["itls"] = [list(row) for row in self.itls]
        payload["e2els_s"] = list(self.e2els_s)
        return payload


def benchmark_report(
    *,
    base_url: str,
    model: str,
    num_prompts: int,
    input_len: int,
    output_len: int,
    request_rate: float | str = "inf",
    max_concurrency: int | None = None,
    seed: int = 0,
    vllm: str = "vllm",
    tokenizer: str | None = None,
    timeout: float = 1800.0,
    dataset_path: str | None = None,
) -> VLLMBenchmark:
    """Run ``vllm bench serve`` against a live OpenAI-compatible endpoint.

    ``dataset_path`` switches to the ``custom`` JSONL dataset, which carries a
    real ``prompt`` per row. That is the only way to replay multi-turn traffic:
    the synthetic ``random`` dataset produces independent prompts, so it never
    exercises prefix reuse across turns.
    """

    if vllm == "mock":
        from .mock_bench import benchmark_report as mock_report

        return mock_report(
            base_url=base_url,
            model=model,
            num_prompts=num_prompts,
            input_len=input_len,
            output_len=output_len,
            request_rate=request_rate,
            max_concurrency=max_concurrency,
            seed=seed,
        )

    with tempfile.TemporaryDirectory(prefix="rsi-bench-") as tmp:
        out = Path(tmp) / "bench.json"
        cmd = [
            vllm,
            "bench",
            "serve",
            "--backend",
            "openai",
            "--base-url",
            base_url,
            "--model",
            model,
            "--seed",
            str(seed),
            "--save-result",
            "--save-detailed",
            "--result-filename",
            str(out),
        ]
        if dataset_path:
            # The custom dataset supplies prompt and output length per row.
            cmd.extend(
                [
                    "--dataset-name",
                    "custom",
                    "--dataset-path",
                    dataset_path,
                    "--num-prompts",
                    str(num_prompts),
                    "--custom-output-len",
                    "-1",
                ]
            )
        else:
            cmd.extend(
                [
                    "--dataset-name",
                    "random",
                    "--num-prompts",
                    str(num_prompts),
                    "--random-input-len",
                    str(input_len),
                    "--random-output-len",
                    str(output_len),
                ]
            )
        if request_rate != "inf":
            cmd.extend(["--request-rate", str(request_rate)])
        if max_concurrency is not None:
            cmd.extend(["--max-concurrency", str(max_concurrency)])
        # The random dataset needs a tokenizer. HF_HUB_OFFLINE is set in-cluster,
        # so the weights directory is the only resolvable source.
        cmd.extend(["--tokenizer", tokenizer or model])
        completed = _run(cmd, timeout=timeout)
        if completed.returncode != 0 or not out.exists():
            raise ServingError(f"vllm bench serve failed ({completed.returncode})\n{(completed.stdout or '')[-4000:]}")
        return VLLMBenchmark.from_json(json.loads(out.read_text(encoding="utf-8")))


@dataclasses.dataclass
class ServingReceipt:
    """A signed record of one measured serving candidate."""

    receipt: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(self.receipt, indent=2, sort_keys=True, ensure_ascii=False)


@dataclasses.dataclass
class Replica:
    """A live ``vllm serve`` process that outlives a single measurement.

    Blue/green upgrades need exactly this: a second server that is warm and
    healthy before traffic is moved onto it. Measurements keep using the
    shorter ``run_repeated`` path.
    """

    base_url: str
    process: subprocess.Popen[str]
    log_path: Path
    port: int
    startup_s: float

    def stop(self, *, timeout: float = 30.0) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)


@dataclasses.dataclass
class VLLMBackend:
    """Launch, measure, and stop a real vLLM server for one candidate.

    ``launcher`` is a command prefix placed before ``serve``. By default the
    backend calls the ``vllm`` executable. For offline validation this may be a
    pure-Python module that implements the same CLI contract.
    """

    model: str
    launcher: Sequence[str] = ("vllm",)
    host: str = "127.0.0.1"
    port: int | None = None
    start_timeout: float = 900.0
    log_dir: Path = Path("results/serving")
    signer: ReceiptSigner | None = None
    dev_mode: bool = False

    def __post_init__(self) -> None:
        self.launcher = tuple(self.launcher)
        self.log_dir = Path(self.log_dir)
        if self.signer is None:
            self.signer = load_signer()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port or 8000}"

    @property
    def backend_name(self) -> str:
        return "vllm"

    def serve_command(self, knobs: Mapping[str, Any], *, port: int) -> list[str]:
        if is_omni_model(self.model) and not knobs.get("omni"):
            raise ValueError(
                f"{self.model} is an omni-modality model and needs 'omni: true'; "
                "vLLM's text benchmark cannot validate its image/audio/video outputs"
            )
        if knobs.get("dev_mode"):
            # ``/pause``, ``/collective_rpc`` and the RL weight-transfer routes
            # are only mounted in dev mode. They are what make a live reload
            # possible; without them every change is a restart.
            self.dev_mode = True
        return [
            *self.launcher,
            "serve",
            self.model,
            "--host",
            self.host,
            "--port",
            str(port),
            *candidate_args(knobs),
        ]

    def run(
        self,
        knobs: Mapping[str, Any] | None = None,
        *,
        num_prompts: int = 128,
        input_len: int = 1024,
        output_len: int = 128,
        request_rate: float | str = "inf",
        max_concurrency: int | None = None,
        seed: int = 0,
        env: Mapping[str, str] | None = None,
    ) -> ServingReceipt:
        return self.run_repeated(
            knobs,
            repeats=1,
            num_prompts=num_prompts,
            input_len=input_len,
            output_len=output_len,
            request_rate=request_rate,
            max_concurrency=max_concurrency,
            seed=seed,
            env=env,
        )[0]

    def run_repeated(
        self,
        knobs: Mapping[str, Any] | None = None,
        *,
        repeats: int = 2,
        num_prompts: int = 128,
        input_len: int = 1024,
        output_len: int = 128,
        request_rate: float | str = "inf",
        max_concurrency: int | None = None,
        seed: int = 0,
        env: Mapping[str, str] | None = None,
    ) -> list[ServingReceipt]:
        """Measure one launch configuration repeatedly in one server process.

        A different candidate (and the independent final retest) calls this
        method separately, which starts a fresh process.  This is the honest
        serving analogue of TKCC's persistent session: repeated evidence for
        the same configuration shares start-up, while a launch change does not.
        """

        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        knobs = dict(knobs or {})
        replica = self.start_replica(knobs, env=env)
        try:
            benches = [
                benchmark_report(
                    base_url=replica.base_url,
                    model=str(knobs.get("served_model_name") or self.model),
                    num_prompts=num_prompts,
                    input_len=input_len,
                    output_len=output_len,
                    request_rate=request_rate,
                    max_concurrency=max_concurrency,
                    seed=seed + run_index,
                    vllm="mock" if self.backend_name == "mock" else (self.launcher[0] if self.launcher else "vllm"),
                    tokenizer=self.model if Path(self.model).is_dir() else None,
                )
                for run_index in range(repeats)
            ]
        finally:
            replica.stop()

        command = self.serve_command(knobs, port=replica.port)
        flags = candidate_args(knobs)
        startup_s = replica.startup_s
        log_path = replica.log_path

        assert self.signer is not None
        receipts: list[ServingReceipt] = []
        for run_index, bench in enumerate(benches):
            receipt = {
                "schema": "evoserve-serving-v1",
                "attempt_id": new_attempt_id(),
                "at": utc_now(),
                "backend": self.backend_name,
                "model": self.model,
                "command": command,
                "knobs": knobs,
                "knob_digest": digest(knobs),
                "candidate_flags": flags,
                "startup_s": startup_s,
                "persistent_session": repeats > 1,
                "repeat_index": run_index,
                "repeats": repeats,
                "benchmark": bench.to_dict(),
                "log": str(log_path),
                "invariants": {
                    "model": self.model,
                    "num_prompts": num_prompts,
                    "input_len": input_len,
                    "output_len": output_len,
                    "request_rate": request_rate,
                },
            }
            receipts.append(ServingReceipt(self.signer.sign(receipt)))
        return receipts

    def start_replica(
        self,
        knobs: Mapping[str, Any] | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> Replica:
        """Launch a server and return it once it answers ``/health``."""

        knobs = dict(knobs or {})
        port = self.port or _free_port()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{new_attempt_id()}.log"
        command = self.serve_command(knobs, port=port)
        environment = dict(os.environ)
        environment.update(env or {})
        if knobs.get("dev_mode") or self.dev_mode:
            environment.setdefault("VLLM_SERVER_DEV_MODE", "1")
        log = open(log_path, "w", encoding="utf-8")
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
        )
        # The child owns its own descriptor; keeping the parent handle open
        # would leak one file per launch.
        log.close()
        started = time.monotonic()
        try:
            _wait_ready(f"http://{self.host}:{port}", process, timeout=self.start_timeout, log_path=log_path)
        except Exception:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
            raise
        return Replica(
            base_url=f"http://{self.host}:{port}",
            process=process,
            log_path=log_path,
            port=port,
            startup_s=time.monotonic() - started,
        )


@dataclasses.dataclass
class DisplayNameServer(VLLMBackend):
    """A dependency-free OpenAI-compatible server used for offline validation.

    It serves ``/health``, ``/v1/models`` and ``/v1/completions`` so the
    controller, verifier, and receipt path can be tested on a CPU-only machine.
    It is *not* an inference engine and its timings are not meaningful; it is
    only used to prove that the real-backend plumbing works end to end.
    """

    model: str = "offline-tiny"
    host: str = "127.0.0.1"
    port: int | None = None

    def serve_command(self, knobs: Mapping[str, Any], *, port: int) -> list[str]:
        return [
            sys.executable,
            "-m",
            "evoserve.serving.fake_server",
            "--model",
            self.model,
            "--host",
            self.host,
            "--port",
            str(port),
        ]

    @property
    def backend_name(self) -> str:
        return "mock"
