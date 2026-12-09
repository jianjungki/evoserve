import json
from pathlib import Path

import pytest

from evoserve.contracts import ReceiptSigner
from evoserve.serving.campaign import CampaignConfig, run_campaign
from evoserve.serving.vllm import (
    DisplayNameServer,
    VLLMBenchmark,
    VLLMBackend,
    candidate_args,
    is_omni_model,
    launch_prefix,
    load_signer,
    verify_speculative_equivalence,
)
from evoserve.serving.verify import ServingVerifier, campaign_decision


def test_candidate_args_match_vllm_flags():
    args = candidate_args(
        {
            "tensor_parallel_size": 2,
            "enable_prefix_caching": True,
            "enforce_eager": False,
        }
    )
    assert args == ["--tensor-parallel-size", "2", "--enable-prefix-caching"]


def test_unknown_knob_is_rejected():
    with pytest.raises(ValueError, match="unsupported"):
        candidate_args({"made_up_knob": 1})


def test_speculative_config_is_emitted_as_json():
    args = candidate_args(
        {"speculative_config": {"method": "mtp", "num_speculative_tokens": 2}}
    )
    assert args[0] == "--speculative-config"
    # vLLM parses this argument with json.loads; a Python repr would be invalid.
    assert json.loads(args[1]) == {"method": "mtp", "num_speculative_tokens": 2}
    assert " " not in args[1]


def test_dflash_speculative_config_keeps_draft_path():
    args = candidate_args(
        {
            "speculative_config": {
                "method": "dflash",
                "model": "/draft",
                "num_speculative_tokens": 7,
            }
        }
    )
    assert args[0] == "--speculative-config"
    payload = json.loads(args[1])
    assert payload == {
        "method": "dflash",
        "model": "/draft",
        "num_speculative_tokens": 7,
    }


@pytest.mark.parametrize("matches", [True, False])
def test_speculative_token_equivalence_checks_single_and_batched_decode(monkeypatch, matches):
    import evoserve.serving.vllm as vllm_module

    class Replica:
        base_url = "http://test"

        def stop(self):
            pass

    class Backend:
        model = "target"

        def __init__(self):
            self.configs = []

        def start_replica(self, knobs):
            self.configs.append(knobs)
            return Replica()

    def fake_tokens(base_url, model, prompt, **kwargs):
        is_speculative = "speculative_config" in backend.configs[-1]
        return [1, 2] if matches or not is_speculative else [1, 3]

    backend = Backend()
    original = vllm_module._greedy_token_ids
    monkeypatch.setattr(vllm_module, "_greedy_token_ids", fake_tokens)
    result = verify_speculative_equivalence(
        backend,
        {
            "max_num_seqs": 24,
            "speculative_config": {
                "method": "dflash", "model": "/draft", "num_speculative_tokens": 4,
                "num_speculative_tokens_per_batch_size": [[1, 8, 4], [9, 24, 0]],
            },
        },
        _cache={},
    )
    assert result["passed"] is matches
    assert result["concurrency_levels"] == [1, 4, 8, 9, 16, 24]
    assert len(result["samples"]) == 62
    assert len(backend.configs) == 2
    assert backend.configs[0] == {"max_num_seqs": 24}
    monkeypatch.setattr(vllm_module, "_greedy_token_ids", original)


def test_non_speculative_candidate_skips_token_equivalence():
    result = verify_speculative_equivalence(object(), {"max_num_seqs": 8})
    assert result == {"required": False, "passed": True, "reason": "candidate is not speculative"}


def test_skipped_speculative_validation_is_ineligible_for_promotion():
    result = verify_speculative_equivalence(object(), {"speculative_config": {"method": "mtp"}}, enabled=False)
    assert result["required"] is True and result["passed"] is False
    assert "diagnostics" in result["reason"]


def test_speculative_schedule_must_fit_max_num_seqs():
    result = verify_speculative_equivalence(
        object(),
        {
            "max_num_seqs": 8,
            "speculative_config": {
                "method": "dflash",
                "model": "/draft",
                "num_speculative_tokens": 4,
                "num_speculative_tokens_per_batch_size": [[1, 8, 4], [9, 16, 0]],
            },
        },
    )
    assert result["passed"] is False
    assert "exceeds max_num_seqs" in result["error"]


def test_multiround_report_aggregates_rounds():
    from evoserve.serving.multiround import MultiRoundReport, TurnResult

    report = MultiRoundReport(
        turns=[
            TurnResult(0, 0, 27.0, 60.0, 256, True),
            TurnResult(0, 1, 0.5, 30.0, 256, True),
            TurnResult(1, 0, 26.0, 58.0, 256, True),
            TurnResult(1, 1, 0.6, 31.0, 256, True),
            TurnResult(1, 2, 0.0, 0.0, 0, False),
        ]
    )
    payload = report.to_dict()
    assert payload["num_ok"] == 4
    assert payload["num_failed"] == 1
    assert payload["ttft_by_round_s"]["0"] == pytest.approx(26.5)
    assert payload["ttft_by_round_s"]["1"] == pytest.approx(0.55)


def test_performance_mode_is_forwarded():
    assert candidate_args({"performance_mode": "throughput"}) == [
        "--performance-mode",
        "throughput",
    ]


def test_omni_requires_explicit_flag():
    backend = VLLMBackend(model="Qwen/Qwen3-Omni-30B-A3B")
    assert is_omni_model("Qwen/Qwen3-Omni-30B-A3B")
    with pytest.raises(ValueError, match="omni"):
        backend.serve_command({}, port=8000)
    command = backend.serve_command({"omni": True}, port=8000)
    assert "--omni" in command


def test_launch_prefix_maps_omni_to_vllm():
    assert launch_prefix("omni") == ("vllm",)
    assert launch_prefix("mock")[1] == "-m"


def test_vllm_json_fields_are_parsed_like_v034():
    payload = {
        "duration": 4.0,
        "completed": 2,
        "failed": 0,
        "total_input_tokens": 100,
        "total_output_tokens": 20,
        "request_throughput": 0.5,
        "output_throughput": 5.0,
        "mean_ttft_ms": 12.0,
        "mean_tpot_ms": 3.0,
        "mean_e2el_ms": 40.0,
        "ttfts": [10.0, 14.0],
        "itls": [[2.0, 2.0], [3.0, 3.0, 3.0]],
        "latencies": [0.05, 0.06],
    }
    bench = VLLMBenchmark.from_json(payload)
    assert bench.total_input == 100
    assert bench.total_output == 20
    assert bench.itls[1] == (3.0, 3.0, 3.0)
    assert bench.e2els_s == (0.05, 0.06)


def test_benchmark_without_mean_e2el_uses_latencies():
    """vLLM 0.35 dropped ``mean_e2el_ms``; the receipt must still parse."""

    payload = {
        "duration": 4.0,
        "completed": 2,
        "failed": 0,
        "total_input_tokens": 100,
        "total_output_tokens": 20,
        "request_throughput": 0.5,
        "output_throughput": 5.0,
        "mean_ttft_ms": 12.0,
        "mean_tpot_ms": 3.0,
        "ttfts": [10.0, 14.0],
        "itls": [[2.0, 2.0], [3.0, 3.0, 3.0]],
        "latencies": [0.05, 0.06],
    }
    bench = VLLMBenchmark.from_json(payload)
    assert bench.mean_e2el_ms == 55.0
    assert bench.e2els_s == (0.05, 0.06)


def test_mock_backend_cannot_pass_real_verification(tmp_path):
    signer = ReceiptSigner()
    receipt = DisplayNameServer(model="tiny", log_dir=tmp_path / "logs", signer=signer).run(
        {}, num_prompts=2, input_len=8, output_len=4
    ).receipt
    verifier = ServingVerifier(
        model="tiny",
        expected_knobs={},
        input_len=8,
        output_len=4,
        num_prompts=2,
        signer=signer,
    )
    result = verifier.verify(receipt)
    assert not result.accepted
    assert result.first_failed_layer == 1
    assert result.verdicts[0].invariant_id == "real_backend"


def test_real_verification_passes_a_signed_consistent_receipt(tmp_path):
    signer = ReceiptSigner()
    receipt = DisplayNameServer(model="tiny", log_dir=tmp_path / "logs", signer=signer).run(
        {"max_num_seqs": 8}, num_prompts=2, input_len=8, output_len=4
    ).receipt
    receipt["backend"] = "vllm"
    receipt = signer.sign({k: v for k, v in receipt.items() if k != "harness_signature"})
    verifier = ServingVerifier(
        model="tiny",
        expected_knobs={"max_num_seqs": 8},
        input_len=8,
        output_len=4,
        num_prompts=2,
        signer=signer,
    )
    assert verifier.verify(receipt).accepted


def test_tampered_receipt_is_rejected(tmp_path):
    signer = ReceiptSigner()
    receipt = DisplayNameServer(model="tiny", log_dir=tmp_path / "logs", signer=signer).run(
        {}, num_prompts=2, input_len=8, output_len=4
    ).receipt
    receipt["benchmark"]["mean_tpot_ms"] = 0.001
    verifier = ServingVerifier(
        model="tiny",
        expected_knobs={},
        input_len=8,
        output_len=4,
        num_prompts=2,
        signer=signer,
        require_real_backend=False,
    )
    assert not verifier.verify(receipt).accepted


def test_gain_below_noise_does_not_promote():
    baseline = {"benchmark": {"mean_tpot_ms": 10.0}}
    receipts = [
        {
            "knobs": {},
            "benchmark": {
                "mean_tpot_ms": 10.5,
                "mean_ttft_ms": 5.0,
                "output_throughput": 1.0,
                "itls": [[0.0105, 0.0105]],
            },
        }
        for _ in range(3)
    ]
    decision = campaign_decision(receipts, baseline=baseline, min_relative_gain=0.02)
    assert not decision["promote"]


def _rows(*, tpot, ttft, tps, n=3):
    return [
        {
            "knobs": {},
            "benchmark": {
                "mean_tpot_ms": tpot,
                "mean_ttft_ms": ttft,
                "output_throughput": tps,
                "itls": [[tpot / 1000.0] * 4],
            },
        }
        for _ in range(n)
    ]


def test_batching_promotes_on_throughput_not_tpot():
    """max_num_seqs doubles throughput for ~3% TPOT: it must still promote."""

    baseline = {
        "benchmark": {
            "mean_tpot_ms": 29.0,
            "mean_ttft_ms": 14500.0,
            "output_throughput": 33.4,
        }
    }
    decision = campaign_decision(
        _rows(tpot=29.9, ttft=7200.0, tps=63.5), baseline=baseline, min_relative_gain=0.02
    )
    assert decision["promote"]
    assert decision["objective"] == "throughput"
    assert decision["throughput_gain"] > 0.8
    assert decision["tpot_gain"] < 0.05
    assert "throughput" in decision["reason"]


def test_throughput_cannot_buy_a_latency_blowup():
    baseline = {
        "benchmark": {
            "mean_tpot_ms": 29.0,
            "mean_ttft_ms": 14500.0,
            "output_throughput": 33.4,
        }
    }
    decision = campaign_decision(
        _rows(tpot=40.0, ttft=7200.0, tps=90.0), baseline=baseline, min_relative_gain=0.02
    )
    assert not decision["promote"]
    assert "TPOT" in decision["reason"]


def test_end_to_end_mock_campaign(tmp_path):
    signer = ReceiptSigner()
    base = DisplayNameServer(model="tiny", log_dir=tmp_path / "logs", signer=signer).run(
        {}, num_prompts=4, input_len=8, output_len=4
    )
    config = CampaignConfig(
        model="tiny",
        baseline=base.receipt,
        candidates=[{"max_num_seqs": 8}],
        num_prompts=4,
        input_len=8,
        output_len=4,
        repeats=2,
        launcher=("mock",),
        out=tmp_path / "out",
    )
    payload = run_campaign(config, signer=signer)
    assert payload["schema"] == "evoserve-serving-campaign-v1"
    assert payload["candidates"][0]["verified"]
    saved = json.loads(Path(payload["out"]).read_text(encoding="utf-8"))
    assert saved["candidates"][0]["decision"]["baseline_tpot_ms"] > 0


def test_persistent_signer_is_stable(tmp_path):
    path = tmp_path / "key"
    first = load_signer(path)
    second = load_signer(path)
    receipt = first.sign({"schema": "x"})
    assert second.verify(receipt)
    assert first.key_id == second.key_id


def test_campaign_candidate_inherits_baseline_knobs(tmp_path):
    """A candidate edits the baseline launch; it does not replace it."""

    signer = ReceiptSigner()
    base = DisplayNameServer(model="tiny", log_dir=tmp_path / "logs", signer=signer).run(
        {"language_model_only": True, "served_model_name": "tiny-served"},
        num_prompts=4,
        input_len=8,
        output_len=4,
    )
    config = CampaignConfig(
        model="tiny",
        baseline=base.receipt,
        candidates=[{"max_num_seqs": 8}],
        num_prompts=4,
        input_len=8,
        output_len=4,
        repeats=2,
        launcher=("mock",),
        out=tmp_path / "out",
    )
    payload = run_campaign(config, signer=signer)
    knobs = payload["candidates"][0]["knobs"]
    assert knobs["language_model_only"] is True
    assert knobs["served_model_name"] == "tiny-served"
    assert knobs["max_num_seqs"] == 8


def test_campaign_records_launch_failure_without_losing_other_arms(tmp_path, monkeypatch):
    signer = ReceiptSigner()
    base = DisplayNameServer(model="tiny", log_dir=tmp_path / "logs", signer=signer).run(
        {}, num_prompts=4, input_len=8, output_len=4
    )
    config = CampaignConfig(
        model="tiny",
        baseline=base.receipt,
        candidates=[{"max_num_seqs": 2}, {"max_num_seqs": 8}],
        num_prompts=4,
        input_len=8,
        output_len=4,
        repeats=2,
        launcher=("mock",),
        out=tmp_path / "out",
    )
    from evoserve.serving import campaign as campaign_module

    original = campaign_module.VLLMBackend.run_repeated

    def flaky(backend, knobs, **kwargs):
        if knobs.get("max_num_seqs") == 2:
            from evoserve.serving.vllm import ServingError

            raise ServingError("simulated OOM")
        return original(backend, knobs, **kwargs)

    monkeypatch.setattr(campaign_module.VLLMBackend, "run_repeated", flaky)
    payload = run_campaign(config, signer=signer)
    assert len(payload["candidates"]) == 2
    assert "simulated OOM" in payload["candidates"][0]["decision"]["reason"]
    assert payload["candidates"][1]["receipts"]


def test_campaign_requires_persistent_signer(tmp_path):
    base = DisplayNameServer(model="tiny", log_dir=tmp_path / "logs", signer=load_signer(tmp_path / "key")).run(
        {}, num_prompts=2, input_len=8, output_len=4
    )
    config = CampaignConfig(
        model="tiny",
        baseline=base.receipt,
        candidates=[{"max_num_seqs": 8}],
        num_prompts=2,
        input_len=8,
        output_len=4,
        repeats=2,
        launcher=("mock",),
        out=tmp_path / "out",
    )
    with pytest.raises(ValueError, match="persistent signer"):
        run_campaign(config)
