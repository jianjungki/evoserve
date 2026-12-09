import json
import sys
from pathlib import Path

import pytest

from evoserve.contracts import ReceiptSigner, digest
from evoserve.serving import evolution as evolution_module
from evoserve.serving.model_spec import builtin_model_spec, layout_to_knobs
from evoserve.serving.proposals import (
    ProposalError,
    load_proposals,
    parse_proposals,
    run_proposal_command,
)
from evoserve.serving.evolution import EvolutionConfig, build_candidates, run_evolution_campaign
from evoserve.serving.vllm import DisplayNameServer, candidate_args, load_signer
from evoserve.tkcc.cost_model import ParallelConfig


def _receipt(*, signer, model, knobs, tpot, ttft=10.0, num_prompts=4):
    benchmark = {
        "duration": 1.0,
        "completed": num_prompts,
        "failed": 0,
        "total_input_tokens": num_prompts * 8,
        "total_output_tokens": num_prompts * 4,
        "request_throughput": float(num_prompts),
        "output_throughput": float(num_prompts * 4),
        "mean_ttft_ms": ttft,
        "mean_tpot_ms": tpot,
        "mean_e2el_ms": ttft + 4 * tpot,
        "ttfts": [ttft] * num_prompts,
        "itls": [[tpot, tpot, tpot] for _ in range(num_prompts)],
        "latencies": [0.01] * num_prompts,
    }
    body = {
        "schema": "evoserve-serving-v1",
        "backend": "vllm",
        "model": model,
        "command": ["vllm", "serve", model],
        "knobs": dict(knobs),
        "knob_digest": digest(knobs),
        "candidate_flags": candidate_args(knobs),
        "benchmark": benchmark,
        "invariants": {
            "model": model,
            "num_prompts": num_prompts,
            "input_len": 8,
            "output_len": 4,
            "request_rate": "inf",
        },
    }
    return signer.sign(body)


class ScriptedBackend:
    """Deterministic stand-in for the vLLM process boundary."""

    def __init__(self, *, signer, model, schedule, num_prompts=4):
        self.signer = signer
        self.model = model
        self.schedule = schedule
        self.num_prompts = num_prompts
        self.calls = []
        self.invocations: dict[str, int] = {}

    def run_repeated(self, knobs, *, repeats, **_ignored):
        key = digest(knobs)
        call_index = self.invocations.get(key, 0)
        self.invocations[key] = call_index + 1
        value = self.schedule[key]
        self.calls.append((key, call_index, dict(knobs)))
        from evoserve.serving.vllm import ServingReceipt

        if isinstance(value, (list, tuple)):
            values = [float(value[min(call_index, len(value) - 1)])] * repeats
        else:
            values = [float(value)] * repeats
        return [
            ServingReceipt(
                _receipt(
                    signer=self.signer,
                    model=self.model,
                    knobs=knobs,
                    tpot=tpot,
                    num_prompts=self.num_prompts,
                )
            )
            for tpot in values
        ]


def test_proposals_parse_and_reject_duplicates():
    proposals = parse_proposals(
        [
            {"id": "a", "hypothesis": "cache", "knobs": {"enable_prefix_caching": True}},
            {"knobs": {"max_num_seqs": 32}},
        ]
    )
    assert proposals[0].proposal_id == "a"
    assert proposals[1].proposal_id == "proposal-001"
    with pytest.raises(ProposalError, match="duplicate"):
        parse_proposals([{"id": "a"}, {"id": "a"}])


def test_proposal_file_and_external_command(tmp_path):
    path = tmp_path / "proposals.json"
    path.write_text(json.dumps({"proposals": [{"id": "file", "knobs": {"dtype": "bfloat16"}}]}), encoding="utf-8")
    assert load_proposals(path)[0].proposal_id == "file"

    script = tmp_path / "agent.py"
    script.write_text(
        "import json, sys\n"
        "print(json.dumps([{'id': 'cmd', 'knobs': {'max_num_seqs': 16}}]))\n",
        encoding="utf-8",
    )
    proposals = run_proposal_command(f'"{sys.executable}" "{script}"', {"model": "tiny"})
    assert proposals[0].proposal_id == "cmd"
    assert proposals[0].knobs == {"max_num_seqs": 16}


def test_proposal_accepts_structured_speculative_config():
    proposals = parse_proposals(
        [
            {
                "id": "mtp",
                "knobs": {
                    "max_num_seqs": 4,
                    "speculative_config": {"method": "mtp", "num_speculative_tokens": 2},
                },
            }
        ]
    )
    assert proposals[0].knobs["speculative_config"] == {
        "method": "mtp",
        "num_speculative_tokens": 2,
    }
    with pytest.raises(ProposalError, match="must be a JSON object"):
        parse_proposals([{"id": "bad", "knobs": {"speculative_config": "mtp"}}])
    with pytest.raises(ProposalError, match="must be a JSON scalar"):
        parse_proposals(
            [{"id": "nested", "knobs": {"speculative_config": {"deep": {"x": 1}}}}]
        )


def test_proposal_accepts_validated_dynamic_speculative_schedule():
    proposals = parse_proposals(
        [
            {
                "id": "dflash-adaptive",
                "knobs": {
                    "speculative_config": {
                        "method": "dflash",
                        "model": "/draft",
                        "num_speculative_tokens": 4,
                        "num_speculative_tokens_per_batch_size": [[1, 8, 4], [9, 16, 0]],
                    }
                },
            }
        ]
    )
    assert proposals[0].knobs["speculative_config"]["num_speculative_tokens_per_batch_size"] == [
        [1, 8, 4],
        [9, 16, 0],
    ]


@pytest.mark.parametrize(
    "schedule",
    [
        [[2, 8, 4]],
        [[1, 8, 4], [8, 12, 0]],
        [[1, 8, -1]],
        [[1, 8, True]],
    ],
)
def test_proposal_rejects_invalid_dynamic_speculative_schedule(schedule):
    with pytest.raises(ProposalError):
        parse_proposals(
            [
                {
                    "id": "bad-schedule",
                    "knobs": {
                        "speculative_config": {
                            "method": "dflash",
                            "num_speculative_tokens": 4,
                            "num_speculative_tokens_per_batch_size": schedule,
                        }
                    },
                }
            ]
        )


def test_qwen38_spec_seeds_are_legal():
    spec = builtin_model_spec("qwen3.8-27b")
    assert spec.layers == 64 and spec.global_layers == 16
    assert layout_to_knobs(ParallelConfig(tp=2, ep=1, dp=1), spec) == {
        "tensor_parallel_size": 2
    }


def test_each_manual_seed_becomes_its_own_candidate(monkeypatch, tmp_path):
    """Two --manual-seed flags must not be merged into one layout."""

    from evoserve import cli
    from evoserve.serving.evolution import EvolutionConfig

    captured = {}

    def fake_config_from_cli(**kwargs):
        captured.update(kwargs)
        return EvolutionConfig(model="tiny", baseline={"knobs": {}}, out=tmp_path)

    def fake_run(config, *, signer):
        return {
            "model": config.model,
            "selected": None,
            "promoted": False,
            "promotion_reason": "test",
            "out": str(tmp_path),
        }

    monkeypatch.setattr("evoserve.serving.evolution.config_from_cli", fake_config_from_cli)
    monkeypatch.setattr("evoserve.serving.evolution.run_evolution_campaign", fake_run)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"knobs": {}, "benchmark": {}}), encoding="utf-8")

    assert cli.main(
        [
            "evolve",
            "--model",
            "tiny",
            "--baseline",
            str(baseline),
            "--manual-seed",
            "enable_prefix_caching=true",
            "--manual-seed",
            "max_num_seqs=2",
            "--out",
            str(tmp_path / "out"),
            "--key",
            str(tmp_path / "key"),
        ]
    ) == 0
    proposals = captured["proposals"]
    assert len(proposals) == 2
    assert {p.proposal_id for p in proposals} == {
        "manual-seed-enable-prefix-caching-true",
        "manual-seed-max-num-seqs-2",
    }
    assert [p.knobs for p in proposals] == [
        {"enable_prefix_caching": True},
        {"max_num_seqs": 2},
    ]


def test_tkcc_multistart_prefers_agent_then_tpm():
    from evoserve.serving.proposals import AgentProposal

    config = EvolutionConfig(
        model="tiny",
        baseline={"knobs": {}},
        proposals=[AgentProposal("agent", {"enable_prefix_caching": True})],
        model_spec=builtin_model_spec("llama-1b"),
        gpus=8,
        max_candidates=8,
        explores=1,
    )
    seeds = build_candidates(config)
    assert seeds[0].origin == "agent"
    tkcc = [seed for seed in seeds if seed.origin == "tkcc"]
    assert tkcc and all(a.tpm >= b.tpm for a, b in zip(tkcc, tkcc[1:]))
    assert seeds[-1].origin == "exploration"


def test_dense_model_rejects_expert_parallel():
    spec = builtin_model_spec("llama-1b")
    from evoserve.tkcc.cost_model import ParallelConfig

    with pytest.raises(ValueError, match="dense"):
        layout_to_knobs(ParallelConfig(tp=1, ep=2, dp=1), spec)


def test_tkcc_expert_parallel_folds_into_vllm_dp_world():
    spec = builtin_model_spec("glm-5.3")
    from evoserve.tkcc.cost_model import ParallelConfig

    knobs = layout_to_knobs(ParallelConfig(tp=2, ep=8, dp=2), spec)
    assert knobs == {
        "tensor_parallel_size": 2,
        "data_parallel_size": 16,
        "enable_expert_parallel": True,
    }


def test_tkcc_seed_equal_to_baseline_is_dropped():
    """A TP1 start legalises to the frozen baseline; re-measuring it is waste."""

    frozen = {"tensor_parallel_size": 1, "max_num_seqs": 1}
    config = EvolutionConfig(
        model="tiny",
        baseline={"knobs": dict(frozen)},
        proposals=[],
        model_spec=builtin_model_spec("qwen3.8-27b"),
        gpus=1,
        max_candidates=8,
        explores=1,
    )
    seeds = build_candidates(config)
    assert seeds, "dropping the duplicate must not remove every candidate"
    assert all(seed.knobs != frozen for seed in seeds)
    assert all(
        seed.origin != "tkcc" or seed.knobs.get("tensor_parallel_size") != 1
        for seed in seeds
    )


def test_cli_offers_every_serving_spec():
    """argparse choices must not drift from the specs the loader accepts."""

    from evoserve.cli import main
    from evoserve.serving.model_spec import BUILTIN_SERVING_SPECS

    with pytest.raises(SystemExit) as exc:
        main(["evolve", "--model", "tiny", "--baseline", "missing.json", "--builtin-model", "__probe__"])
    assert exc.value.code == 2
    for key in BUILTIN_SERVING_SPECS:
        assert builtin_model_spec(key).name


def _run_scripted(tmp_path, monkeypatch, schedule, *, experience=None):
    signer = ReceiptSigner()
    model = "tiny"
    baseline = _receipt(signer=signer, model=model, knobs={}, tpot=10.0)
    from evoserve.serving.proposals import AgentProposal

    config = EvolutionConfig(
        model=model,
        baseline=baseline,
        proposals=[AgentProposal("cache", {"enable_prefix_caching": True}, "prefix cache cuts TTFT")],
        num_prompts=4,
        input_len=8,
        output_len=4,
        repeats=2,
        final_repeats=2,
        max_candidates=1,
        explores=0,
        launcher=("vllm",),
        out=tmp_path / "out",
        experience=experience,
    )
    backend = ScriptedBackend(signer=signer, model=model, schedule=schedule)
    monkeypatch.setattr(evolution_module, "_backend", lambda *args, **kwargs: backend)
    return run_evolution_campaign(config, signer=signer), backend, config


def test_rsi_requires_fresh_final_retest_and_updates_models(tmp_path, monkeypatch):
    experience = tmp_path / "experience.json"
    payload, backend, config = _run_scripted(
        tmp_path,
        monkeypatch,
        {digest({"enable_prefix_caching": True}): 5.0},
        experience=experience,
    )
    key = digest({"enable_prefix_caching": True})
    assert [row[1] for row in backend.calls if row[0] == key] == [0, 1]
    assert payload["final_retest"]["fresh_process"] is True
    assert payload["promoted"] is True
    assert payload["winner"]["id"] == "cache"
    assert payload["candidates"][0]["model_updated"] is True
    assert payload["time_model"]["n_observations"] == 1
    assert payload["experience"]["observations"] == 1
    assert experience.exists()


def test_failed_final_retest_cannot_win(tmp_path, monkeypatch):
    payload, _, _ = _run_scripted(
        tmp_path,
        monkeypatch,
        {digest({"enable_prefix_caching": True}): [5.0, 11.0]},
    )
    assert payload["selected"]["id"] == "cache"
    assert payload["final_retest"]["verified"] is True
    assert payload["final_retest"]["decision"]["promote"] is False
    assert payload["promoted"] is False
    assert payload["winner"] is None


def test_mock_campaign_never_authorizes_promotion(tmp_path):
    signer = load_signer(tmp_path / "key")
    baseline = DisplayNameServer(model="tiny", log_dir=tmp_path / "logs", signer=signer).run(
        {}, num_prompts=2, input_len=8, output_len=4
    )
    from evoserve.serving.proposals import AgentProposal

    config = EvolutionConfig(
        model="tiny",
        baseline=baseline.receipt,
        proposals=[AgentProposal("cache", {"max_num_seqs": 8})],
        num_prompts=2,
        input_len=8,
        output_len=4,
        repeats=2,
        max_candidates=1,
        explores=0,
        launcher=("mock",),
        out=tmp_path / "out",
    )
    payload = run_evolution_campaign(config, signer=signer)
    assert payload["backend"] == "mock"
    assert payload["promotion_authorized"] is False
    assert payload["promoted"] is False
    assert payload["selected"] is None

