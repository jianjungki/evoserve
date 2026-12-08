import types

import pytest

from evoserve import cli as cli_module
from evoserve.serving import evolution as evolution_module
from evoserve.tkcc.cost_model import (
    B200,
    GB300,
    H100,
    HARDWARE,
    L20,
    MODELS,
    CostModel,
    ParallelConfig,
    TrainingShape,
)


def test_weights_are_sane():
    cost = CostModel(MODELS["llama-1b"], H100, TrainingShape(1, 32768, 1024))
    assert 1.0 < cost.weights_gib() < 5.0


def test_tp_must_divide_heads():
    cost = CostModel(MODELS["glm-5.3"], B200, TrainingShape(1, 4096, 512))
    assert not cost.estimate(ParallelConfig(tp=5, ep=1, dp=1, cp=1)).feasible


def test_memory_capacity_bounds_concurrency():
    cost = CostModel(MODELS["kimi-k3"], B200, TrainingShape(1, 8192, 512))
    assert cost.concurrency(ParallelConfig(tp=1, ep=1, dp=1, cp=1)) == 0
    assert cost.concurrency(ParallelConfig(tp=8, ep=8, dp=1, cp=1)) > 0


def test_rank_is_sorted_and_nonempty():
    cost = CostModel(MODELS["glm-5.3"], B200, TrainingShape(1, 4096, 512))
    ranked = cost.rank(5)
    assert ranked
    assert ranked[0].tpm >= ranked[-1].tpm


def test_more_parallelism_is_not_always_better():
    cost = CostModel(MODELS["llama-1b"], H100, TrainingShape(1, 32768, 1024))
    tp1 = cost.estimate(ParallelConfig(tp=1, ep=1, dp=8, cp=1))
    tp8 = cost.estimate(ParallelConfig(tp=8, ep=1, dp=1, cp=1))
    assert tp1.feasible and tp8.feasible
    assert tp1.tpm != tp8.tpm


def test_large_models_rank_on_single_and_multi_node_layouts():
    """355B/1T models must be placeable; layout is not limited to one node."""
    for hardware in (B200, GB300):
        cost = CostModel(MODELS["kimi-k3"], hardware, TrainingShape(1, 8192, 512))
        ranked = cost.rank(5)
        assert ranked, hardware.name
        assert all(item.feasible for item in ranked)


def test_l20_is_selectable_as_a_real_sku():
    """The cluster reports its accelerators as L20; a campaign must name that SKU."""
    assert HARDWARE["L20"] is L20
    assert L20.hbm_gib == 48.0
    cost = CostModel(MODELS["llama-1b"], L20, TrainingShape(1, 4096, 256))
    ranked = cost.rank(3)
    assert ranked and all(item.feasible for item in ranked)


def test_cli_accepts_every_sku_the_cost_model_offers(monkeypatch):
    """A SKU added to HARDWARE must not be rejected by argparse."""
    seen = {}

    def fake_config_from_cli(**kwargs):
        return types.SimpleNamespace(hardware=kwargs["hardware"])

    def fake_run(config, signer=None):
        seen["hardware"] = config.hardware
        return {
            "model": "m",
            "selected": None,
            "promoted": False,
            "promotion_reason": "stub",
            "out": "o",
        }

    # `main` re-imports these names from the evolution module on every call.
    monkeypatch.setattr(evolution_module, "config_from_cli", fake_config_from_cli)
    monkeypatch.setattr(evolution_module, "run_evolution_campaign", fake_run)

    for name in sorted(HARDWARE):
        cli_module.main(
            ["evolve", "--model", "m", "--hardware", name, "--out", "o", "--baseline", "b"]
        )
        assert seen["hardware"] == name

    with pytest.raises(SystemExit):
        cli_module.main(["evolve", "--model", "m", "--hardware", "not-a-gpu", "--out", "o"])

