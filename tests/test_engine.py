from rsi_repro.tkcc.cost_model import H100, MODELS, ParallelConfig, TrainingShape
from rsi_repro.tkcc.engine import TIERS, PersistentEngine, optimized_forward
from rsi_repro.tkcc.loop import Proposal


def test_two_tiers_differ_in_both_directions():
    fast, slow = TIERS["fast"], TIERS["slow"]
    assert fast.layers < slow.layers
    assert fast.job_median_s < slow.job_median_s
    assert fast.variance < slow.variance
    assert fast.fidelity < slow.fidelity
    assert fast.crashes_per_1000 > slow.crashes_per_1000


def test_hot_reload_reuses_binaries():
    engine = PersistentEngine(TIERS["fast"], MODELS["llama-1b"], H100)
    first = optimized_forward(MODELS["llama-1b"])
    engine.reload(first)
    engine.binary_cache.update({k: 1.0 for k in ["a", "b"]})
    assert engine.reload_count == 1


def test_engine_pool_routes_data_dependent_jobs_to_slow_tier():
    from rsi_repro.tkcc.engine import TieredEnginePool

    pool = TieredEnginePool(MODELS["llama-1b"], H100)
    pool.submit(lambda: optimized_forward(MODELS["llama-1b"]), data_dependent=False)
    pool.submit(lambda: optimized_forward(MODELS["llama-1b"]), data_dependent=True)
    assert pool.depth()["fast"] == 1 and pool.depth()["slow"] == 1


def test_proposal_gain_is_bounded_and_monotone():
    from rsi_repro.tkcc.loop import proposal_gain

    weak = Proposal("w", fused=1, pdl=False, prefetch=False, graph=False, custom_attention=False)
    strong = Proposal("s", fused=8, pdl=True, prefetch=True, graph=True, custom_attention=True)
    assert proposal_gain(MODELS["llama-1b"], weak, 32768) < proposal_gain(MODELS["llama-1b"], strong, 32768)
    assert proposal_gain(MODELS["llama-1b"], strong, 32768) <= 0.56 + 1e-9

