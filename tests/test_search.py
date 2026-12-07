import math
import statistics

from rsi_repro.experiments import contract_for
from rsi_repro.infrarsi.experience import seed_bank_from_table
from rsi_repro.infrarsi.search import SearchConfig, run_campaign
from rsi_repro.infrarsi.sim import WORKLOADS


def test_campaign_reaches_paper_scale_on_llama_workhorse():
    wl = WORKLOADS["qwen3.5-9b"]
    result = run_campaign(wl, contract_for(wl), config=SearchConfig(budget_trials=16, seed=7))
    assert result.speedup > 1.5
    assert result.mfu_to > 38.0


def test_every_accepted_trial_is_verified():
    wl = WORKLOADS["gemma-4-26b-a4b"]
    result = run_campaign(wl, contract_for(wl), config=SearchConfig(budget_trials=14, seed=5))
    for trial in result.trials:
        if trial.accepted:
            assert trial.reason == "verified"


def test_memory_cliff_is_recovered_by_bundle_completion():
    wl = WORKLOADS["gemma-4-26b-a4b"]
    result = run_campaign(wl, contract_for(wl), config=SearchConfig(budget_trials=14, seed=7))
    assert result.speedup > 2.0
    assert any("bundle" in note or "high-upside" in note for note in result.notes)


def test_experience_transfer_helps_or_matches_cold_start():
    wl = WORKLOADS["qwen3.5-9b"]
    contract = contract_for(wl)
    cold = run_campaign(wl, contract, config=SearchConfig(budget_trials=12, seed=3, experience_retrieval="none"))
    warm = run_campaign(wl, contract, config=SearchConfig(budget_trials=12, seed=3), bank=seed_bank_from_table())
    assert warm.speedup >= cold.speedup - 0.05


def test_search_is_deterministic_for_a_seed():
    wl = WORKLOADS["qwen3.5-35b-a3b"]
    contract = contract_for(wl)
    a = run_campaign(wl, contract, config=SearchConfig(budget_trials=10, seed=9))
    b = run_campaign(wl, contract, config=SearchConfig(budget_trials=10, seed=9))
    assert [t.candidate.signature for t in a.trials] == [t.candidate.signature for t in b.trials]


def test_contrarian_probe_recovers_a_vetoed_high_impact_knob():
    """Sec. 4.2: a zero-shot prior that vetoes compile must not hide its +55%."""
    import math

    from rsi_repro.contracts import ReceiptSigner
    from rsi_repro.infrarsi.search import CompositionalSearch
    from rsi_repro.verifier import Verifier

    wl = WORKLOADS["gemma-4-26b-a4b"]
    contract = contract_for(wl)
    signer = ReceiptSigner()
    from rsi_repro.infrarsi.sim import TrainingSim

    sim = TrainingSim(wl, contract, signer, seed=7)
    verifier = Verifier(contract, sim.reference_receipt(), sim.reference_signals(), signer)
    prior = {"compile=on": math.log(1.02), "nccl_channels=32": math.log(0.99), "fp8=on": -0.02}
    search = CompositionalSearch(wl, contract, sim, verifier,
                                 config=SearchConfig(budget_trials=18, seed=7), llm_prior=prior)
    result = search.run()
    assert result.speedup > 2.0
    assert result.best.candidate.knobs.get("compile") is True

