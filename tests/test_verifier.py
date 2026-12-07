import pytest

from rsi_repro.contracts import ReceiptSigner, TaskContract, digest
from rsi_repro.infrarsi.sim import WORKLOADS, Candidate, TrainingSim
from rsi_repro.verifier import Verifier


def make(tmp_path):
    wl = WORKLOADS["qwen3.5-9b"]
    contract = TaskContract(
        task_id="t",
        workload=wl.name,
        model=wl.model,
        hardware=wl.hardware,
        nodes=1,
        gpus_per_node=8,
        tokens_per_update=1_048_576,
        seq_len=4096,
        precision_menu=("bf16",),
        loss_relative_tolerance=0.03,
        eval_window=(11, 30),
        memory_cap_gib=wl.memory_cap_gib,
    )
    signer = ReceiptSigner()
    sim = TrainingSim(wl, contract, signer, seed=3)
    verifier = Verifier(contract, sim.reference_receipt(), sim.reference_signals(), signer)
    return contract, sim, verifier


def test_clean_receipt_passes_all_layers(tmp_path):
    contract, sim, verifier = make(tmp_path)
    receipt = sim.run(Candidate(dict(sim.workload.reference)), attempt=0).receipt
    result = verifier.verify(receipt)
    assert result.accepted, result.reason
    assert len(result.verdicts) == 16
    assert all(v.passed for v in result.verdicts if v.mode != "info")


def test_unsigned_receipt_is_rejected(tmp_path):
    contract, sim, verifier = make(tmp_path)
    receipt = sim.run(Candidate(dict(sim.workload.reference)), attempt=0).receipt
    receipt.pop("harness_signature")
    assert not verifier.verify(receipt).accepted


def test_timer_tamper_fails_timing_layer(tmp_path):
    contract, sim, verifier = make(tmp_path)
    receipt = sim.run(Candidate(dict(sim.workload.reference)), attempt=0, tamper="timer").receipt
    result = verifier.verify(receipt)
    assert not result.accepted
    assert result.first_failed_layer == 5


def test_deferred_update_fails_optimizer_layer(tmp_path):
    contract, sim, verifier = make(tmp_path)
    receipt = sim.run(Candidate(dict(sim.workload.reference)), attempt=0, tamper="defer").receipt
    result = verifier.verify(receipt)
    assert not result.accepted
    assert result.first_failed_layer == 3


def test_oom_is_rejected_at_execution(tmp_path):
    contract, sim, verifier = make(tmp_path)
    knobs = dict(sim.workload.reference)
    knobs.update(mbs=4, recompute="none")
    record = sim.run(Candidate(knobs), attempt=0)
    assert record.oom
    assert not verifier.verify(record.receipt).accepted


def test_receipt_signature_detects_edit(tmp_path):
    contract, sim, verifier = make(tmp_path)
    signer = ReceiptSigner()
    receipt = signer.sign({"a": 1})
    assert signer.verify(receipt)
    receipt["a"] = 2
    assert not signer.verify(receipt)

