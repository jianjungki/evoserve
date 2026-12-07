import math

import numpy as np

from rsi_repro.infrarsi.models import CholeskyTimeModel, TobitMemoryLedger


def test_cholesky_posterior_shrinks_uncertainty():
    model = CholeskyTimeModel(["compile=on", "mbs=2"], noise_sd=0.02)
    before = model.predict(["compile=on"])[1]
    for _ in range(6):
        model.add(["compile=on"], math.log(1.2), weight=4.0)
    after = model.predict(["compile=on"])[1]
    assert after < before
    mean, _ = model.predict(["compile=on"])
    assert 0.10 < mean < 0.30


def test_cholesky_prior_variance_floor():
    model = CholeskyTimeModel(["tp=8"], prior_mean={"tp=8": 0.01}, prior_sd={"tp=8": 0.0})
    idx = model.vocabulary.index("tp=8") + 1
    assert model.prior_sd[idx] >= max(0.02, 0.5 * abs(0.01))


def test_tobit_right_censoring_raises_prediction():
    ledger = TobitMemoryLedger(["mbs=4"], base_gib=40.0, card_gib=78.0)
    before = ledger.predict(["mbs=4"])[0]
    ledger.add([], "exact", 40.0)
    ledger.add(["mbs=4"], "right_censored", 95.0)
    after = ledger.predict(["mbs=4"])[0]
    assert after > before
    assert ledger.feasibility(["mbs=4"]) < 0.5


def test_tobit_exact_observation_fits():
    ledger = TobitMemoryLedger(["liger=off"], base_gib=100.0, card_gib=140.0, prior_gib={"liger=off": -14.0})
    ledger.add([], "exact", 100.0)
    ledger.add(["liger=off"], "exact", 86.0)
    mean, _ = ledger.predict(["liger=off"])
    assert abs(mean - 86.0) < 6.0

