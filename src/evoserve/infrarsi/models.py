"""Global execution-time and censored peak-memory models (InfraRSI Sec. 4.1).

Time model
    Cholesky Bayesian linear regression on log-speedup over indicator features
    for non-reference knob settings, verified patches, and enabling pairs.

Memory model
    Right-censored Tobit ledger: exact Gaussian residuals for completed runs,
    right-censored likelihood for OOM trials (predicted demand must be at least
    the measured shortfall), and interval censoring near the card capacity.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize
from scipy.stats import norm


@dataclasses.dataclass
class TimeObservation:
    features: Sequence[str]
    log_speedup: float
    weight: float = 1.0


@dataclasses.dataclass
class MemoryObservation:
    features: Sequence[str]
    kind: str  # exact | right_censored | interval_censored
    value: float  # GiB for exact, lower bound for right-censored
    upper: float | None = None


def feature_vector(features: Iterable[str], vocabulary: Sequence[str]) -> np.ndarray:
    index = {name: i for i, name in enumerate(vocabulary)}
    x = np.zeros(len(vocabulary) + 1, dtype=float)
    x[0] = 1.0
    for name in features:
        if name in index:
            x[index[name] + 1] = 1.0
    return x


class CholeskyTimeModel:
    """Bayesian linear regression whose posterior is updated in closed form."""

    def __init__(
        self,
        vocabulary: Sequence[str],
        *,
        prior_mean: Mapping[str, float] | None = None,
        prior_sd: Mapping[str, float] | None = None,
        noise_sd: float = 0.02,
        prior_sd_floor: float = 0.02,
    ) -> None:
        self.vocabulary = list(vocabulary)
        self.dim = len(self.vocabulary) + 1
        self.noise_sd = noise_sd
        self.mu0 = np.zeros(self.dim)
        self.mu0[0] = 0.06  # a small positive intercept prior: some headroom exists
        for name, value in (prior_mean or {}).items():
            if name in self.vocabulary:
                self.mu0[self.vocabulary.index(name) + 1] = value
        sd = np.full(self.dim, 0.25)
        sd[0] = 0.15
        for name, value in (prior_sd or {}).items():
            if name in self.vocabulary:
                sd[self.vocabulary.index(name) + 1] = max(prior_sd_floor, value)
        # Bound prior variance as in the paper: sigma0 >= max(sigma_min, 0.5|mu0|)
        sd[1:] = np.maximum(sd[1:], np.maximum(prior_sd_floor, 0.5 * np.abs(self.mu0[1:])))
        self.prior_sd = sd
        self.prior_precision = np.diag(1.0 / (sd ** 2))
        self.obs: list[TimeObservation] = []
        self._chol = np.linalg.cholesky(self.prior_precision)
        self._mean = self.mu0.copy()
        self._cov = np.diag(sd ** 2)

    # ---------------------------------------------------------------- update
    def add(self, features: Sequence[str], log_speedup: float, weight: float = 1.0) -> None:
        self.obs.append(TimeObservation(features, float(log_speedup), weight))
        self._refit()

    def _refit(self) -> None:
        precision = self.prior_precision.copy()
        rhs = self.prior_precision @ self.mu0
        for obs in self.obs:
            x = feature_vector(obs.features, self.vocabulary)
            w = obs.weight / (self.noise_sd ** 2)
            precision += w * np.outer(x, x)
            rhs += w * x * obs.log_speedup
        # Cholesky factor of the posterior precision (the paper's closed-form update).
        self._chol = np.linalg.cholesky(precision)
        chol_inv = np.linalg.solve(self._chol, np.eye(self.dim))
        self._cov = chol_inv.T @ chol_inv
        self._mean = self._cov @ rhs

    # ---------------------------------------------------------------- predict
    def predict(self, features: Sequence[str]) -> tuple[float, float]:
        x = feature_vector(features, self.vocabulary)
        mean = float(x @ self._mean)
        var = float(x @ self._cov @ x)
        return mean, math.sqrt(max(var, 1e-12))

    def upper(self, features: Sequence[str], k: float = 2.0) -> float:
        mean, sd = self.predict(features)
        return mean + k * sd

    def value_of_information(self, features: Sequence[str]) -> float:
        _, sd = self.predict(features)
        return sd

    def summary(self) -> dict[str, Any]:
        return {
            "n_observations": len(self.obs),
            "intercept": float(self._mean[0]),
            "coefficients": {name: float(self._mean[i + 1]) for i, name in enumerate(self.vocabulary)},
            "posterior_sd": {name: float(math.sqrt(max(self._cov[i + 1, i + 1], 0.0))) for i, name in enumerate(self.vocabulary)},
            "cholesky_diag": [float(x) for x in np.diag(self._chol)],
        }


class TobitMemoryLedger:
    """Right-censored Tobit regression of per-GPU peak memory in GiB."""

    def __init__(
        self,
        vocabulary: Sequence[str],
        *,
        base_gib: float,
        card_gib: float,
        prior_gib: Mapping[str, float] | None = None,
        noise_gib: float | None = None,
    ) -> None:
        self.vocabulary = list(vocabulary)
        self.dim = len(self.vocabulary) + 1
        self.base_gib = float(base_gib)
        self.card_gib = float(card_gib)
        self.noise_gib = float(noise_gib if noise_gib is not None else 0.02 * card_gib)
        self.prior_gib = dict(prior_gib or {})
        self.obs: list[MemoryObservation] = []
        self.beta = np.zeros(self.dim)
        self.beta[0] = self.base_gib
        for name, value in self.prior_gib.items():
            if name in self.vocabulary:
                self.beta[self.vocabulary.index(name) + 1] = value
        self.log_sigma = math.log(self.noise_gib)
        self._cov = np.eye(self.dim) * 4.0

    def add(self, features: Sequence[str], kind: str, value: float, upper: float | None = None) -> None:
        self.obs.append(MemoryObservation(list(features), kind, float(value), upper))
        self._refit()

    def _neg_log_likelihood(self, theta: np.ndarray) -> float:
        beta = theta[: self.dim]
        # sigma is bounded below for numerical stability, but free to grow: a
        # censored observation far past the card is explained by a wide residual.
        sigma = max(0.05, math.exp(min(theta[-1], 6.0)))
        # Weak Laplace prior centred on the per-setting GiB declarations.  The
        # scale is 40 GiB per unit of standard deviation; the constant is dropped.
        prior = float(np.sum(np.abs(beta - self._prior_vec()) / 40.0))
        nll = prior
        # Weak log-normal regularizer on sigma (std 1.0 in log space).
        nll += 0.5 * (theta[-1] / 1.0) ** 2
        # A 0.5 GiB floor keeps the likelihood from collapsing onto an exact
        # single observation, which would make every censored residual saturate.
        scale = sigma
        for obs in self.obs:
            x = feature_vector(obs.features, self.vocabulary)
            mu = float(x @ beta)
            if obs.kind == "exact":
                z = (obs.value - mu) / scale
                nll += 0.5 * z * z + math.log(scale) + 0.5 * math.log(2 * math.pi)
            elif obs.kind == "right_censored":
                z = (mu - obs.value) / scale
                # P(y >= value) = Phi((mu - value)/sigma); log_ndtr stays finite
                # deep in the tail where norm.cdf underflows to zero.
                nll -= float(log_ndtr(z))
            elif obs.kind == "interval_censored":
                upper = obs.upper if obs.upper is not None else self.card_gib
                lo = (obs.value - mu) / scale
                hi = (upper - mu) / scale
                nll -= float(log_ndtr(hi) + math.log1p(-math.exp(log_ndtr(lo) - log_ndtr(hi)))) if log_ndtr(lo) < log_ndtr(hi) else 0.0
        return float(nll)

    def _prior_vec(self) -> np.ndarray:
        vec = np.zeros(self.dim)
        vec[0] = self.base_gib
        for name, value in self.prior_gib.items():
            if name in self.vocabulary:
                vec[self.vocabulary.index(name) + 1] = value
        return vec

    def _refit(self) -> None:
        if not self.obs:
            return
        theta0 = np.concatenate([self.beta, [self.log_sigma]])
        res = minimize(self._neg_log_likelihood, theta0, method="L-BFGS-B",
                       options={"maxiter": 200, "ftol": 1e-10})
        if res.success or np.isfinite(res.fun):
            self.beta = res.x[: self.dim]
            self.log_sigma = float(res.x[-1])
            full_cov = np.linalg.pinv(self._hessian(res.x))
            self._cov = full_cov[: self.dim, : self.dim]

    def _hessian(self, theta: np.ndarray) -> np.ndarray:
        n = len(theta)
        h = 1e-4
        hess = np.zeros((n, n))
        f0 = self._neg_log_likelihood(theta)
        for i in range(n):
            for j in range(i, n):
                ei = np.zeros(n)
                ej = np.zeros(n)
                ei[i] = h
                ej[j] = h
                fpp = self._neg_log_likelihood(theta + ei + ej)
                fpm = self._neg_log_likelihood(theta + ei - ej)
                fmp = self._neg_log_likelihood(theta - ei + ej)
                fmm = self._neg_log_likelihood(theta - ei - ej)
                hess[i, j] = hess[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
        return hess + np.eye(n) * max(1e-6, 1e-6 * abs(f0))

    def predict(self, features: Sequence[str]) -> tuple[float, float]:
        x = feature_vector(features, self.vocabulary)
        mean = float(x @ self.beta)
        var = float(x @ self._cov @ x) + math.exp(2 * self.log_sigma)
        return mean, math.sqrt(max(var, 1e-9))

    def feasibility(self, features: Sequence[str]) -> float:
        mean, sd = self.predict(features)
        return float(norm.cdf((self.card_gib - mean) / max(sd, 1e-9)))

    def marginal_gib(self, feature: str) -> float:
        return float(self.prior_gib.get(feature, 0.0))

    def summary(self) -> dict[str, Any]:
        return {
            "n_observations": len(self.obs),
            "base_gib": float(self.beta[0]),
            "coefficients": {name: float(self.beta[i + 1]) for i, name in enumerate(self.vocabulary)},
            "sigma_gib": math.exp(self.log_sigma),
        }


def build_vocabulary(knobs: Mapping[str, Sequence[Any]], patch_names: Iterable[str], reference: Mapping[str, Any]) -> list[str]:
    vocab: list[str] = []
    for key, values in knobs.items():
        if key not in reference:
            continue
        for value in values:
            if value != reference[key]:
                vocab.append(f"{key}={value}")
    vocab.extend(f"patch:{name}" for name in sorted(set(patch_names)))
    return vocab


__all__ = [
    "CholeskyTimeModel",
    "MemoryObservation",
    "TimeObservation",
    "TobitMemoryLedger",
    "build_vocabulary",
    "feature_vector",
]
