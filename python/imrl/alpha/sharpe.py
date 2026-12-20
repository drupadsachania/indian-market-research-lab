"""Sharpe-ratio inference for strategies selected from many trials.

* psr(): Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012): probability that the true
  per-period Sharpe exceeds `sr_star`, given the sample length, skewness and kurtosis.
      PSR = Phi( (SR - SR*) sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2) ),  g4 = raw kurtosis
* expected_max_sr(): expected maximum Sharpe among N independent trials with zero true Sharpe,
  given the variance of Sharpe across trials (Bailey & Lopez de Prado 2014):
      E[max] = sqrt(V) ((1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e))),  gamma = 0.5772...
* dsr(): Deflated Sharpe Ratio = PSR with SR* = E[max]. Below ~0.95, the best result is not
  distinguishable from the best of N lucky draws."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

EULER_GAMMA = 0.5772156649015329


def sharpe(x) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1))


def psr(x, sr_star: float = 0.0) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    sr = sharpe(x)
    g3 = float(sps.skew(x, bias=False)) if n > 2 else 0.0
    g4 = float(sps.kurtosis(x, fisher=False, bias=False)) if n > 3 else 3.0
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    if not np.isfinite(sr) or denom <= 0:
        return float("nan")
    return float(sps.norm.cdf((sr - sr_star) * math.sqrt(n - 1) / math.sqrt(denom)))


def expected_max_sr(sr_variance: float, n_trials: float) -> float:
    if n_trials < 2 or not np.isfinite(sr_variance) or sr_variance <= 0:
        return 0.0
    z1 = sps.norm.ppf(1 - 1 / n_trials)
    z2 = sps.norm.ppf(1 - 1 / (n_trials * math.e))
    return float(math.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def dsr(x, sr_variance: float, n_trials: float) -> float:
    return psr(x, expected_max_sr(sr_variance, n_trials))


def effective_trials(corr: np.ndarray) -> float:
    """Participation-ratio effective number of independent trials from a correlation matrix:
    N_eff = N^2 / sum_{i,j} rho_{ij}^2, clamped to [1, N]."""
    c = np.asarray(corr, float)
    n = c.shape[0] if c.ndim == 2 else 0
    if n <= 1:
        return 1.0
    c = np.where(np.isfinite(c), c, 0.0)
    c = 0.5 * (c + c.T)
    c = np.clip(c, -1.0, 1.0)
    np.fill_diagonal(c, 1.0)
    denom = float(np.sum(c ** 2))
    if denom <= 0:
        return float(n)
    return float(max(1.0, min(float(n), (n * n) / denom)))


def predictive_interval(x, alpha: float = 0.05) -> tuple[float, float]:
    """Per-period predictive interval: mean +/- t_{1-alpha/2, n-1} * sd * sqrt(1 + 1/n)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return float("nan"), float("nan")
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    tcrit = float(sps.t.ppf(1.0 - alpha / 2.0, n - 1))
    half = tcrit * sd * math.sqrt(1.0 + 1.0 / n)
    return m - half, m + half
