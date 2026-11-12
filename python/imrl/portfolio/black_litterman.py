"""Black-Litterman model: a small reference implementation (NumPy only).

Conventions
-----------
* All returns are EXCESS returns over the risk-free rate, in ONE consistent unit
  (all annual, or all monthly). Mixing units between Sigma and Q is the most
  common silent bug in BL code.
* N assets, K views.

    Sigma : (N, N)  covariance of excess returns
    w_mkt : (N,)    market / equilibrium weights
    delta : float   risk-aversion coefficient (Black-Litterman's "delta",
                    Idzorek's "lambda"); Pi = delta * Sigma @ w_mkt
    tau   : float   uncertainty of the prior on the MEAN: mu ~ N(Pi, tau*Sigma)
    P     : (K, N)  pick matrix, one view portfolio per row
    Q     : (K,)    expected excess return of each view portfolio
    Omega : (K, K)  covariance of view errors (usually diagonal)

Two weight conventions exist in the literature and give different numbers:
* "canonical" (Black-Litterman 1992, He-Litterman 1999, Meucci 2010): optimise
  with the posterior covariance Sigma + M.  No views -> w = w_mkt / (1 + tau).
* "alternative" (Idzorek 2004, most blog code): optimise with Sigma.
  No views -> w = w_mkt exactly.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


# ----------------------------------------------------------------- the prior
def implied_risk_aversion(market_excess_return: float, market_variance: float) -> float:
    """delta = (E[r_m] - r_f) / sigma_m^2."""
    return market_excess_return / market_variance


def implied_returns(delta: float, Sigma: np.ndarray, w_mkt: np.ndarray) -> np.ndarray:
    """Reverse optimisation: the excess returns that make w_mkt mean-variance optimal."""
    return delta * Sigma @ w_mkt


# -------------------------------------------------------- view uncertainty
def view_variances(P: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """p_k Sigma p_k' for every view portfolio."""
    return np.einsum("kn,nm,km->k", P, Sigma, P)


def omega_he_litterman(P: np.ndarray, Sigma: np.ndarray, tau: float) -> np.ndarray:
    """He & Litterman (1999): omega_k = p_k (tau Sigma) p_k'. Each view on its own gets
    the same weight as the prior. With this choice tau cancels out of mu_BL."""
    return np.diag(tau * view_variances(P, Sigma))


def omega_idzorek(P: np.ndarray, Sigma: np.ndarray, tau: float, confidences) -> np.ndarray:
    """Idzorek (2004) maps a 0-100% confidence per view to omega_k. For a view taken on its
    own, his least-squares calibration has the exact closed form
        omega_k = tau * p_k Sigma p_k' * (1 - c_k) / c_k
    (the tilt from one view is always a multiple of p_k', so the fit is exact).
    c_k = 1 -> omega_k = 0 (certainty); c_k -> 0 -> omega_k -> infinity (ignored)."""
    c = np.asarray(confidences, dtype=float)
    if np.any((c <= 0) | (c > 1)):
        raise ValueError("confidences must lie in (0, 1]")
    return np.diag(tau * view_variances(P, Sigma) * (1.0 - c) / c)


# ---------------------------------------------------------------- posterior
def posterior(Pi, Sigma, P, Q, Omega, tau):
    """Canonical BL posterior (stable 'gain' form; works with Omega = 0).

    mu_BL  = Pi + tau Sigma P' (P tau Sigma P' + Omega)^-1 (Q - P Pi)
    M      = tau Sigma - tau Sigma P' (P tau Sigma P' + Omega)^-1 P tau Sigma
    Returns (mu_BL, M, Sigma + M): M is the posterior covariance of the MEAN,
    Sigma + M the predictive covariance of RETURNS."""
    tS = tau * Sigma
    A = P @ tS @ P.T + Omega
    G = np.linalg.solve(A, P @ tS).T  # = tS P' A^-1, the "gain" (N, K)
    mu = Pi + G @ (Q - P @ Pi)
    M = tS - G @ P @ tS
    return mu, M, Sigma + M


def posterior_precision_form(Pi, Sigma, P, Q, Omega, tau):
    """Same posterior written as Theil mixed estimation / Bayes' rule
    (precision-weighted average). Needs Omega to be invertible."""
    iTS = np.linalg.inv(tau * Sigma)
    iOm = np.linalg.inv(Omega)
    M = np.linalg.inv(iTS + P.T @ iOm @ P)
    mu = M @ (iTS @ Pi + P.T @ iOm @ Q)
    return mu, M, Sigma + M


def posterior_market(Pi, Sigma, P, Q, Omega):
    """Meucci (2010) 'market formulation': views on returns X (not on the mean), no tau.
    Omega -> inf gives back N(Pi, Sigma); Omega -> 0 gives the conditional
    (scenario-analysis) distribution."""
    A = P @ Sigma @ P.T + Omega
    G = np.linalg.solve(A, P @ Sigma).T
    return Pi + G @ (Q - P @ Pi), Sigma - G @ P @ Sigma


def conditional_mean_full_confidence(Pi, Sigma, P, Q):
    """Omega = 0 limit (Idzorek's E[R_100%]): Pi + Sigma P'(P Sigma P')^-1 (Q - P Pi)."""
    return Pi + Sigma @ P.T @ np.linalg.solve(P @ Sigma @ P.T, Q - P @ Pi)


# ------------------------------------------------------------------ weights
def mv_weights(mu, Sigma, delta):
    """Unconstrained mean-variance optimum: argmax_w  w'mu - (delta/2) w'Sigma w."""
    return np.linalg.solve(delta * Sigma, mu)


def he_litterman_lambda(P, Q, Sigma, Omega, tau, delta, w_mkt):
    """View weights Lambda in He & Litterman's decomposition of the canonical optimum
        w* = (delta (Sigma + M))^-1 mu_BL = (w_mkt + P' Lambda) / (1 + tau)
    Derived here as Lambda = A^-1 (Q/delta - P Sigma w_mkt / (1 + tau)),
    with A = Omega/tau + P Sigma P' / (1 + tau). Needs tau > 0."""
    A = Omega / tau + P @ Sigma @ P.T / (1.0 + tau)
    return np.linalg.solve(A, Q / delta - P @ Sigma @ w_mkt / (1.0 + tau))


def tangency(mu, Sigma):
    """Max-Sharpe portfolio with weights summing to 1, shorting allowed."""
    y = np.linalg.solve(Sigma, mu)
    return y / y.sum()


def tangency_long_only(mu, Sigma):
    """Exact long-only max-Sharpe (sum w = 1, w >= 0) by enumerating supports.
    The optimum's support S has C_SS^-1 mu_S > 0, and every such S gives a feasible
    portfolio, so the best one over all supports is the global optimum. O(2^N): fine
    for N <= ~16, which covers every example here."""
    n = len(mu)
    best, best_sr = None, -math.inf
    for r in range(1, n + 1):
        for S in itertools.combinations(range(n), r):
            S = list(S)
            y = np.linalg.solve(Sigma[np.ix_(S, S)], mu[S])
            if np.all(y > 0):
                w = np.zeros(n)
                w[S] = y / y.sum()
                sr = (w @ mu) / math.sqrt(w @ Sigma @ w)
                if sr > best_sr + 1e-15:
                    best, best_sr = w, sr
    return best


def portfolio_stats(w, mu, Sigma):
    ret = float(w @ mu)
    sd = math.sqrt(float(w @ Sigma @ w))
    return {"return": ret, "sd": sd, "sharpe": ret / sd}
