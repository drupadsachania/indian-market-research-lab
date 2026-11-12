"""Statistics for pattern research, implemented directly on numpy/scipy so every formula is visible
and unit-tested (no statsmodels dependency).

* ols(): OLS with Newey-West (HAC, Bartlett kernel) or cluster-robust standard errors.
  Overlapping h-session forward returns are serially correlated by construction, so plain OLS
  standard errors would overstate significance; HAC with lags >= h-1 is used for those.
* block_bootstrap(): moving-block (or cluster) bootstrap percentile interval for a coefficient.
* bh_qvalues(): Benjamini-Hochberg false-discovery-rate adjusted p-values (q-values)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


@dataclass
class OLSResult:
    beta: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray          # two-sided
    df: int                # degrees of freedom used for p-values
    n: int
    r2: float
    method: str


def default_lags(n: int) -> int:
    """Newey-West (1994) plug-in rule floor(4 (n/100)^(2/9)) for non-overlapping data."""
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


def ols(y, X, lags: int | None = None, clusters=None) -> OLSResult:
    """y: (n,), X: (n, k) including the constant column. Either HAC with `lags` (0 = White
    heteroskedasticity-robust) or cluster-robust (CR1) when `clusters` is given."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    e = y - X @ beta
    u = X * e[:, None]                                  # scores x_t e_t
    if clusters is not None:
        cl = np.asarray(clusters)
        groups = np.unique(cl)
        g = len(groups)
        s = np.zeros((k, k))
        for grp in groups:
            ug = u[cl == grp].sum(0)
            s += np.outer(ug, ug)
        adj = g / (g - 1) * (n - 1) / (n - k) if g > 1 else 1.0
        df, method = max(g - 1, 1), f"cluster-robust (CR1, {g} clusters)"
    else:
        lags = default_lags(n) if lags is None else int(lags)
        s = u.T @ u
        for lag in range(1, min(lags, n - 1) + 1):
            w = 1 - lag / (lags + 1)
            gam = u[lag:].T @ u[:-lag]
            s += w * (gam + gam.T)
        adj = n / (n - k)
        df, method = n - k, f"Newey-West HAC ({lags} lags)"
    v = adj * xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(v), 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    p = 2 * sps.t.sf(np.abs(t), df)
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = float(1 - (e ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")
    return OLSResult(beta, se, t, p, df, n, r2, method)


def block_bootstrap(y, X, coef: int = 1, block: int = 21, reps: int = 2000, seed: int = 0,
                    clusters=None, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval for beta[coef], resampling contiguous blocks of rows (or whole clusters),
    which keeps the serial dependence inside each block."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n = len(y)
    rng = np.random.default_rng(seed)
    if clusters is not None:
        cl = np.asarray(clusters)
        members = [np.flatnonzero(cl == g) for g in np.unique(cl)]
        draw = lambda: np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
    else:
        block = max(1, min(block, n))
        starts = np.arange(n - block + 1)
        nb = math.ceil(n / block)
        draw = lambda: (rng.choice(starts, nb)[:, None] + np.arange(block)).ravel()[:n]
    out = np.empty(reps)
    for r in range(reps):
        idx = draw()
        b, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        out[r] = b[coef]
    a = (1 - level) / 2
    return float(np.nanquantile(out, a)), float(np.nanquantile(out, 1 - a))


def bh_qvalues(pvals) -> np.ndarray:
    """Benjamini-Hochberg: q_(i) = min_{j>=i} m p_(j) / j, capped at 1. NaNs pass through."""
    p = np.asarray(pvals, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m == 0:
        return q
    ps = p[ok]
    order = np.argsort(ps)
    ranked = ps[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qq = np.empty(m)
    qq[order] = np.minimum(ranked, 1.0)
    q[ok] = qq
    return q


def one_sided_p(t: float, df: int, sign: float) -> float:
    """p-value for H1: coefficient has the given sign."""
    if t is None or math.isnan(t):
        return float("nan")
    return float(sps.t.sf(t * np.sign(sign), df))
