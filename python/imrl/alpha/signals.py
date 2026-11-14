"""Signal values at one signal date, from data up to and including that date's close only.

Each function takes the panel and a row index t and returns an (N,) array, NaN where the signal is
undefined (not enough history). Windows are written (a, b] in sessions, as in config/alpha.yaml.
Coverage rule: a windowed return needs >= 90% of its sessions to have a return.

`point_in_time` is tested: appending future rows to the panel never changes a past value."""
from __future__ import annotations

import warnings

import numpy as np

from imrl.alpha.panel import Panel

COVERAGE = 0.9


def _quiet(fn):
    """All-NaN columns (instruments not yet listed, or delisted) are expected: silence numpy's warnings."""
    def wrapped(p, t):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with np.errstate(all="ignore"):
                return fn(p, t)
    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


def _window_sum(p: Panel, t: int, a: int, b: int) -> np.ndarray:
    """Sum of log returns over rows (t-a, t-b], NaN unless coverage is met."""
    lo, hi = t - a + 1, t - b + 1
    if lo < 1:
        return np.full(p.r.shape[1], np.nan)
    w = p.r[lo:hi]
    n = (~np.isnan(w)).sum(0)
    s = np.nansum(w, 0)
    return np.where(n >= COVERAGE * (hi - lo), s, np.nan)


@_quiet
def mom_12_1(p, t):
    return _window_sum(p, t, 252, 21)


@_quiet
def mom_6_1(p, t):
    return _window_sum(p, t, 126, 21)


@_quiet
def rev_1w(p, t):
    return -_window_sum(p, t, 5, 0)


@_quiet
def rev_1m(p, t):
    return -_window_sum(p, t, 21, 0)


@_quiet
def low_vol(p, t):
    if t < 60:
        return np.full(p.r.shape[1], np.nan)
    w = p.r[t - 59:t + 1]
    n = (~np.isnan(w)).sum(0)
    return np.where(n >= 50, -np.nanstd(w, 0, ddof=1), np.nan)


@_quiet
def low_beta(p, t):
    if t < 250:
        return np.full(p.r.shape[1], np.nan)
    y = p.r[t - 249:t + 1]
    x = p.bench[t - 249:t + 1][:, None]
    ok = ~np.isnan(y) & ~np.isnan(x)
    n = ok.sum(0)
    xm = np.where(ok, x, 0.0)
    ym = np.where(ok, y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = xm.sum(0) / n, ym.sum(0) / n
        cov = (np.where(ok, (x - mx) * (y - my), 0.0)).sum(0) / (n - 1)
        var = (np.where(ok, (x - mx) ** 2, 0.0)).sum(0) / (n - 1)
        beta = cov / var
    return np.where(n >= 200, -beta, np.nan)


@_quiet
def high_52w(p, t):
    if t < 252:
        return np.full(p.r.shape[1], np.nan)
    w = p.r[t - 251:t + 1]
    n = (~np.isnan(w)).sum(0)
    path = np.cumsum(np.nan_to_num(w), 0)                    # adjusted log price, relative to t-252
    out = path[-1] - np.maximum(path.max(0), 0.0)            # include the starting level
    return np.where(n >= COVERAGE * 252, out, np.nan)


@_quiet
def max_1m(p, t):
    if t < 21:
        return np.full(p.r.shape[1], np.nan)
    w = p.r[t - 20:t + 1]
    n = (~np.isnan(w)).sum(0)
    with np.errstate(invalid="ignore"):
        m = np.nanmax(np.where(np.isnan(w), -np.inf, w), 0)
    return np.where(n >= COVERAGE * 21, -m, np.nan)


@_quiet
def volume_shock(p, t):
    if t < 65:
        return np.full(p.r.shape[1], np.nan)
    recent = p.turnover[t - 4:t + 1]
    base = p.turnover[t - 64:t - 4]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.log(np.nanmean(recent, 0) / np.nanmean(base, 0))
    ok = ((~np.isnan(recent)).sum(0) >= 4) & ((~np.isnan(base)).sum(0) >= 50)
    return np.where(ok & np.isfinite(out), out, np.nan)


@_quiet
def illiquidity(p, t):
    if t < 60:
        return np.full(p.r.shape[1], np.nan)
    r = p.r[t - 59:t + 1]
    v = p.turnover[t - 59:t + 1] / 1e7                       # rupees -> crore
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.abs(r) / v
    x[~np.isfinite(x)] = np.nan
    n = (~np.isnan(x)).sum(0)
    return np.where(n >= 50, np.nanmean(x, 0), np.nan)


@_quiet
def small_size_proxy(p, t):
    med = median_turnover(p, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.log(med)


def median_turnover(p, t, w: int = 60):
    lo = max(0, t - w + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(p.turnover[lo:t + 1], 0)


def daily_vol(p, t, w: int = 60):
    lo = max(0, t - w + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(p.r[lo:t + 1], 0, ddof=1)


@_quiet
def fut_carry(p, t):
    """Minus the annualised basis of the nearest stock future (carry: futures priced rich vs spot
    imply crowded leveraged longs). Needs panel.attach_futures_basis."""
    b = p.meta.get("basis")
    if b is None:
        return np.full(p.r.shape[1], np.nan)
    return -b[t]


@_quiet
def size_mcap(p, t):
    """Minus log market cap (rupees) at t. Needs panel.attach_market_cap."""
    m = p.meta.get("mcap")
    if m is None:
        return np.full(p.r.shape[1], np.nan)
    return -np.log(m[t])


@_quiet
def div_yield_12m(p, t):
    """Sum over (t-252, t] of dividend / previous close on each ex-date (split-invariant trailing yield).
    0 for non-payers with a full year of history. Needs panel.attach_dividends."""
    d = p.meta.get("divret")
    if d is None or t < 252:
        return np.full(p.r.shape[1], np.nan)
    traded = (~np.isnan(p.r[t - 251:t + 1])).sum(0)
    return np.where(traded >= COVERAGE * 252, d[t - 251:t + 1].sum(0), np.nan)


FUNCS = {"mom_12_1": mom_12_1, "mom_6_1": mom_6_1, "rev_1w": rev_1w, "rev_1m": rev_1m, "low_vol": low_vol,
         "low_beta": low_beta, "high_52w": high_52w, "max_1m": max_1m, "volume_shock": volume_shock,
         "illiquidity": illiquidity, "small_size_proxy": small_size_proxy, "fut_carry": fut_carry,
         "size_mcap": size_mcap, "div_yield_12m": div_yield_12m}


def compute(name: str, p: Panel, t: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN columns are expected (not yet listed)
        return np.asarray(FUNCS[name](p, t), float)
