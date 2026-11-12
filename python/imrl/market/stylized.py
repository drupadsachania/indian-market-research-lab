"""Stylized facts of returns (Cont 2001) per index and window, each with its window and sample size.

Facts measured: heavy tails (excess kurtosis, Jarque-Bera), little linear autocorrelation in returns
(ACF lag 1, Ljung-Box Q(10)), volatility clustering (ACF of |r|, Ljung-Box on r^2), leverage effect
(corr of r_t with |r_{t+1}|), and aggregational Gaussianity (kurtosis of monthly returns).
These are descriptive statistics of history, not forecasts."""
from __future__ import annotations

import math
from datetime import date, timedelta

import duckdb
import numpy as np
from scipy import stats

METHOD_VERSION = "stylized-v1"
WINDOWS = [("1y", 365, 200), ("3y", 3 * 365, 600), ("5y", 5 * 365, 1000), ("10y", 10 * 365, 2000), ("full", None, 250)]
# The overnight-rate index (money_market_index) is a near-deterministic accrual series, not a risk asset,
# so it's excluded. India VIX is kept for reference but isn't an asset return (see report counts).
INDEX_CLASSES = ("equity_index", "bond_index", "volatility_index")
ASSET_RETURN_CLASSES = ("equity_index", "bond_index")


def acf(x: np.ndarray, lag: int) -> float:
    """Sample autocorrelation; NaN (undefined) for a constant series."""
    x = x - x.mean()
    den = float(np.dot(x, x))
    return float("nan") if den == 0 else float(np.dot(x[:-lag], x[lag:]) / den)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float("nan") if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def ljung_box(x: np.ndarray, lags: int = 10) -> tuple[float, float]:
    n = len(x)
    q = n * (n + 2) * sum(acf(x, k) ** 2 / (n - k) for k in range(1, lags + 1))
    return q, float(stats.chi2.sf(q, lags))


def describe(r: np.ndarray, dates: list[date]) -> dict:
    """r: daily log returns in date order (consecutive sessions)."""
    n = len(r)
    jb = stats.jarque_bera(r)
    lb_r, lb_r_p = ljung_box(r)
    lb_sq, lb_sq_p = ljung_box(r ** 2)
    months: dict[tuple, float] = {}
    for d, x in zip(dates, r):
        months[(d.year, d.month)] = months.get((d.year, d.month), 0.0) + x
    m = np.array(list(months.values()))
    return dict(
        n=n, start=dates[0], end=dates[-1],
        ann_return=float(r.mean() * 252), ann_vol=float(r.std(ddof=1) * math.sqrt(252)),
        skew=float(stats.skew(r, bias=False)), excess_kurtosis=float(stats.kurtosis(r, fisher=True, bias=False)),
        jb_stat=float(jb.statistic), jb_p=float(jb.pvalue),
        min_ret=float(r.min()), min_date=dates[int(r.argmin())], max_ret=float(r.max()), max_date=dates[int(r.argmax())],
        acf1_r=acf(r, 1), acf1_abs=acf(np.abs(r), 1), acf20_abs=acf(np.abs(r), 20),
        lb10_r=lb_r, lb10_r_p=lb_r_p, lb10_sq=lb_sq, lb10_sq_p=lb_sq_p,
        leverage_corr=_corr(r[:-1], np.abs(r[1:])),
        n_months=len(m), monthly_excess_kurtosis=float(stats.kurtosis(m, fisher=True, bias=False)) if len(m) >= 24 else None,
    )


def build(con: duckdb.DuckDBPyConnection) -> int:
    rows = []
    ids = [r[0] for r in con.execute(f"""SELECT instrument_id FROM instruments
                                        WHERE asset_class IN {INDEX_CLASSES} ORDER BY 1""").fetchall()]
    for iid in ids:
        data = con.execute("""SELECT obs_date, ret_log FROM returns_daily WHERE instrument_id = ?
                              ORDER BY obs_date""", [iid]).fetchall()
        if not data:
            continue
        dates = [d for d, _ in data]
        r_all = np.array([x for _, x in data])
        last = dates[-1]
        for name, days, min_n in WINDOWS:
            start = date.min if days is None else last - timedelta(days=days)
            sel = [i for i, d in enumerate(dates) if d > start]
            if len(sel) < min_n:
                rows.append({"instrument_id": iid, "window": name, "n": len(sel), "status": "insufficient_data"})
                continue
            res = describe(r_all[sel], [dates[i] for i in sel])
            rows.append({"instrument_id": iid, "window": name, "status": "ok", **res})
    cols = ["instrument_id", "window", "status", "n", "start", "end", "ann_return", "ann_vol", "skew",
            "excess_kurtosis", "jb_stat", "jb_p", "min_ret", "min_date", "max_ret", "max_date", "acf1_r",
            "acf1_abs", "acf20_abs", "lb10_r", "lb10_r_p", "lb10_sq", "lb10_sq_p", "leverage_corr",
            "n_months", "monthly_excess_kurtosis"]
    con.execute("""CREATE OR REPLACE TABLE stats_stylized (
        instrument_id VARCHAR, "window" VARCHAR, status VARCHAR, n INTEGER, start DATE, "end" DATE,
        ann_return DOUBLE, ann_vol DOUBLE, skew DOUBLE, excess_kurtosis DOUBLE, jb_stat DOUBLE, jb_p DOUBLE,
        min_ret DOUBLE, min_date DATE, max_ret DOUBLE, max_date DATE, acf1_r DOUBLE, acf1_abs DOUBLE,
        acf20_abs DOUBLE, lb10_r DOUBLE, lb10_r_p DOUBLE, lb10_sq DOUBLE, lb10_sq_p DOUBLE, leverage_corr DOUBLE,
        n_months INTEGER, monthly_excess_kurtosis DOUBLE, method_version VARCHAR)""")
    for r in rows:
        con.execute(f"INSERT INTO stats_stylized VALUES ({','.join('?' * (len(cols) + 1))})",
                    [r.get(c) for c in cols] + [METHOD_VERSION])
    return len(rows)
