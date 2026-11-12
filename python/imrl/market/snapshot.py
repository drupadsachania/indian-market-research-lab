"""Latest-state snapshot per index: trailing returns, realised and EWMA volatility, drawdowns,
moving-average position, and performance relative to Nifty 50. Observations, not signals."""
from __future__ import annotations

import math
from datetime import date, timedelta

import duckdb
import numpy as np

METHOD_VERSION = "snapshot-v1"
EWMA_LAMBDA = 0.94          # RiskMetrics daily decay
BENCHMARK = "NSE_IDX:NIFTY_50"
INDEX_CLASSES = ("equity_index", "bond_index", "volatility_index", "money_market_index")


def ewma_vol(r: np.ndarray, lam: float = EWMA_LAMBDA, seed_n: int = 20) -> float:
    """Annualised EWMA volatility; variance seeded with the first `seed_n` returns' mean square."""
    if len(r) <= seed_n:
        return float("nan")
    var = float(np.mean(r[:seed_n] ** 2))
    for x in r[seed_n:]:
        var = lam * var + (1 - lam) * x * x
    return math.sqrt(var * 252)


def drawdown(closes: np.ndarray) -> tuple[float, int, int, float]:
    """(max drawdown, peak index, trough index, current drawdown), as fractions (<= 0)."""
    peak = np.maximum.accumulate(closes)
    dd = closes / peak - 1
    trough = int(dd.argmin())
    peak_i = int(np.argmax(closes[: trough + 1]))
    return float(dd[trough]), peak_i, trough, float(dd[-1])


def trailing(dates: list[date], closes: np.ndarray, days: int) -> float | None:
    """Return from the last close on/before (last date - days) to the last close."""
    target = dates[-1] - timedelta(days=days)
    idx = [i for i, d in enumerate(dates) if d <= target]
    return None if not idx else float(closes[-1] / closes[idx[-1]] - 1)


def trend_strength(closes: np.ndarray) -> dict:
    """sma200_slope_20: % change of the 200-session average over the last 20 sessions.
    efficiency_60: |net change| / sum of |daily changes| over 60 sessions (1 = straight line, ~0 = choppy).
    up_days_60: share of the last 60 sessions that closed higher."""
    out = {"sma200_slope_20": None, "efficiency_60": None, "up_days_60": None}
    if len(closes) >= 220:
        out["sma200_slope_20"] = float(closes[-200:].mean() / closes[-220:-20].mean() - 1)
    if len(closes) >= 61:
        w = closes[-61:]
        steps = np.abs(np.diff(w)).sum()
        out["efficiency_60"] = float(abs(w[-1] - w[0]) / steps) if steps > 0 else None
        out["up_days_60"] = float((np.diff(w) > 0).mean())
    return out


def latest_run(dates: list[date], prev_dates: list[date]) -> date | None:
    """Start of the most recent unbroken chain of consecutive-session returns (excludes stray early bars).
    `dates`/`prev_dates` come from returns_daily in date order."""
    if not dates:
        return None
    start = prev_dates[-1]
    for i in range(len(dates) - 1, 0, -1):
        if prev_dates[i] != dates[i - 1]:
            break
        start = prev_dates[i - 1]
    return start


def build(con: duckdb.DuckDBPyConnection) -> int:
    con.execute("""CREATE OR REPLACE TABLE snapshot_indices (
        instrument_id VARCHAR, as_of DATE, close DOUBLE, ret_1s DOUBLE, ret_1m DOUBLE, ret_3m DOUBLE,
        ret_1y DOUBLE, ret_ytd DOUBLE, rv20 DOUBLE, rv60 DOUBLE, ewma_vol DOUBLE, n_returns INTEGER,
        sma50 DOUBLE, sma200 DOUBLE, pct_vs_sma200 DOUBLE, dd_current DOUBLE, mdd_1y DOUBLE, mdd_full DOUBLE,
        mdd_full_peak DATE, mdd_full_trough DATE, history_start DATE, rel_1y_vs_nifty50 DOUBLE,
        sma200_slope_20 DOUBLE, efficiency_60 DOUBLE, up_days_60 DOUBLE, method_version VARCHAR)""")
    ids = [r[0] for r in con.execute(f"SELECT instrument_id FROM instruments WHERE asset_class IN {INDEX_CLASSES}").fetchall()]
    bench = dict(con.execute("SELECT obs_date, close FROM price_bars WHERE instrument_id=?", [BENCHMARK]).fetchall())
    n = 0
    for iid in ids:
        rr = con.execute("SELECT obs_date, prev_date, ret_log FROM returns_daily WHERE instrument_id=? ORDER BY obs_date",
                         [iid]).fetchall()
        run_start = latest_run([r[0] for r in rr], [r[1] for r in rr])
        if run_start is None:
            continue
        rets = np.array([r[2] for r in rr if r[1] >= run_start])
        bars = con.execute("""SELECT obs_date, close FROM price_bars WHERE instrument_id=? AND close > 0
                              AND obs_date >= ? ORDER BY obs_date""", [iid, run_start]).fetchall()
        if len(bars) < 2 or len(rets) < 20:
            continue
        dates = [d for d, _ in bars]
        closes = np.array([c for _, c in bars])
        mdd, pk, tr, cur = drawdown(closes)
        one_y = [i for i, d in enumerate(dates) if d > dates[-1] - timedelta(days=365)]
        mdd_1y = drawdown(closes[one_y[0]:])[0] if one_y else None
        sma50 = float(closes[-50:].mean()) if len(closes) >= 50 else None
        sma200 = float(closes[-200:].mean()) if len(closes) >= 200 else None
        ytd_base = [i for i, d in enumerate(dates) if d.year < dates[-1].year]
        r1y = trailing(dates, closes, 365)
        b_dates = sorted(bench)
        b1y = trailing(b_dates, np.array([bench[d] for d in b_dates]), 365) if b_dates else None
        trend = trend_strength(closes)
        con.execute(f"INSERT INTO snapshot_indices VALUES ({','.join('?' * 26)})", [
            iid, dates[-1], float(closes[-1]), float(closes[-1] / closes[-2] - 1),
            trailing(dates, closes, 30), trailing(dates, closes, 91), r1y,
            float(closes[-1] / closes[ytd_base[-1]] - 1) if ytd_base else None,
            float(rets[-20:].std(ddof=1) * math.sqrt(252)), float(rets[-60:].std(ddof=1) * math.sqrt(252)) if len(rets) >= 60 else None,
            ewma_vol(rets), len(rets), sma50, sma200, None if sma200 is None else float(closes[-1] / sma200 - 1),
            cur, mdd_1y, mdd, dates[pk], dates[tr], dates[0],
            None if (r1y is None or b1y is None or iid == BENCHMARK) else (1 + r1y) / (1 + b1y) - 1,
            trend["sma200_slope_20"], trend["efficiency_60"], trend["up_days_60"], METHOD_VERSION])
        n += 1
    return n
