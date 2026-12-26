"""Shared helpers for Phase 3 analytics: the session calendar, per-instrument return series and
window returns with an explicit coverage requirement."""
from __future__ import annotations

import math
from datetime import date, timedelta

import duckdb
import numpy as np

CAL_INSTRUMENT = "NSE_IDX:NIFTY_50"   # sessions = dates NSE published index closes for Nifty 50
# Stock studies registered in 2026 (alpha signals, new listings, gold ETF patterns) were defined on bhavcopy
# history from this date. Bars for 2015-2021 were backfilled on 2026-12-26 (data task D1) for the registered
# hypotheses' development window; these studies must not absorb them. A study on the longer history is a new one.
REGISTERED_STOCK_START = date(2021, 11, 8)
MIN_COVERAGE = 0.95                   # a window return needs >= 95% of the window's sessions
WINDOWS = [("1w", 7), ("1m", 30), ("3m", 91), ("6m", 182), ("1y", 365), ("3y", 1095), ("5y", 1826), ("ytd", None)]


def sessions(con: duckdb.DuckDBPyConnection) -> list[date]:
    return [r[0] for r in con.execute(
        "SELECT obs_date FROM price_bars WHERE instrument_id = ? ORDER BY 1", [CAL_INSTRUMENT]).fetchall()]


def series(con, instrument_id: str) -> dict[date, float]:
    """Daily log returns by date. Where both bhavcopy formats exist for a date, UDiFF wins."""
    rows = con.execute("""SELECT obs_date, arg_max(ret_log, source_id = 'nse_cm_bhavcopy')
                          FROM returns_daily WHERE instrument_id = ? GROUP BY 1 ORDER BY 1""", [instrument_id]).fetchall()
    return dict(rows)


def instrument_for_symbol(con, symbol: str) -> str | None:
    r = con.execute("""SELECT arg_max(instrument_id, obs_date) FROM cm_bar_extras
                       WHERE symbol = ? AND series = 'EQ'""", [symbol]).fetchone()
    return r[0] if r else None


def window_start(last: date, days: int | None) -> date:
    return date(last.year - 1, 12, 31) if days is None else last - timedelta(days=days)


def window_return(rets: dict[date, float], cal: list[date], start: date, end: date) -> tuple[float | None, int, float]:
    """Compound return over sessions in (start, end]. Returns (ret or None, n_sessions_used, coverage)."""
    exp_days = [d for d in cal if start < d <= end]
    if not exp_days:
        return None, 0, 0.0
    got = [rets[d] for d in exp_days if d in rets]
    cov = len(got) / len(exp_days)
    if cov < MIN_COVERAGE or exp_days[-1] not in rets:
        return None, len(got), cov
    return math.expm1(sum(got)), len(got), cov


def rolling_corr(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
    """Pearson correlation over trailing windows of length w (aligned to the window's last index)."""
    if len(x) < w:
        return np.array([])
    xs = np.lib.stride_tricks.sliding_window_view(x, w)
    ys = np.lib.stride_tricks.sliding_window_view(y, w)
    xm, ym = xs - xs.mean(1, keepdims=True), ys - ys.mean(1, keepdims=True)
    den = np.sqrt((xm ** 2).sum(1) * (ym ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (xm * ym).sum(1) / den, np.nan)
