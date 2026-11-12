"""Basic market regime classification on Nifty 50, POINT-IN-TIME: each day's label uses only data
up to and including that day, so labels never change when future data arrives.

  trend:      close > its 200-session simple average   -> 'up'   else 'down'
  volatility: rv20 (annualised, last 20 log returns)   > median of rv20 over the PREVIOUS 250
              sessions -> 'volatile' else 'calm'
  regime:     trend + '_' + volatility (4 labels). The first 270 sessions are unlabelled (warm-up:
              20 for rv20 + 250 rv20 values for the median; the 200-session SMA is ready earlier).

A descriptive state label, not a forecast. Thresholds are conventions, documented in methodology.md."""
from __future__ import annotations

import math
from statistics import median

import duckdb
import numpy as np

METHOD_VERSION = "regimes-v1"
INSTRUMENT = "NSE_IDX:NIFTY_50"
SMA, RV, MEDIAN_LOOKBACK = 200, 20, 250


def classify(dates, closes, rets) -> list[dict]:
    """dates/closes: bars in order; rets[i] = log return of bar i vs bar i-1 (rets[0] unused)."""
    out, rv_hist = [], []
    for i in range(len(dates)):
        row = {"obs_date": dates[i], "close": closes[i], "sma200": None, "rv20": None, "rv20_median": None,
               "trend": None, "vol": None, "regime": None}
        if i >= SMA - 1:
            row["sma200"] = float(np.mean(closes[i - SMA + 1:i + 1]))
            row["trend"] = "up" if closes[i] > row["sma200"] else "down"
        if i >= RV:
            r = np.array(rets[i - RV + 1:i + 1])
            row["rv20"] = float(r.std(ddof=1) * math.sqrt(252))
            if len(rv_hist) >= MEDIAN_LOOKBACK:
                row["rv20_median"] = median(rv_hist[-MEDIAN_LOOKBACK:])   # previous sessions only
                row["vol"] = "volatile" if row["rv20"] > row["rv20_median"] else "calm"
            rv_hist.append(row["rv20"])
        if row["trend"] and row["vol"]:
            row["regime"] = f"{row['trend']}_{row['vol']}"
        out.append(row)
    return out


def build(con: duckdb.DuckDBPyConnection) -> int:
    bars = con.execute("SELECT obs_date, close FROM price_bars WHERE instrument_id=? ORDER BY 1", [INSTRUMENT]).fetchall()
    dates, closes = [d for d, _ in bars], np.array([c for _, c in bars])
    rets = [0.0] + [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    rows = classify(dates, closes, rets)
    con.execute("""CREATE OR REPLACE TABLE regime_daily (obs_date DATE, close DOUBLE, sma200 DOUBLE, rv20 DOUBLE,
        rv20_median DOUBLE, trend VARCHAR, vol VARCHAR, regime VARCHAR, method_version VARCHAR)""")
    con.executemany(f"INSERT INTO regime_daily VALUES ({','.join('?' * 9)})",
                    [[r[k] for k in ("obs_date", "close", "sma200", "rv20", "rv20_median", "trend", "vol", "regime")]
                     + [METHOD_VERSION] for r in rows])
    return sum(r["regime"] is not None for r in rows)


def spells(con) -> list[tuple]:
    """Consecutive runs of the same regime: (regime, start, end, sessions)."""
    rows = con.execute("SELECT obs_date, regime FROM regime_daily WHERE regime IS NOT NULL ORDER BY 1").fetchall()
    out, cur = [], None
    for d, g in rows:
        if cur and cur[0] == g:
            cur[2], cur[3] = d, cur[3] + 1
        else:
            if cur:
                out.append(tuple(cur))
            cur = [g, d, d, 1]
    if cur:
        out.append(tuple(cur))
    return out
