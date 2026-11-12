"""ETF market-price tracking vs the benchmark index (config/etf_benchmarks.yaml).

Tracking difference = ETF window return minus index window return. Tracking error = annualised
std of daily return differences over the last 250 common sessions. CAVEAT: benchmarks are PRICE
indices while ETF NAVs reinvest dividends, so differences are biased upward by roughly the
index dividend yield, less fees. Market price, not NAV (AMFI NAVs not loaded yet), so premium or
discount to NAV is also inside the number."""
from __future__ import annotations

import math

import duckdb
import numpy as np

from imrl.config import load_yaml
from imrl.market.common import instrument_for_symbol, series, sessions, window_return, window_start

METHOD_VERSION = "etf-tracking-v1"
TRACK_WINDOWS = [("1m", 30), ("3m", 91), ("1y", 365), ("3y", 1095)]


def build(con: duckdb.DuckDBPyConnection, settings) -> int:
    cal = sessions(con)
    last = cal[-1]
    con.execute("""CREATE OR REPLACE TABLE etf_tracking (symbol VARCHAR, instrument_id VARCHAR, benchmark VARCHAR,
        "window" VARCHAR, etf_ret DOUBLE, index_ret DOUBLE, tracking_diff DOUBLE, tracking_error_250 DOUBLE,
        corr_250 DOUBLE, n_common INTEGER, last_etf_date DATE, method_version VARCHAR)""")
    rows = []
    for e in load_yaml(settings.config_dir / "etf_benchmarks.yaml")["etfs"]:
        iid = instrument_for_symbol(con, e["symbol"])
        if not iid:
            continue
        se, sb = series(con, iid), series(con, e["benchmark"])
        common = sorted(set(se) & set(sb))[-250:]
        d = np.array([se[x] - sb[x] for x in common])
        te = float(d.std(ddof=1) * math.sqrt(252)) if len(common) >= 200 else None
        corr = float(np.corrcoef([se[x] for x in common], [sb[x] for x in common])[0, 1]) if len(common) >= 200 else None
        last_etf = max(se) if se else None
        for w, days in TRACK_WINDOWS:
            start = window_start(last, days)
            re, _, _ = window_return(se, cal, start, last)
            ri, _, _ = window_return(sb, cal, start, last)
            rows.append([e["symbol"], iid, e["benchmark"], w, re, ri, None if re is None or ri is None else re - ri,
                         te, corr, len(common), last_etf, METHOD_VERSION])
    con.executemany(f"INSERT INTO etf_tracking VALUES ({','.join('?' * 12)})", rows)
    return len(rows)
