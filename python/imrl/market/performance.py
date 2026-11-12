"""Multi-window performance (indices, ETFs, asset classes), periodic returns, sector relative
strength and rotation, dispersion, and leadership concentration (cap-weight vs equal-weight)."""
from __future__ import annotations

import math
from datetime import timedelta

import duckdb

from imrl.config import load_yaml
from imrl.market.common import WINDOWS, instrument_for_symbol, series, sessions, window_return, window_start

METHOD_VERSION = "performance-v1"
BENCH = "NSE_IDX:NIFTY_50"
SECTOR_CATS = ("sector", "thematic")
CONCENTRATION = [("Nifty 100 vs Equal Weight", "NSE_IDX:NIFTY_100", "NSE_IDX:NIFTY100_EQUAL_WEIGHT"),
                 ("Nifty 50 vs Equal Weight", "NSE_IDX:NIFTY_50", "NSE_IDX:NIFTY50_EQUAL_WEIGHT")]


def build_periodic(con: duckdb.DuckDBPyConnection) -> int:
    """Weekly and monthly compound returns from daily log returns, with the number of days used."""
    con.execute(f"""CREATE OR REPLACE TABLE returns_periodic AS
        WITH r AS (SELECT instrument_id, obs_date, arg_max(ret_log, source_id = 'nse_cm_bhavcopy') AS ret_log
                   FROM returns_daily GROUP BY 1, 2)
        SELECT instrument_id, 'W' AS period, date_trunc('week', obs_date)::DATE AS period_start, max(obs_date) AS period_end,
               (exp(sum(ret_log)) - 1) AS ret, count(*) AS n_days, '{METHOD_VERSION}' AS method_version FROM r GROUP BY 1, 3
        UNION ALL
        SELECT instrument_id, 'M', date_trunc('month', obs_date)::DATE, max(obs_date), (exp(sum(ret_log)) - 1), count(*),
               '{METHOD_VERSION}' FROM r GROUP BY 1, 3""")
    return con.execute("SELECT count(*) FROM returns_periodic").fetchone()[0]


def _targets(con, settings) -> list[tuple[str, str, str]]:
    """(instrument_id, label, kind) for every series the performance table covers."""
    out = [(i, n, f"index:{c}") for i, n, c in con.execute(
        """SELECT instrument_id, name, coalesce(category, asset_class) FROM instruments
           WHERE asset_class IN ('equity_index','bond_index','volatility_index','money_market_index')""").fetchall()]
    cfg = load_yaml(settings.config_dir / "etf_benchmarks.yaml")
    seen = set()
    for e in cfg["etfs"] + [a for a in cfg["asset_classes"] if "symbol" in a]:
        iid = instrument_for_symbol(con, e["symbol"])
        if iid and iid not in seen:
            seen.add(iid)
            out.append((iid, e["symbol"], "etf"))
    return out


def build_windows(con: duckdb.DuckDBPyConnection, settings) -> int:
    cal = sessions(con)
    last = cal[-1]
    con.execute("""CREATE OR REPLACE TABLE perf_windows (instrument_id VARCHAR, label VARCHAR, kind VARCHAR,
        "window" VARCHAR, start_date DATE, end_date DATE, ret DOUBLE, n_sessions INTEGER, coverage DOUBLE,
        method_version VARCHAR)""")
    rows = []
    for iid, label, kind in _targets(con, settings):
        rets = series(con, iid)
        for w, days in WINDOWS:
            start = window_start(last, days)
            r, n, cov = window_return(rets, cal, start, last)
            rows.append([iid, label, kind, w, start, last, r, n, cov, METHOD_VERSION])
    con.executemany(f"INSERT INTO perf_windows VALUES ({','.join('?' * 10)})", rows)
    return len(rows)


def build_rotation(con: duckdb.DuckDBPyConnection, months: int = 13) -> int:
    """At each of the last `months` month-ends: 3-month return of each sector/thematic index relative
    to Nifty 50, and its rank (1 = strongest). Plus cross-sectional dispersion of 1-month returns."""
    cal = sessions(con)
    month_ends = sorted({max(d for d in cal if (d.year, d.month) == (y, m)) for y, m in {(d.year, d.month) for d in cal}})
    month_ends = [d for d in month_ends if d != cal[-1]][-months + 1:] + [cal[-1]]   # latest session counts as "now"
    ids = [r for r in con.execute(f"SELECT instrument_id, name FROM instruments WHERE category IN {SECTOR_CATS}").fetchall()]
    bench = series(con, BENCH)
    sr = {i: series(con, i) for i, _ in ids}
    con.execute("""CREATE OR REPLACE TABLE sector_rotation (as_of DATE, instrument_id VARCHAR, name VARCHAR,
        ret_3m DOUBLE, rel_3m DOUBLE, ret_1m DOUBLE, rank_3m INTEGER, method_version VARCHAR)""")
    rows = []
    for me in month_ends:
        b3, _, _ = window_return(bench, cal, me - timedelta(days=91), me)
        cell = []
        for i, name in ids:
            r3, _, _ = window_return(sr[i], cal, me - timedelta(days=91), me)
            r1, _, _ = window_return(sr[i], cal, me - timedelta(days=30), me)
            rel = None if r3 is None or b3 is None else (1 + r3) / (1 + b3) - 1
            cell.append([me, i, name, r3, rel, r1])
        ranked = sorted([c for c in cell if c[4] is not None], key=lambda c: -c[4])
        rank = {c[1]: k + 1 for k, c in enumerate(ranked)}
        rows += [c + [rank.get(c[1]), METHOD_VERSION] for c in cell]
    con.executemany(f"INSERT INTO sector_rotation VALUES ({','.join('?' * 8)})", rows)
    return len(rows)


def build_concentration(con: duckdb.DuckDBPyConnection) -> int:
    """Cap-weighted minus equal-weighted return over each window: positive = gains concentrated in
    the largest constituents."""
    cal = sessions(con)
    last = cal[-1]
    con.execute("""CREATE OR REPLACE TABLE concentration (pair VARCHAR, "window" VARCHAR, start_date DATE, end_date DATE,
        cap_ret DOUBLE, ew_ret DOUBLE, spread DOUBLE, n_sessions INTEGER, method_version VARCHAR)""")
    rows = []
    for name, cap, ew in CONCENTRATION:
        a, b = series(con, cap), series(con, ew)
        for w, days in WINDOWS:
            start = window_start(last, days)
            ra, n, _ = window_return(a, cal, start, last)
            rb, _, _ = window_return(b, cal, start, last)
            rows.append([name, w, start, last, ra, rb, None if ra is None or rb is None else (1 + ra) / (1 + rb) - 1,
                         n, METHOD_VERSION])
    con.executemany(f"INSERT INTO concentration VALUES ({','.join('?' * 9)})", rows)
    return len(rows)


def annualised_vol(rets: dict, cal, n: int = 250) -> float | None:
    xs = [rets[d] for d in cal[-n:] if d in rets]
    if len(xs) < 0.95 * n:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) * 252)
