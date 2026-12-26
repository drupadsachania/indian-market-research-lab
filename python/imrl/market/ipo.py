"""NEW NSE LISTINGS detected from the bhavcopy and their post-listing performance.

A new listing = an INE ISIN whose first appearance is after a 15-session buffer from the start of
bhavcopy history, with a symbol never seen before under any ISIN (excludes most ISIN changes from
splits), and a symbol WITHOUT a '-' suffix (excludes rights entitlements -RE/-RE1.., partly paid
and similar temporary instruments). Segments: main board (EQ/BE/BZ) and SME (SM/ST/SZ).
Performance runs from the listing-day CLOSE over the next 5 / 21 / 63 market sessions, only if the
security traded on every one of them (exchange-adjusted returns), with Nifty 500 over the same dates.

LIMITATIONS: this is a superset of IPOs. Companies newly listing on NSE after being BSE-only, and
migrations from BSE's SME platform, look identical here; separating them needs the BSE bhavcopy
(backlog). There is no issue-price source, so listing gains versus the offer price are unknown.
Demergers with new symbols are also included."""
from __future__ import annotations

import math

import duckdb

from imrl.market.common import REGISTERED_STOCK_START, series, sessions

METHOD_VERSION = "listings-v3"   # v2: excludes '-' suffix symbols (rights entitlements etc.); v3: bonus/split-adjusted base
HORIZONS = {"1w": 5, "1m": 21, "3m": 63}
BENCH = "NSE_IDX:NIFTY_500"


def build(con: duckdb.DuckDBPyConnection, start=REGISTERED_STOCK_START) -> int:
    """Listings on or after `start`, detected from bars on or after `start` only (registered definition)."""
    cal = sessions(con)
    pos = {d: i for i, d in enumerate(cal)}
    cm_start = con.execute("SELECT min(obs_date) FROM cm_bar_extras WHERE obs_date >= ?", [start]).fetchone()[0]
    buffer_end = sorted(d for d in cal if d >= cm_start)[15]
    listings = con.execute("""
        WITH first_isin AS (SELECT isin, min(obs_date) AS d FROM cm_bar_extras WHERE isin LIKE 'INE%'
                            AND series IN ('EQ','BE','BZ','SM','ST','SZ') AND obs_date >= ? GROUP BY 1),
             first_sym AS (SELECT symbol, min(obs_date) AS d FROM cm_bar_extras WHERE obs_date >= ? GROUP BY 1),
             day1 AS (SELECT e.isin, e.symbol, e.series, e.instrument_id, e.obs_date, p.open, p.close, p.volume,
                             row_number() OVER (PARTITION BY e.isin ORDER BY e.source_id = 'nse_cm_bhavcopy' DESC) rn
                      FROM cm_bar_extras e JOIN first_isin f ON f.isin = e.isin AND f.d = e.obs_date
                      JOIN price_bars p USING (instrument_id, obs_date, source_id))
        SELECT d.isin, d.symbol, CASE WHEN d.series IN ('SM','ST','SZ') THEN 'SME' ELSE 'Main board' END, d.obs_date,
               d.open, d.close
        FROM day1 d JOIN first_sym s ON s.symbol = d.symbol AND s.d = d.obs_date
        WHERE d.rn = 1 AND d.obs_date >= ? AND d.symbol NOT LIKE '%-%' ORDER BY d.obs_date""", [start, start, buffer_end]).fetchall()
    bench = series(con, BENCH)
    con.execute("""CREATE OR REPLACE TABLE ipo_listings (isin VARCHAR, symbol VARCHAR, segment VARCHAR, list_date DATE,
        day1_open DOUBLE, day1_close DOUBLE, day1_ret DOUBLE, ret_1w DOUBLE, ret_1m DOUBLE, ret_3m DOUBLE,
        bench_1w DOUBLE, bench_1m DOUBLE, bench_3m DOUBLE, method_version VARCHAR)""")
    has_adj = con.execute("""SELECT count(*) FROM information_schema.columns
                             WHERE table_name = 'returns_daily' AND column_name = 'ca_factor'""").fetchone()[0] > 0
    base = "coalesce(r.base_close, e.prev_close_published)" if has_adj else "e.prev_close_published"
    adj_join = ("""LEFT JOIN (SELECT instrument_id, obs_date, source_id, base_close FROM returns_daily
                              WHERE ca_factor IS NOT NULL) r USING (instrument_id, obs_date, source_id)"""
                if has_adj else "")
    rows = []
    for isin, sym, seg, d0, op, cl in listings:
        # ISIN-level returns ACROSS series changes (SME ST->SM, main board BE->EQ): close vs NSE's published
        # previous close, valid only when the ISIN also traded in the immediately preceding session.
        # On bonus/split ex-dates the base is the corporate-action-adjusted one from returns_daily.
        bars = con.execute(f"""SELECT e.obs_date, arg_max(ln(p.close / {base}), e.source_id = 'nse_cm_bhavcopy')
                              FROM cm_bar_extras e JOIN price_bars p USING (instrument_id, obs_date, source_id)
                              {adj_join}
                              WHERE e.isin = ? AND e.prev_close_published > 0 AND p.close > 0 GROUP BY 1""", [isin]).fetchall()
        traded = {d for d, _ in bars}
        rets = {d: r for d, r in bars if pos.get(d, 0) > 0 and cal[pos[d] - 1] in traded}
        out = {}
        for h, k in HORIZONS.items():
            i0 = pos.get(d0)
            path = cal[i0 + 1:i0 + 1 + k] if i0 is not None else []
            ok = len(path) == k and all(x in rets for x in path)
            out[h] = math.expm1(sum(rets[x] for x in path)) if ok else None
            bok = ok and all(x in bench for x in path)
            out["b" + h] = math.expm1(sum(bench[x] for x in path)) if bok else None
        rows.append([isin, sym, seg, d0, op, cl, (cl / op - 1) if op and op > 0 else None,
                     out["1w"], out["1m"], out["3m"], out["b1w"], out["b1m"], out["b3m"], METHOD_VERSION])
    con.executemany(f"INSERT INTO ipo_listings VALUES ({','.join('?' * 14)})", rows)
    return len(rows)
