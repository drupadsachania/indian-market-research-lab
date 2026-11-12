"""Derivatives positioning from the slim F&O table (research only).

Per session, for NIFTY and BANKNIFTY:
  * put/call open-interest ratio for the nearest expiry and for all stored expiries. CAVEAT: only
    strikes within ±10% and the 3 nearest expiries are stored, so this is NOT a full-chain PCR.
  * near-month future basis = settle / underlying - 1, annualised over the days to expiry
  * total futures OI across expiries and its change versus the previous session.
Latest session, stock futures: OI change vs price change per underlying (counts in four
quadrants plus the largest OI changes). Descriptive only; no positioning "signals"."""
from __future__ import annotations

import duckdb

METHOD_VERSION = "derivatives-v1"


def build(con: duckdb.DuckDBPyConnection) -> int:
    con.execute(f"""CREATE OR REPLACE TABLE deriv_index_daily AS
        WITH opt AS (
            SELECT obs_date, underlying, expiry, option_type, sum(open_interest) AS oi,
                   dense_rank() OVER (PARTITION BY obs_date, underlying ORDER BY expiry) AS er
            FROM fo_bars WHERE instrument_type = 'IDO' GROUP BY obs_date, underlying, expiry, option_type),
        pcr AS (
            SELECT obs_date, underlying,
                   sum(oi) FILTER (option_type = 'PE' AND er = 1) / NULLIF(sum(oi) FILTER (option_type = 'CE' AND er = 1), 0) AS pcr_near,
                   sum(oi) FILTER (option_type = 'PE') / NULLIF(sum(oi) FILTER (option_type = 'CE'), 0) AS pcr_all,
                   sum(oi) FILTER (option_type = 'CE') AS call_oi, sum(oi) FILTER (option_type = 'PE') AS put_oi
            FROM opt GROUP BY 1, 2),
        fut AS (
            SELECT obs_date, underlying, sum(open_interest) AS fut_oi,
                   arg_min(settle / underlying_price - 1, expiry) AS basis_near,
                   arg_min(expiry, expiry) AS near_expiry
            FROM fo_bars WHERE instrument_type = 'IDF' GROUP BY 1, 2)
        SELECT p.obs_date, p.underlying, p.pcr_near, p.pcr_all, p.call_oi, p.put_oi, f.fut_oi,
               f.fut_oi - lag(f.fut_oi) OVER (PARTITION BY p.underlying ORDER BY p.obs_date) AS fut_oi_change,
               f.basis_near, datediff('day', p.obs_date, f.near_expiry) AS days_to_expiry,
               CASE WHEN datediff('day', p.obs_date, f.near_expiry) > 0
                    THEN f.basis_near * 365.0 / datediff('day', p.obs_date, f.near_expiry) END AS basis_annualised,
               '{METHOD_VERSION}' AS method_version
        FROM pcr p LEFT JOIN fut f USING (obs_date, underlying)
        WHERE p.underlying IN ('NIFTY', 'BANKNIFTY') ORDER BY 1, 2""")
    con.execute(f"""CREATE OR REPLACE TABLE deriv_stock_latest AS
        WITH d AS (SELECT DISTINCT obs_date FROM fo_bars ORDER BY 1 DESC LIMIT 2),
             agg AS (SELECT obs_date, underlying, sum(open_interest) AS oi, any_value(underlying_price) AS px
                     FROM fo_bars WHERE instrument_type = 'STF' AND obs_date IN (SELECT obs_date FROM d) GROUP BY 1, 2),
             cur AS (SELECT * FROM agg WHERE obs_date = (SELECT max(obs_date) FROM d)),
             prv AS (SELECT * FROM agg WHERE obs_date = (SELECT min(obs_date) FROM d))
        SELECT cur.obs_date, cur.underlying, cur.oi, cur.oi / NULLIF(prv.oi, 0) - 1 AS oi_change,
               cur.px / NULLIF(prv.px, 0) - 1 AS price_change, '{METHOD_VERSION}' AS method_version
        FROM cur JOIN prv USING (underlying)""")
    return con.execute("SELECT count(*) FROM deriv_index_daily").fetchone()[0]
