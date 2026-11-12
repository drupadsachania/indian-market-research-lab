"""Daily market breadth over NSE main-board equities (series EQ, ISIN INE*).

Advance/decline is judged against the exchange's PUBLISHED previous close, so split/bonus ex-dates
don't register as declines. When both bhavcopy formats exist for a date (only 5 Jul 2024), UDiFF
is used. Securities that didn't trade aren't in the bhavcopy and aren't counted."""
from __future__ import annotations

import duckdb

METHOD_VERSION = "breadth-v1"


def build(con: duckdb.DuckDBPyConnection) -> int:
    con.execute(f"""
        CREATE OR REPLACE TABLE breadth_daily AS
        WITH eq AS (
            SELECT e.obs_date, e.source_id, p.close, e.prev_close_published AS prev
            FROM cm_bar_extras e
            JOIN price_bars p USING (instrument_id, obs_date, source_id)
            WHERE e.series = 'EQ' AND e.isin LIKE 'INE%' AND e.prev_close_published > 0),
        pick AS (  -- one source per date, preferring UDiFF
            SELECT obs_date, CASE WHEN bool_or(source_id = 'nse_cm_bhavcopy') THEN 'nse_cm_bhavcopy'
                                  ELSE 'nse_cm_bhavcopy_legacy' END AS source_id
            FROM eq GROUP BY 1)
        SELECT eq.obs_date, eq.source_id, 'EQ main board' AS universe, count(*) AS n,
               count(*) FILTER (close > prev) AS advances, count(*) FILTER (close < prev) AS declines,
               count(*) FILTER (close = prev) AS unchanged,
               count(*) FILTER (close > prev) / NULLIF(count(*) FILTER (close < prev), 0) AS ad_ratio,
               (count(*) FILTER (close > prev) - count(*) FILTER (close < prev)) / count(*) AS net_breadth,
               '{METHOD_VERSION}' AS method_version
        FROM eq JOIN pick USING (obs_date, source_id)
        GROUP BY ALL ORDER BY 1""")
    return con.execute("SELECT count(*) FROM breadth_daily").fetchone()[0]
