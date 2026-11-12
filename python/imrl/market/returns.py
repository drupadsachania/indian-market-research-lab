"""Daily returns, computed only between CONSECUTIVE sessions of the same source.

* Indices and other non-bhavcopy series: close-to-close.
* Bhavcopy securities: close vs the exchange's PUBLISHED previous close (cm_bar_extras), which NSE
  adjusts on split/bonus ex-dates, so those days don't show up as fake crashes. When our stored
  previous close differs from the published one, the row is marked `prev_close_adjusted`, a
  corporate-action candidate.
A return is produced only if the instrument also traded in the immediately preceding session.
"""
from __future__ import annotations

import duckdb

METHOD_VERSION = "returns-v1"
CM_SOURCES = ("nse_cm_bhavcopy", "nse_cm_bhavcopy_legacy")


def build(con: duckdb.DuckDBPyConnection) -> dict:
    con.execute(f"""
        CREATE OR REPLACE TABLE returns_daily AS
        WITH sessions AS (
            SELECT source_id, obs_date,
                   lag(obs_date) OVER (PARTITION BY source_id ORDER BY obs_date) AS prev_session
            FROM (SELECT DISTINCT source_id, obs_date FROM price_bars)),
        b AS (
            SELECT p.instrument_id, p.source_id, p.obs_date, p.close, p.quality_status,
                   lag(p.obs_date) OVER w AS prev_date, lag(p.close) OVER w AS prev_close,
                   lag(p.quality_status) OVER w AS prev_quality
            FROM price_bars p WHERE p.close > 0
            WINDOW w AS (PARTITION BY p.instrument_id, p.source_id ORDER BY p.obs_date))
        SELECT b.instrument_id, b.source_id, b.obs_date, b.prev_date,
               CASE WHEN e.prev_close_published > 0 THEN 'exchange_prev_close' ELSE 'close_to_close' END AS method,
               coalesce(NULLIF(e.prev_close_published, 0), b.prev_close) AS base_close,
               b.close / coalesce(NULLIF(e.prev_close_published, 0), b.prev_close) - 1 AS ret_simple,
               ln(b.close / coalesce(NULLIF(e.prev_close_published, 0), b.prev_close)) AS ret_log,
               e.prev_close_published IS NOT NULL
                 AND abs(e.prev_close_published / b.prev_close - 1) > 0.001 AS prev_close_adjusted,
               CASE WHEN b.quality_status = 'flagged' OR b.prev_quality = 'flagged' THEN 'flagged' ELSE 'validated' END
                 AS quality,
               '{METHOD_VERSION}' AS method_version
        FROM b
        JOIN sessions s ON s.source_id = b.source_id AND s.obs_date = b.obs_date
        LEFT JOIN cm_bar_extras e ON e.instrument_id = b.instrument_id AND e.obs_date = b.obs_date
                                  AND e.source_id = b.source_id
        WHERE b.prev_date = s.prev_session AND b.prev_close > 0""")
    return dict(zip(["rows", "adjusted"], con.execute(
        "SELECT count(*), count(*) FILTER (prev_close_adjusted) FROM returns_daily").fetchone()))
