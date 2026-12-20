"""Index valuation snapshot: latest P/E, P/B, dividend yield, full-history empirical
percentiles, trailing annualized log drifts, and earnings-yield vs overnight-rate ERP proxy."""
from __future__ import annotations

import duckdb

METHOD_VERSION = "valuations-v1"
RATE_BENCHMARK = "NSE_IDX:RATE_1D"


def build(con: duckdb.DuckDBPyConnection) -> int:
    """Build `index_valuations_latest` from `observations` and `returns_daily`. Returns row count."""
    con.execute("""
        CREATE OR REPLACE TABLE index_valuations_latest (
            instrument_id   VARCHAR,
            obs_date        DATE,
            pe              DOUBLE,
            pb              DOUBLE,
            div_yield       DOUBLE,
            earnings_yield  DOUBLE,
            pe_pct          DOUBLE,
            pb_pct          DOUBLE,
            dy_pct          DOUBLE,
            n_pe            INTEGER,
            drift_3m        DOUBLE,
            drift_1y        DOUBLE,
            drift_3y        DOUBLE,
            erp_proxy       DOUBLE,
            method_version  VARCHAR
        )
    """)
    has_obs = con.execute("""
        SELECT count(*) FROM observations
        WHERE value IS NOT NULL
          AND (series_id LIKE '%:PE' OR series_id LIKE '%:PB' OR series_id LIKE '%:DIV_YIELD')
    """).fetchone()[0] > 0
    if not has_obs:
        return 0

    has_returns = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = 'returns_daily'"
    ).fetchone()[0] > 0

    drifts_cte = (
        """
        ret_ranked AS (
            SELECT instrument_id, ret_log,
                   row_number() OVER (PARTITION BY instrument_id ORDER BY obs_date DESC) AS rn
            FROM returns_daily
            WHERE ret_log IS NOT NULL
        ),
        drifts AS (
            SELECT instrument_id,
                   CASE WHEN count(*) FILTER (WHERE rn <= 63) = 63
                        THEN sum(ret_log) FILTER (WHERE rn <= 63) * (252.0 / 63.0) END AS drift_3m,
                   CASE WHEN count(*) FILTER (WHERE rn <= 252) = 252
                        THEN sum(ret_log) FILTER (WHERE rn <= 252) END AS drift_1y,
                   CASE WHEN count(*) FILTER (WHERE rn <= 756) = 756
                        THEN sum(ret_log) FILTER (WHERE rn <= 756) * (252.0 / 756.0) END AS drift_3y
            FROM ret_ranked
            GROUP BY instrument_id
        ),
        rate_1d AS (
            SELECT drift_1y * 100.0 AS rate_1d_ann
            FROM drifts
            WHERE instrument_id = '""" + RATE_BENCHMARK + """'
        )"""
        if has_returns
        else """
        drifts AS (
            SELECT NULL::VARCHAR AS instrument_id,
                   NULL::DOUBLE AS drift_3m, NULL::DOUBLE AS drift_1y, NULL::DOUBLE AS drift_3y
            WHERE FALSE
        ),
        rate_1d AS (
            SELECT NULL::DOUBLE AS rate_1d_ann
        )"""
    )

    con.execute(f"""
        INSERT INTO index_valuations_latest
        WITH obs_dedup AS (
            SELECT series_id, obs_date, value
            FROM observations
            WHERE value IS NOT NULL
              AND (series_id LIKE '%:PE' OR series_id LIKE '%:PB' OR series_id LIKE '%:DIV_YIELD')
            QUALIFY row_number() OVER (PARTITION BY series_id, obs_date ORDER BY vintage DESC) = 1
        ),
        parsed AS (
            SELECT CASE
                       WHEN series_id LIKE '%:DIV_YIELD' THEN left(series_id, length(series_id) - 10)
                       ELSE left(series_id, length(series_id) - 3)
                   END AS instrument_id,
                   CASE
                       WHEN series_id LIKE '%:PE' THEN 'PE'
                       WHEN series_id LIKE '%:PB' THEN 'PB'
                       ELSE 'DIV_YIELD'
                   END AS metric,
                   obs_date,
                   value
            FROM obs_dedup
        ),
        latest_metric AS (
            SELECT instrument_id, metric, obs_date, value
            FROM parsed
            QUALIFY row_number() OVER (PARTITION BY instrument_id, metric ORDER BY obs_date DESC) = 1
        ),
        metric_stats AS (
            SELECT p.instrument_id, p.metric,
                   l.obs_date,
                   l.value AS latest_val,
                   count(*) FILTER (WHERE p.value <= l.value) * 1.0 / count(*) AS pct,
                   count(*)::INTEGER AS n_obs
            FROM parsed p
            JOIN latest_metric l USING (instrument_id, metric)
            GROUP BY p.instrument_id, p.metric, l.obs_date, l.value
        ),
        pivoted AS (
            SELECT instrument_id,
                   max(obs_date) AS obs_date,
                   max(latest_val) FILTER (WHERE metric = 'PE') AS pe,
                   max(latest_val) FILTER (WHERE metric = 'PB') AS pb,
                   max(latest_val) FILTER (WHERE metric = 'DIV_YIELD') AS div_yield,
                   max(pct) FILTER (WHERE metric = 'PE') AS pe_pct,
                   max(pct) FILTER (WHERE metric = 'PB') AS pb_pct,
                   max(pct) FILTER (WHERE metric = 'DIV_YIELD') AS dy_pct,
                   coalesce(max(n_obs) FILTER (WHERE metric = 'PE'), 0)::INTEGER AS n_pe
            FROM metric_stats
            GROUP BY instrument_id
        ),
        {drifts_cte}
        SELECT p.instrument_id,
               p.obs_date,
               p.pe,
               p.pb,
               p.div_yield,
               CASE WHEN p.pe > 0 THEN 100.0 / p.pe ELSE NULL END AS earnings_yield,
               p.pe_pct,
               p.pb_pct,
               p.dy_pct,
               p.n_pe,
               d.drift_3m,
               d.drift_1y,
               d.drift_3y,
               CASE WHEN p.pe > 0 AND r.rate_1d_ann IS NOT NULL
                    THEN (100.0 / p.pe) - r.rate_1d_ann
                    ELSE NULL END AS erp_proxy,
               '{METHOD_VERSION}' AS method_version
        FROM pivoted p
        LEFT JOIN drifts d USING (instrument_id)
        LEFT JOIN (SELECT max(rate_1d_ann) AS rate_1d_ann FROM rate_1d) r ON TRUE
        ORDER BY p.instrument_id
    """)
    return con.execute("SELECT count(*) FROM index_valuations_latest").fetchone()[0]
