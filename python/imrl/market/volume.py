"""Volume anomalies on the latest session: z-score of log(volume) against the instrument's previous
60 sessions (the current day excluded). Stocks: NSE main board only, liquid names only
(average traded value >= Rs 5 crore over those 60 sessions). Unusual activity is an observation;
it is not a signal and may have mundane causes (index rebalancing, block deals, expiry)."""
from __future__ import annotations

import duckdb

METHOD_VERSION = "volume-v1"
LOOKBACK, MIN_PRIOR, MIN_TURNOVER = 60, 40, 5e7


def build(con: duckdb.DuckDBPyConnection) -> int:
    con.execute(f"""CREATE OR REPLACE TABLE volume_anomalies AS
        WITH last AS (SELECT max(obs_date) AS d FROM price_bars WHERE source_id = 'nse_cm_bhavcopy'),
        hist AS (
            SELECT p.instrument_id, p.obs_date, p.volume, p.turnover, e.symbol,
                   row_number() OVER (PARTITION BY p.instrument_id ORDER BY p.obs_date DESC) AS k
            FROM price_bars p JOIN cm_bar_extras e USING (instrument_id, obs_date, source_id)
            WHERE p.source_id = 'nse_cm_bhavcopy' AND e.series = 'EQ' AND e.isin LIKE 'INE%' AND p.volume > 0),
        stats AS (
            SELECT instrument_id, avg(ln(volume)) FILTER (k BETWEEN 2 AND {LOOKBACK + 1}) AS mu,
                   stddev_samp(ln(volume)) FILTER (k BETWEEN 2 AND {LOOKBACK + 1}) AS sd,
                   count(*) FILTER (k BETWEEN 2 AND {LOOKBACK + 1}) AS n_prior,
                   avg(turnover) FILTER (k BETWEEN 2 AND {LOOKBACK + 1}) AS avg_turnover
            FROM hist GROUP BY 1)
        SELECT h.obs_date, h.instrument_id, h.symbol, h.volume, s.n_prior, s.avg_turnover / 1e7 AS avg_turnover_cr,
               (ln(h.volume) - s.mu) / s.sd AS z, exp(ln(h.volume) - s.mu) AS volume_vs_typical,
               r.ret_simple AS ret, '{METHOD_VERSION}' AS method_version
        FROM hist h JOIN stats s USING (instrument_id) JOIN last ON h.obs_date = last.d
        LEFT JOIN returns_daily r ON r.instrument_id = h.instrument_id AND r.obs_date = h.obs_date
                                 AND r.source_id = 'nse_cm_bhavcopy'
        WHERE h.k = 1 AND s.n_prior >= {MIN_PRIOR} AND s.sd > 0 AND s.avg_turnover >= {MIN_TURNOVER}""")
    return con.execute("SELECT count(*) FROM volume_anomalies").fetchone()[0]
