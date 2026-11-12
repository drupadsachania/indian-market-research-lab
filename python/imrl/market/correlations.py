"""Rolling correlations of daily log returns (60 and 250 sessions) for each index vs Nifty 50, and
for cross-asset pairs (equity-bond, equity-gold, bond-gold), computed in SQL with window functions.
Flags correlations at an extreme of their own ~3-year range: "changing relationships", which are
observations, not causes."""
from __future__ import annotations

import duckdb
import numpy as np

from imrl.market.common import instrument_for_symbol, series

METHOD_VERSION = "correlations-v1"
BENCH = "NSE_IDX:NIFTY_50"
WINDOWS = (60, 250)
EXTREME_LOOKBACK = 750   # ~3 years of daily correlation values


def _pairs(con) -> list[tuple[str, str]]:
    idx = [r[0] for r in con.execute("""SELECT instrument_id FROM instruments
              WHERE asset_class = 'equity_index' AND instrument_id <> ? ORDER BY 1""", [BENCH]).fetchall()]
    pairs = [(i, BENCH) for i in idx]
    gold = instrument_for_symbol(con, "GOLDBEES")
    pairs += [(BENCH, "NSE_IDX:GSEC_COMPOSITE"), (BENCH, "NSE_IDX:GSEC_10Y_BENCHMARK")]
    if gold:
        pairs += [(BENCH, gold), ("NSE_IDX:GSEC_COMPOSITE", gold)]
    return pairs


def build(con: duckdb.DuckDBPyConnection) -> int:
    pairs = _pairs(con)
    con.execute("CREATE OR REPLACE TEMP TABLE corr_pairs (a VARCHAR, b VARCHAR)")
    con.executemany("INSERT INTO corr_pairs VALUES (?, ?)", pairs)
    ids = sorted({x for p in pairs for x in p})
    union = " UNION ALL ".join(
        f"""SELECT a, b, {w} AS "window", obs_date,
                   corr(x, y) OVER (PARTITION BY a, b ORDER BY obs_date ROWS BETWEEN {w - 1} PRECEDING AND CURRENT ROW) AS corr,
                   count(*) OVER (PARTITION BY a, b ORDER BY obs_date ROWS BETWEEN {w - 1} PRECEDING AND CURRENT ROW) AS n
            FROM j""" for w in WINDOWS)
    con.execute(f"""CREATE OR REPLACE TABLE corr_rolling AS
        WITH r AS (SELECT instrument_id, obs_date, arg_max(ret_log, source_id = 'nse_cm_bhavcopy') AS ret
                   FROM returns_daily WHERE list_contains(?, instrument_id) GROUP BY 1, 2),
             j AS (SELECT p.a, p.b, ra.obs_date, ra.ret AS x, rb.ret AS y
                   FROM corr_pairs p JOIN r ra ON ra.instrument_id = p.a
                   JOIN r rb ON rb.instrument_id = p.b AND rb.obs_date = ra.obs_date),
             c AS ({union})
        SELECT a, b, "window", obs_date, corr, '{METHOD_VERSION}' AS method_version
        FROM c WHERE n = "window" AND corr IS NOT NULL""", [ids])
    con.execute(f"""CREATE OR REPLACE TABLE corr_latest AS
        WITH h AS (SELECT *, row_number() OVER (PARTITION BY a, b, "window" ORDER BY obs_date DESC) AS k FROM corr_rolling),
             cur AS (SELECT a, b, "window", obs_date AS as_of, corr FROM h WHERE k = 1),
             hist AS (SELECT a, b, "window", count(*) AS n_values, min(corr) AS min_3y, max(corr) AS max_3y,
                             list(corr) AS vals FROM h WHERE k <= {EXTREME_LOOKBACK} GROUP BY 1, 2, 3)
        SELECT cur.a, cur.b, cur."window", cur.as_of, cur.corr, hist.n_values,
               len(list_filter(hist.vals, lambda v: v < cur.corr)) / hist.n_values AS pct_rank_3y,
               hist.min_3y, hist.max_3y,
               CASE WHEN len(list_filter(hist.vals, lambda v: v < cur.corr)) / hist.n_values >= 0.95 THEN 'high (top 5% of 3y)'
                    WHEN len(list_filter(hist.vals, lambda v: v < cur.corr)) / hist.n_values <= 0.05 THEN 'low (bottom 5% of 3y)'
                    ELSE '' END AS extreme,
               '{METHOD_VERSION}' AS method_version
        FROM cur JOIN hist USING (a, b, "window")""")
    return con.execute("SELECT count(*) FROM corr_latest").fetchone()[0]


def matrix(con, ids: list[str], n: int = 250) -> tuple[list[str], np.ndarray, int]:
    """Correlation matrix over the last n sessions common to all ids."""
    ss = {i: series(con, i) for i in ids}
    common = sorted(set.intersection(*(set(s) for s in ss.values())))[-n:]
    m = np.array([[ss[i][d] for d in common] for i in ids])
    return ids, np.corrcoef(m), len(common)
