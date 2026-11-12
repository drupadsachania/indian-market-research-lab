"""Coverage of daily price history per instrument.

The reference calendar is the set of dates on which the source published a file that was
loaded (for NSE index closes: the exchange's trading days as evidenced by NSE itself). For each
instrument, a 'gap' is a reference date between its first and last bar with no bar. Gaps are
reported, never filled."""
from __future__ import annotations

import duckdb


def coverage(con: duckdb.DuckDBPyConnection, source_id: str = "nse_index_close") -> list[dict]:
    rows = con.execute("""
        WITH cal AS (SELECT DISTINCT obs_date FROM file_loads l
                     JOIN raw_files f ON f.file_id = l.raw_file_id
                     WHERE l.status = 'loaded' AND f.source_id = ?),
             span AS (SELECT i.instrument_id, i.asset_class, min(p.obs_date) AS first, max(p.obs_date) AS last,
                             count(p.obs_date) AS bars,
                             count(*) FILTER (p.quality_status = 'flagged') AS flagged
                      FROM instruments i LEFT JOIN price_bars p
                           ON p.instrument_id = i.instrument_id AND p.source_id = ?
                      WHERE i.source_id = ? GROUP BY ALL)
        SELECT s.instrument_id, s.asset_class, s.first, s.last, s.bars, s.flagged,
               (SELECT count(*) FROM cal WHERE cal.obs_date BETWEEN s.first AND s.last) - s.bars AS gaps,
               CASE WHEN s.first IS NULL THEN NULL
                    ELSE round(datediff('day', s.first, s.last) / 365.25, 2) END AS years
        FROM span s ORDER BY s.first NULLS LAST, s.instrument_id""", [source_id, source_id, source_id]).fetchall()
    cols = ["instrument_id", "asset_class", "first", "last", "bars", "flagged", "gaps", "years"]
    return [dict(zip(cols, r)) for r in rows]


def weekdays_without_file(con: duckdb.DuckDBPyConnection, source_id: str = "nse_index_close") -> list:
    """Weekdays the source answered 404 for (holidays, or not published): evidence, not a calendar."""
    return [r[0] for r in con.execute("""
        SELECT DISTINCT target_date FROM fetch_events
        WHERE source_id = ? AND outcome = 'not_published' AND isodow(target_date) <= 5
          AND target_date NOT IN (SELECT target_date FROM fetch_events
                                  WHERE source_id = ? AND outcome IN ('archived', 'duplicate_content'))
        ORDER BY 1""", [source_id, source_id]).fetchall()]
