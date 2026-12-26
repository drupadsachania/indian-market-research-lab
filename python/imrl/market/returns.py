"""Daily returns, computed only between CONSECUTIVE sessions of the same source.

* Indices and other non-bhavcopy series: close-to-close.
* Bhavcopy securities: close vs the exchange's PUBLISHED previous close (cm_bar_extras). NSE almost
  never adjusts that previous close on bonus/split ex-dates (checked 2026-11-17: 1 of 271), so on an
  ex-date the base is multiplied by the corporate action's price factor (`ca_factor`, from
  corporate_action_sightings): bonus a:b -> b/(a+b); face-value split/consolidation from X to Y -> Y/X.
  The factor is not applied when the published previous close already reflects it (within 2%), or
  when applying it would make the day's move bigger rather than smaller (the price did not actually
  drop: a shifted ex-date in the sightings, or a bonus in preference shares).
  When our stored previous close differs from the published one, the row is marked
  `prev_close_adjusted`.
* Quality: a return stays `flagged` if, after any adjustment, it is still a > 35% log move within a
  day of a bonus/split sighting (unparsed ratio or a wrong ex-date) or a > 60% log move anywhere.
A return is produced only if the instrument also traded in the immediately preceding session.
"""
from __future__ import annotations

import re

import duckdb

METHOD_VERSION = "returns-v2"
CM_SOURCES = ("nse_cm_bhavcopy", "nse_cm_bhavcopy_legacy")

# NSE's 2015-2021 files also write "BON 1:2" and "STK SPT10 TO1" (never "BOND")
_BONUS = re.compile(r"BON(?:US|(?![A-Z]))\D{0,20}?(\d+)\s*:\s*(\d+)")
# "<old face value> ... TO <new face value>"; NSE's text is often run together ("FRMRS 100", "5TO RE 1",
# "CNSLDATNRE1 TO RS10"), so no word boundaries. A purpose with no value after TO is left unparsed.
_FROM_TO = re.compile(r"(\d+(?:\.\d+)?)\D{0,25}?TO\s*(?:RS|RE)?\.?\s*(\d+(?:\.\d+)?)")
_SPLIT_WORDS = ("SPLIT", "SPLT", "SUB-DIVISION", "SUBDIVISION", "SUB DIVISION", "STK SPT", "CNSLDATN",
                "CONSOLIDATION")


def ca_factors(purpose: str) -> dict[str, float]:
    """Price factors in one corporate-action purpose text, keyed by kind ('bonus', 'split').

    'BONUS 1:4' -> {'bonus': 0.8}; 'FVSPLT FRM RS 10 TO RS 2' -> {'split': 0.2};
    'CONSOLIDATION FROM RE 1 TO RS 10' -> {'split': 10.0}. Unparseable or implausible -> omitted."""
    p = purpose.upper()
    out: dict[str, float] = {}
    m = _BONUS.search(p)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if a > 0 and b > 0:
            out["bonus"] = b / (a + b)
    if any(w in p for w in _SPLIT_WORDS) or "FACE VALUE" in p:
        m = _FROM_TO.search(p)
        if m:
            old, new = float(m.group(1)), float(m.group(2))
            if old > 0 and new > 0 and old != new and 0.01 <= new / old <= 100:
                out["split"] = new / old
    return out


def _factor_table(con: duckdb.DuckDBPyConnection) -> int:
    """TEMP table _ca_factor(symbol, ex_date, factor): one combined factor per symbol and ex-date.
    A kind with conflicting ratios across sightings is left out (the quality flag still applies)."""
    con.execute("CREATE OR REPLACE TEMP TABLE _ca_factor (symbol VARCHAR, ex_date DATE, factor DOUBLE)")
    has_ca = con.execute("SELECT count(*) FROM information_schema.tables "
                         "WHERE table_name = 'corporate_action_sightings'").fetchone()[0] > 0
    if not has_ca:
        return 0
    seen: dict[tuple, dict[str, set]] = {}
    for sym, exd, purpose in con.execute(
            """SELECT DISTINCT symbol, ex_date, purpose FROM corporate_action_sightings
               WHERE ex_date IS NOT NULL AND (kind IN ('bonus', 'split') OR upper(purpose) LIKE '%BON%'
                                               OR upper(purpose) LIKE '%STK SPT%')""").fetchall():
        for kind, f in ca_factors(purpose).items():
            seen.setdefault((sym, exd), {}).setdefault(kind, set()).add(round(f, 9))
    rows = []
    for (sym, exd), kinds in seen.items():
        if all(len(v) == 1 for v in kinds.values()):
            f = 1.0
            for v in kinds.values():
                f *= next(iter(v))
            rows.append((sym, exd, f))
    if rows:
        con.executemany("INSERT INTO _ca_factor VALUES (?, ?, ?)", rows)
    return len(rows)


def build(con: duckdb.DuckDBPyConnection) -> dict:
    has_ca = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = 'corporate_action_sightings'"
    ).fetchone()[0] > 0
    ca_clause = (
        """EXISTS (
            SELECT 1 FROM corporate_action_sightings ca
            WHERE ca.symbol = c.symbol
              AND ca.kind IN ('bonus', 'split')
              AND ca.ex_date IS NOT NULL
              AND c.obs_date BETWEEN ca.ex_date - INTERVAL 1 DAY AND ca.ex_date + INTERVAL 1 DAY
        )"""
        if has_ca
        else "FALSE"
    )
    n_factors = _factor_table(con)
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
            WINDOW w AS (PARTITION BY p.instrument_id, p.source_id ORDER BY p.obs_date)),
        raw AS (
            SELECT b.*, e.prev_close_published, e.symbol,
                   coalesce(NULLIF(e.prev_close_published, 0), b.prev_close) AS base_raw
            FROM b
            JOIN sessions s ON s.source_id = b.source_id AND s.obs_date = b.obs_date
            LEFT JOIN cm_bar_extras e ON e.instrument_id = b.instrument_id AND e.obs_date = b.obs_date
                                      AND e.source_id = b.source_id
            WHERE b.prev_date = s.prev_session AND b.prev_close > 0),
        adj AS (
            SELECT r.*,
                   CASE WHEN f.factor IS NOT NULL
                         AND abs(r.base_raw / (r.prev_close * f.factor) - 1) > 0.02
                         -- plausibility: on a real ex-date the factor SHRINKS the move; on a wrong date
                         -- (stale/shifted sighting, bonus in preference shares) it would create one
                         AND abs(ln(r.close / (r.base_raw * f.factor))) < abs(ln(r.close / r.base_raw))
                        THEN f.factor END AS ca_factor
            FROM raw r
            LEFT JOIN _ca_factor f ON f.symbol = r.symbol AND f.ex_date = r.obs_date),
        calc AS (
            SELECT a.instrument_id, a.source_id, a.obs_date, a.prev_date,
                   CASE WHEN a.prev_close_published > 0 THEN 'exchange_prev_close' ELSE 'close_to_close' END AS method,
                   a.base_raw * coalesce(a.ca_factor, 1.0) AS base_close,
                   a.close / (a.base_raw * coalesce(a.ca_factor, 1.0)) - 1 AS ret_simple,
                   ln(a.close / (a.base_raw * coalesce(a.ca_factor, 1.0))) AS ret_log,
                   a.prev_close_published IS NOT NULL
                     AND abs(a.prev_close_published / a.prev_close - 1) > 0.001 AS prev_close_adjusted,
                   a.ca_factor, a.quality_status, a.prev_quality, a.symbol
            FROM adj a)
        SELECT c.instrument_id, c.source_id, c.obs_date, c.prev_date,
               c.method, c.base_close, c.ret_simple, c.ret_log, c.prev_close_adjusted,
               CASE
                   WHEN c.quality_status = 'error'
                     OR (c.method = 'close_to_close' AND c.prev_quality = 'error')
                     OR (c.method = 'close_to_close'
                         AND (c.quality_status = 'flagged' OR c.prev_quality = 'flagged')
                         AND abs(c.ret_log) > 0.35)
                     OR (abs(c.ret_log) > 0.35 AND {ca_clause})
                     OR abs(c.ret_log) > 0.60
                   THEN 'flagged'
                   ELSE 'validated'
               END AS quality,
               '{METHOD_VERSION}' AS method_version,
               c.ca_factor
        FROM calc c""")
    out = dict(zip(["rows", "adjusted", "ca_adjusted"], con.execute(
        "SELECT count(*), count(*) FILTER (prev_close_adjusted), count(ca_factor) FROM returns_daily").fetchone()))
    out["ca_factors"] = n_factors
    return out
