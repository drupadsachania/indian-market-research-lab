"""Significant daily moves and the events published for the same session (assoc-v1).

A link is a CO-OCCURRENCE: the event's session_date equals the move's date and the event names the
moving instrument (or its sector, or is a market-wide event for Nifty 50). It never establishes that
the event caused the move: the news may report the move, follow it, or be unrelated.

Significant move (point-in-time, sigma = std of the previous 60 daily log returns, >= 40 present):
* indices (Nifty 50, sector and thematic): |r| >= 2 sigma
* main-board stocks (EQ): |r| >= max(5%, 3 sigma) and turnover >= Rs 5 crore that day."""
from __future__ import annotations

from datetime import date

import duckdb

from imrl.events.extract import EXTRACTOR_VERSION

METHOD_VERSION = "assoc-v1"
MARKET_CATS = ("rbi_policy", "economic_release", "government_policy", "global_economy", "geopolitics",
               "market_commentary")


def build(con: duckdb.DuckDBPyConnection, rules) -> dict:
    first = con.execute("SELECT min(session_date) FROM events WHERE extractor_version = ?",
                        [EXTRACTOR_VERSION]).fetchone()[0]
    if first is None:                       # no events yet: same tables, zero rows
        first = date(9999, 1, 1)
    has_ca = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = 'corporate_action_sightings'"
    ).fetchone()[0] > 0
    ca_guard = (
        """AND NOT (x.symbol IS NOT NULL AND abs(s.ret) > 0.35 AND EXISTS (
                 SELECT 1 FROM corporate_action_sightings ca
                 WHERE ca.symbol = x.symbol AND ca.kind IN ('bonus', 'split')
                   AND ca.ex_date IS NOT NULL
                   AND s.obs_date BETWEEN ca.ex_date - INTERVAL 1 DAY AND ca.ex_date + INTERVAL 1 DAY))"""
        if has_ca else ""
    )
    con.execute(f"""CREATE OR REPLACE TABLE significant_moves AS
        WITH r AS (SELECT instrument_id, obs_date, arg_max(ret_log, source_id = 'nse_cm_bhavcopy') AS ret
                   FROM returns_daily WHERE quality = 'validated' GROUP BY 1, 2),
             s AS (SELECT r.*, stddev_samp(ret) OVER w AS sigma, count(ret) OVER w AS n_prior
                   FROM r WINDOW w AS (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING)),
             tv AS (SELECT instrument_id, obs_date, max(turnover) AS turnover FROM price_bars GROUP BY 1, 2)
        SELECT s.instrument_id, s.obs_date, s.ret, s.sigma, s.ret / s.sigma AS z,
               CASE WHEN i.asset_class = 'equity_index' THEN 'index' ELSE 'stock' END AS kind,
               coalesce(i.name, x.symbol) AS label, x.symbol, tv.turnover, ? AS method_version
        FROM s LEFT JOIN instruments i USING (instrument_id)
        LEFT JOIN (SELECT instrument_id, arg_max(symbol, obs_date) AS symbol FROM cm_bar_extras
                   WHERE series = 'EQ' GROUP BY 1) x USING (instrument_id)
        LEFT JOIN tv USING (instrument_id, obs_date)
        WHERE s.obs_date >= ? AND s.n_prior >= 40 AND s.sigma > 0 AND (
              (i.asset_class = 'equity_index' AND (i.category IN ('sector','thematic') OR s.instrument_id = 'NSE_IDX:NIFTY_50')
               AND abs(s.ret) >= 2 * s.sigma)
           OR (x.symbol IS NOT NULL AND abs(s.ret) >= greatest(ln(1.05), 3 * s.sigma) AND tv.turnover >= 5e7))
          {ca_guard}""",
                [METHOD_VERSION, first])
    sec_map = [(ind, sec) for ind, sec in rules.industry_to_sector.items()]
    con.execute("CREATE OR REPLACE TEMP TABLE industry_sector (industry VARCHAR, sector VARCHAR)")
    con.executemany("INSERT INTO industry_sector VALUES (?, ?)", sec_map)
    con.execute(f"""CREATE OR REPLACE TABLE event_market_links AS
        WITH ev AS (SELECT e.*, n.title FROM events e JOIN news_items n USING (item_id)
                    WHERE coalesce(e.sentiment_model, '') NOT LIKE 'skipped%' AND e.extractor_version = '{EXTRACTOR_VERSION}'),
             ent AS (SELECT * FROM event_entities WHERE extractor_version = '{EXTRACTOR_VERSION}'),
             stock_sector AS (SELECT DISTINCT c.symbol, s.sector FROM index_constituents c
                              JOIN industry_sector s USING (industry) WHERE c.index_id = 'NSE_IDX:NIFTY_500'),
             l AS (
               SELECT m.obs_date, m.instrument_id, ev.item_id, 'stock named in event' AS link_basis
               FROM significant_moves m JOIN ent ON ent.entity_type = 'stock' AND ent.entity_id = m.symbol
               JOIN ev ON ev.item_id = ent.item_id AND ev.session_date = m.obs_date WHERE m.kind = 'stock'
               UNION
               SELECT m.obs_date, m.instrument_id, ev.item_id, 'sector named in event'
               FROM significant_moves m JOIN ent ON ent.entity_type = 'sector' AND ent.entity_id = m.instrument_id
               JOIN ev ON ev.item_id = ent.item_id AND ev.session_date = m.obs_date WHERE m.kind = 'index'
               UNION
               SELECT m.obs_date, m.instrument_id, ev.item_id, 'event on a sector constituent'
               FROM significant_moves m JOIN stock_sector ss ON ss.sector = m.instrument_id
               JOIN ent ON ent.entity_type = 'stock' AND ent.entity_id = ss.symbol
               JOIN ev ON ev.item_id = ent.item_id AND ev.session_date = m.obs_date
               WHERE m.kind = 'index' AND ev.source_reliability = 'official'
               UNION
               SELECT m.obs_date, m.instrument_id, ev.item_id, 'market-wide event'
               FROM significant_moves m JOIN ev ON ev.session_date = m.obs_date AND ev.category IN {MARKET_CATS}
               WHERE m.instrument_id = 'NSE_IDX:NIFTY_50')
        SELECT l.obs_date AS session_date, l.instrument_id, m.label, m.ret, m.z, l.item_id, l.link_basis,
               ev.category, ev.direction, ev.source_reliability, ev.title,
               CASE WHEN ev.direction IN ('positive','negative')
                    THEN (ev.direction = 'positive') = (m.ret > 0) END AS tone_matches_move,
               'contemporaneous (not causal)' AS relation, '{METHOD_VERSION}' AS method_version
        FROM l JOIN significant_moves m USING (obs_date, instrument_id) JOIN ev USING (item_id)""")
    return {"moves": con.execute("SELECT count(*) FROM significant_moves").fetchone()[0],
            "links": con.execute("SELECT count(*) FROM event_market_links").fetchone()[0]}
