"""Daily news & filing sentiment time series (sentiment-idx-v1).

Aggregates non-routine extracted events by session_date into `news_sentiment_daily`,
computing net, official, secondary, macro, and corporate polarities, a 5-session EWMA
of net polarity, and a trailing 20-session volume z-score."""
from __future__ import annotations

import math

import duckdb

from imrl.events.extract import EXTRACTOR_VERSION

METHOD_VERSION = "sentiment-idx-v1"
_MACRO_CATS = ("rbi_policy", "economic_release", "global_economy", "government_policy", "geopolitics")
_CORP_CATS = ("corporate_earnings", "corporate_announcement", "ipo")
_ALPHA = 2.0 / (5.0 + 1.0)


def _pol(pos: int, neg: int) -> float:
    denom = pos + neg
    return (pos - neg) / denom if denom > 0 else 0.0


def build(con: duckdb.DuckDBPyConnection) -> int:
    con.execute("""
        CREATE OR REPLACE TABLE news_sentiment_daily (
            session_date DATE,
            n_total INTEGER,
            n_non_routine INTEGER,
            n_pos INTEGER,
            n_neg INTEGER,
            n_neutral INTEGER,
            n_unclear INTEGER,
            net_polarity DOUBLE,
            official_polarity DOUBLE,
            secondary_polarity DOUBLE,
            macro_polarity DOUBLE,
            corporate_polarity DOUBLE,
            ewma_polarity_5d DOUBLE,
            news_vol_z DOUBLE,
            method_version VARCHAR
        )
    """)
    raw = con.execute(f"""
        SELECT
            session_date,
            count(*)::INTEGER AS n_total,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%')::INTEGER AS n_non_routine,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND direction = 'positive')::INTEGER AS n_pos,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND direction = 'negative')::INTEGER AS n_neg,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND direction = 'neutral')::INTEGER AS n_neutral,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND direction = 'unclear')::INTEGER AS n_unclear,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND source_reliability = 'official' AND direction = 'positive')::INTEGER AS off_pos,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND source_reliability = 'official' AND direction = 'negative')::INTEGER AS off_neg,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND source_reliability = 'secondary' AND direction = 'positive')::INTEGER AS sec_pos,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND source_reliability = 'secondary' AND direction = 'negative')::INTEGER AS sec_neg,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND category IN {_MACRO_CATS} AND direction = 'positive')::INTEGER AS mac_pos,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND category IN {_MACRO_CATS} AND direction = 'negative')::INTEGER AS mac_neg,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND category IN {_CORP_CATS} AND direction = 'positive')::INTEGER AS crp_pos,
            count(*) FILTER (WHERE coalesce(sentiment_model, '') NOT LIKE 'skipped%' AND category IN {_CORP_CATS} AND direction = 'negative')::INTEGER AS crp_neg
        FROM events
        WHERE extractor_version = ? AND session_date IS NOT NULL
        GROUP BY session_date
        ORDER BY session_date
    """, [EXTRACTOR_VERSION]).fetchall()
    if not raw:
        return 0

    rows = []
    ewma: float | None = None
    vols: list[int] = []
    for (
        sess, n_tot, n_nr, n_pos, n_neg, n_neu, n_unc,
        off_p, off_n, sec_p, sec_n, mac_p, mac_n, crp_p, crp_n,
    ) in raw:
        net_p = _pol(n_pos, n_neg)
        ewma = net_p if ewma is None else (_ALPHA * net_p + (1.0 - _ALPHA) * ewma)
        prior = vols[-20:]
        vol_z: float | None = None
        if len(prior) >= 5:
            mean = sum(prior) / len(prior)
            var = sum((x - mean) ** 2 for x in prior) / (len(prior) - 1)
            std = math.sqrt(var)
            if std > 0:
                vol_z = (n_nr - mean) / std
        vols.append(n_nr)
        rows.append([
            sess, n_tot, n_nr, n_pos, n_neg, n_neu, n_unc,
            net_p, _pol(off_p, off_n), _pol(sec_p, sec_n), _pol(mac_p, mac_n), _pol(crp_p, crp_n),
            ewma, vol_z, METHOD_VERSION,
        ])
    con.executemany(f"INSERT INTO news_sentiment_daily VALUES ({','.join('?' * 15)})", rows)
    return len(rows)
