"""Markdown event-intelligence report (storage/reports/events/events_<session>.md), built only from
stored tables. Wording rules: events "coincide with" moves; nothing here says an event caused a move."""
from __future__ import annotations

from collections import defaultdict

import duckdb

from imrl.events.extract import EXTRACTOR_VERSION as V

CAT_TEXT = {"rbi_policy": "RBI policy", "government_policy": "Government policy", "regulatory": "Regulatory (SEBI etc.)",
            "economic_release": "Economic releases", "corporate_earnings": "Corporate earnings",
            "corporate_announcement": "Corporate announcements", "ipo": "IPOs", "global_economy": "Global economy",
            "geopolitics": "Geopolitics", "industry_specific": "Industry-specific", "technology": "Technology",
            "market_commentary": "Market commentary", "other": "Other"}


def _q(con, sql, p=()):
    return con.execute(sql, list(p)).fetchall()


def write(settings, con: duckdb.DuckDBPyConnection, session=None):
    session = session or _q(con, "SELECT max(obs_date) FROM price_bars WHERE instrument_id = 'NSE_IDX:NIFTY_50'")[0][0]
    L = [f"# IMRL event intelligence: session {session}", "",
         "Events are extracted from official feeds (NSE filings, SEBI) and publisher RSS (headline and summary only). "
         "**Category, entities and routine flag** come from deterministic rules. **Tone** comes from local FinBERT: it "
         "describes the text, not the market. **Source reliability** (official / secondary) is kept separate from "
         "**interpretation confidence**. Links between events and price moves are **same-session co-occurrences, not "
         "causes**: news can report a move, follow it, or be unrelated.", ""]
    first = _q(con, "SELECT min(first_seen_utc), max(first_seen_utc), count(*) FROM news_items")[0]
    L += ["## Coverage", "",
          f"News items collected: {first[2]:,} (first snapshot {first[0]:%Y-%m-%d %H:%M} UTC, latest {first[1]:%Y-%m-%d %H:%M} UTC). "
          "RSS feeds keep only recent items, so the event record starts with the first snapshot.", "",
          "| Source | Reliability | Items | Events this session | Non-routine | Latest item (UTC) |", "|---|---|---|---|---|---|"]
    for src, rel, n, ns, nr, last in _q(con, """
            SELECT n.source_id, any_value(e.source_reliability), count(*),
                   count(*) FILTER (e.session_date = ?), count(*) FILTER (e.session_date = ? AND coalesce(e.sentiment_model,'') NOT LIKE 'skipped%'),
                   max(n.published_at_utc)
            FROM news_items n LEFT JOIN events e ON e.item_id = n.item_id AND e.extractor_version = ?
            GROUP BY 1 ORDER BY 2, 1""", [session, session, V]):
        L.append(f"| {src} | {rel or '–'} | {n:,} | {ns:,} | {nr:,} | {last:%Y-%m-%d %H:%M} |" if last else
                 f"| {src} | {rel or '–'} | {n:,} | {ns:,} | {nr:,} | – |")
    sm = _q(con, "SELECT sentiment_model, count(*) FROM events WHERE session_date = ? AND extractor_version = ? "
                 "GROUP BY 1 ORDER BY 2 DESC", [session, V])
    L += ["", "Sentiment model this session: " + "; ".join(f"{m} ({n})" for m, n in sm) + "."]

    L += ["", "## Events this session by category", "",
          "| Category | Events | Tone positive | Tone negative | Neutral | Unclear | High-confidence |", "|---|---|---|---|---|---|---|"]
    for cat, n, p, ng, nu, un, hi in _q(con, """
            SELECT category, count(*), count(*) FILTER (direction='positive'), count(*) FILTER (direction='negative'),
                   count(*) FILTER (direction='neutral'), count(*) FILTER (direction='unclear'),
                   count(*) FILTER (interpretation_confidence='high')
            FROM events WHERE session_date = ? AND extractor_version = ? AND coalesce(sentiment_model,'') NOT LIKE 'skipped%'
            GROUP BY 1 ORDER BY 2 DESC""", [session, V]):
        L.append(f"| {CAT_TEXT.get(cat, cat)} | {n} | {p} | {ng} | {nu} | {un} | {hi} |")
    routine = _q(con, "SELECT count(*) FROM events WHERE session_date = ? AND extractor_version = ? "
                      "AND sentiment_model LIKE 'skipped%'", [session, V])[0][0]
    L.append(f"\nRoutine filings and auto-generated pages this session (not scored): {routine:,}.")

    has_idx = _q(con, "SELECT count(*) FROM information_schema.tables WHERE table_name = 'news_sentiment_daily'")[0][0] > 0
    if has_idx:
        idx_rows = _q(con, """
            SELECT session_date, n_non_routine, n_pos, n_neg, net_polarity, ewma_polarity_5d,
                   macro_polarity, corporate_polarity, news_vol_z
            FROM news_sentiment_daily ORDER BY session_date DESC LIMIT 10
        """)
        if idx_rows:
            L += ["", "## Daily news & filing sentiment time series", "",
                  "| Session | Non-routine | + | - | Net polarity | 5d EWMA | Macro polarity | Corp polarity | Vol z |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for sd, nr, np_, ng_, netp, ew, macp, crpp, vz in idx_rows:
                vz_s = "–" if vz is None else f"{vz:+.2f}"
                L.append(f"| {sd} | {nr} | {np_} | {ng_} | {netp:+.2f} | {ew:+.2f} | {macp:+.2f} | {crpp:+.2f} | {vz_s} |")

    L += ["", "## Notable events (high-confidence, or official with an identified company)", ""]
    rows = _q(con, """
        SELECT e.category, e.direction, e.interpretation_confidence, e.source_reliability, n.source_id, n.title,
               (SELECT string_agg(DISTINCT x.entity_id, ', ') FROM event_entities x WHERE x.item_id = e.item_id
                 AND x.extractor_version = e.extractor_version) AS ents,
               (SELECT any_value(r.agrees) FROM event_reviews r WHERE r.item_id = e.item_id) AS agrees
        FROM events e JOIN news_items n USING (item_id)
        WHERE e.session_date = ? AND e.extractor_version = ? AND coalesce(e.sentiment_model,'') NOT LIKE 'skipped%'
          AND e.category NOT IN ('market_commentary', 'other')
          AND (e.interpretation_confidence = 'high' OR (e.source_reliability = 'official' AND e.subcategory IN
               ('results','order_win','acquisition','merger','buyback','dividend','bonus_split','fund_raising',
                'credit_rating','litigation','material_issue','exchange_clarification','management_change')))
        ORDER BY e.interpretation_confidence = 'high' DESC, e.source_reliability, n.published_at_utc DESC LIMIT 40""", [session, V])
    if rows:
        L += ["| Category | Tone | Confidence | Source | Entities | Headline | Review |", "|---|---|---|---|---|---|---|"]
        for cat, d, conf, rel, src, title, ents, agr in rows:
            rv = "–" if agr is None else ("agrees" if agr else "**disagrees**")
            L.append(f"| {CAT_TEXT.get(cat, cat)} | {d} | {conf} | {src} ({rel}) | {ents or '–'} | {title[:110].replace('|', '/')} | {rv} |")
    else:
        L.append("None this session.")

    L += ["", "## Significant moves and events in the same session", "",
          "Moves: indices |r| >= 2σ, main-board stocks |r| >= max(5%, 3σ) with turnover >= ₹5 crore (σ = previous 60 "
          "sessions). Each move lists events naming it (or its sector) in the same session. **Co-occurrence only.**", ""]
    moves = _q(con, """SELECT instrument_id, label, kind, ret, z FROM significant_moves WHERE obs_date = ?
                       ORDER BY kind, abs(ret) DESC""", [session])
    links = defaultdict(list)
    for iid, basis, cat, d, rel, title, tone in _q(con, """SELECT instrument_id, link_basis, category, direction, source_reliability,
                                                         title, tone_matches_move FROM event_market_links WHERE session_date = ?""", [session]):
        links[iid].append((basis, cat, d, rel, title, tone))
    if moves:
        L += ["| Instrument | Move | z | Same-session events | Example |", "|---|---|---|---|---|"]
        for iid, label, kind, r, z in moves[:40]:
            ls = links.get(iid, [])
            ex = "–"
            if ls:
                b = sorted(ls, key=lambda x: (x[1] in ('corporate_announcement',), x[3] != 'official'))[0]
                tone = "" if b[5] is None else (" (tone matches move)" if b[5] else " (tone opposite to move)")
                ex = f"{CAT_TEXT.get(b[1], b[1])}, {b[3]}: {b[4][:80].replace('|', '/')}{tone}"
            L.append(f"| {label} ({kind}) | {r * 100:+.2f}% | {z:+.1f} | {len(ls)} | {ex} |")
        none = sum(1 for m in moves if m[0] not in links)
        L.append(f"\n{len(moves)} significant moves; {none} had no same-session event naming them in the collected feeds "
                 "(coverage is partial: publisher feeds keep only their latest items).")
    else:
        L.append("No significant moves this session.")

    rv = _q(con, """SELECT count(*), count(*) FILTER (agrees), count(DISTINCT batch_id) FROM event_reviews""")[0]
    by_ver = _q(con, """SELECT extractor_version, count(*), count(*) FILTER (agrees) FROM event_reviews GROUP BY 1 ORDER BY 1""")
    L += ["", "## Claude review (second opinion)", ""]
    if rv[0]:
        L.append(f"Reviewed items: {rv[0]:,} in {rv[2]} batch(es); reviewer agreed with category and tone on "
                 f"{rv[1]:,} ({rv[1] / rv[0]:.0%}). By extractor version: "
                 + "; ".join(f"{v}: {a}/{n} agree" for v, n, a in by_ver) + f" (current version {V}).")
        dis = _q(con, """SELECT n.title, e.category, e.direction, r.category, r.direction, r.rationale FROM event_reviews r
                         JOIN events e USING (item_id, extractor_version) JOIN news_items n USING (item_id)
                         WHERE NOT r.agrees ORDER BY r.reviewed_at_utc DESC LIMIT 10""")
        if dis:
            L += ["", "| Headline | Machine | Reviewer | Rationale |", "|---|---|---|---|"]
            for t, c1, d1, c2, d2, why in dis:
                L.append(f"| {t[:80].replace('|', '/')} | {c1}, {d1} | {c2}, {d2} | {why[:140].replace('|', '/')} |")
        by_cat = _q(con, """SELECT e.category, count(*), count(*) FILTER (r.agrees) FROM event_reviews r
                            JOIN events e USING (item_id, extractor_version) GROUP BY 1 HAVING count(*) >= 5 ORDER BY 2 DESC""")
        if by_cat:
            L += ["", "Agreement by machine category (n >= 5): " +
                  "; ".join(f"{CAT_TEXT.get(c, c)} {a}/{n}" for c, n, a in by_cat) + "."]
    else:
        L.append("No reviews imported yet.")

    snap = _q(con, "SELECT max(snapshot_date) FROM graph_findings")[0][0]
    L += ["", f"## Relationship graph (snapshot {snap})", ""]
    if snap:
        cnt = _q(con, """SELECT basis, relation, count(*) FROM graph_edges WHERE snapshot_date = ? GROUP BY 1, 2 ORDER BY 1, 3 DESC""", [snap])
        L.append("Edges by basis: " + "; ".join(f"{b} {r} {n:,}" for b, r, n in cnt) + ". Observed edges are measured "
                 "(correlations carry window and sample size); structural edges are published facts; hypothesised edges are "
                 "untested textbook channels from config/graph.yaml.")
        for kind, title in (("cluster", "Correlation clusters (250 sessions)"), ("strong", "Strong relationships"),
                            ("changing", "Changing correlations"), ("breakdown", "Relationship breakdowns"),
                            ("cross_sector", "Cross-cluster connections"), ("investigate", "Worth investigating")):
            rows = _q(con, "SELECT subject, detail FROM graph_findings WHERE snapshot_date = ? AND kind = ? ORDER BY abs(metric) DESC LIMIT 12",
                      [snap, kind])
            L += ["", f"**{title}** ({len(rows)}{'+' if len(rows) == 12 else ''})", ""]
            L += [f"* {s}: {d}" for s, d in rows] if rows else ["* none"]
    out = settings.reports_dir / "events" / f"events_{session}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
