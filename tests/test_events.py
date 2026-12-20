"""Phase 5: RSS parsing and de-duplication, event rules (v2), session mapping, the review loop,
event-market co-occurrence, and graph edge bases. No network and no model download: in a temp
repository FinBERT is unavailable, which is itself tested."""
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from imrl.events import association, extract, graph, review, rules as R
from imrl.loaders import news_rss
from imrl.market import correlations, returns
from tests.test_market import _bar

FEED = b"""\xef\xbb\xbf<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel>
<item><title><![CDATA[Tata Consultancy shares jump 6% after Q2 profit beats estimates]]></title>
<description><![CDATA[IT major&amp;nbsp;reports strong <b>quarter</b>]]></description>
<link>https://pub.example/a1</link><guid>https://pub.example/a1</guid><pubDate>Thu, 12 Nov 2026 10:15:00 +0530</pubDate></item>
<item><title>Rupee slips past 94 per dollar</title><description>Currency weakens</description>
<link>https://pub.example/a2</link><pubDate>Thu, 12 Nov 2026 16:40:00 +0530</pubDate></item>
</channel></rss>"""


def _raw(settings, con, source_id, body: bytes, retrieved: datetime, name="feed.xml") -> str:
    import hashlib
    fid = hashlib.sha256(body).hexdigest()
    rel = f"storage/raw/{source_id}/{fid[:12]}_{name}"
    p = settings.root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    con.execute("INSERT INTO raw_files VALUES (?,?,?,?,?,?,?,?)",
                [fid, source_id, "https://x", name, rel, len(body), retrieved, "application/xml"])
    return fid


def _stock(con, symbol, isin, name, industry="Information Technology"):
    iid = f"NSE:EQ:{isin}"
    con.execute("INSERT INTO instruments VALUES (?, ?, 'equity', 'eq', 'NSE', 'nse_cm_bhavcopy', ?, ?, 'INR', 'daily', TRUE, 't')",
                [iid, name, symbol, isin])
    con.execute("INSERT INTO index_constituents VALUES ('NSE_IDX:NIFTY_500', TIMESTAMP '2026-11-12 10:00:00', ?, ?, ?, ?, 'EQ', 'f')",
                [symbol, isin, name, industry])
    return iid


def _cm_bar(con, iid, symbol, d, close, prev, turnover=1e9):
    con.execute("INSERT INTO price_bars VALUES (?,?,?,?,?,?,1000,?, 'nse_cm_bhavcopy', 'daily', NULL, TIMESTAMP '2026-11-12 12:00:00', 'validated', 'f', 't')",
                [iid, d, close, close, close, close, turnover])
    con.execute("INSERT INTO cm_bar_extras VALUES (?, ?, 'nse_cm_bhavcopy', ?, 'EQ', ?, ?, NULL, 1)",
                [iid, d, symbol, iid.split(":")[2], prev])


def _days(n, end=date(2026, 11, 12)):
    out, d = [], end
    while len(out) < n:
        if d.isoweekday() <= 5:
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


# ------------------------------------------------------------------------------------------------ RSS
def test_date_formats_and_cleaning():
    assert news_rss.parse_date("12-Nov-2026 21:09:08") == (datetime(2026, 11, 12, 15, 39, 8), "second")   # NSE, IST
    assert news_rss.parse_date("12 Nov, 2026 +0530") == (datetime(2026, 11, 11, 18, 30), "day")          # SEBI
    assert news_rss.parse_date("Thu, 12 Nov 2026 20:30:31 +0530") == (datetime(2026, 11, 12, 15, 0, 31), "second")
    assert news_rss.parse_date("") == (None, "none") and news_rss.parse_date("garbage")[0] is None
    assert news_rss.clean("IT major&amp;nbsp;reports <b>strong</b>  quarter") == "IT major reports strong quarter"


def test_feed_loads_once_across_snapshots(settings, con):
    f1 = _raw(settings, con, "et_markets", FEED, datetime(2026, 11, 12, 6, 0))
    again = FEED.replace(b"</channel>", b"<item><title>New item</title><link>https://pub.example/a3</link></item></channel>")
    f2 = _raw(settings, con, "et_markets", again, datetime(2026, 11, 12, 12, 0))
    r = news_rss.load_pending(settings, con)
    assert [x["rows_inserted"] for x in r] == [2, 1] and r[1]["rows_existing"] == 2
    first_seen = dict(con.execute("SELECT link, raw_file_id FROM news_items").fetchall())
    assert first_seen["https://pub.example/a1"] == f1 and first_seen["https://pub.example/a3"] == f2
    t, s = con.execute("SELECT title, summary FROM news_items WHERE link LIKE '%a1'").fetchone()
    assert t.startswith("Tata Consultancy") and s == "IT major reports strong quarter"
    assert news_rss.load_pending(settings, con) == []                       # ledger: nothing pending


def test_empty_feed_loads_with_zero_rows(settings, con):
    """A feed published with no items (seen 2026-11-17) is a valid snapshot, not an error."""
    _raw(settings, con, "mint_markets", b'<?xml version="1.0"?><rss version="2.0"><channel></channel></rss>',
         datetime(2026, 11, 17, 6, 0))
    r = news_rss.load_pending(settings, con)
    assert r[0]["status"] == "loaded" and r[0]["rows_inserted"] == 0


def test_bad_xml_is_rejected_not_crashing(settings, con):
    _raw(settings, con, "bs_markets", b"<rss><channel><item><title>x</title>", datetime(2026, 11, 12, 6, 0))
    assert news_rss.load_pending(settings, con)[0]["status"] == "rejected"


# ------------------------------------------------------------------------------------------------ rules
@pytest.fixture
def rules(settings, con):
    _stock(con, "TCS", "INE467B01029", "Tata Consultancy Services Ltd.")
    _stock(con, "MHRIL", "INE998I01010", "Mahindra Holidays & Resorts India Ltd.", "Consumer Services")
    for sym, isin in (("TCS", "INE467B01029"), ("MHRIL", "INE998I01010")):
        _cm_bar(con, f"NSE:EQ:{isin}", sym, date(2020, 1, 1), 100.0, 100.0)    # symbol known to NSE
    return R.Rules.load(settings, con)


def test_nse_subject_rules_routine_and_priors(rules):
    c = R.classify("nse_announcements", "X Ltd", "X has informed ... |SUBJECT: Declaration of NAV", rules)
    assert c["routine"] and c["sub"] == "nav_declaration"
    c = R.classify("nse_announcements", "X Ltd", "|SUBJECT: Bagging/Receiving of orders/contracts", rules)
    assert (c["category"], c["sub"], c["prior"]) == ("corporate_announcement", "order_win", "positive")
    c = R.classify("nse_announcements", "X Ltd", "General Updates of disclosure for delay in submission of results |SUBJECT: General Updates", rules)
    assert c["prior"] == "negative" and "delay in submission" in c["evidence"]
    c = R.classify("nse_announcements", "X Ltd", "|SUBJECT: Integrated Filing- Financial", rules)
    assert c["category"] == "corporate_earnings" and c["prior"] is None


def test_keyword_categories_noise_and_sebi_default(rules):
    assert R.classify("et_markets", "RBI keeps repo rate unchanged; MPC vote 5-1", None, rules)["category"] == "rbi_policy"
    assert R.classify("mint_markets", "Infosys Q2 net profit rises 12%", None, rules)["category"] == "corporate_earnings"
    noise = R.classify("mint_markets", "ITC Share Price Highlights: ITC Stock Price History", None, rules)
    assert noise["routine"] and noise["sub"] == "auto_generated"
    assert R.classify("sebi_rss", "Investor camp on November 17", None, rules)["category"] == "regulatory"


def test_entities_title_mapping_name_match_and_keywords(rules):
    e = R.entities("nse_announcements", "Mahindra Holidays & Resorts India Limited",
                   "|SUBJECT: X", "https://nsearchives.nseindia.com/corporate/SomeUploader_12112026_x.pdf", rules)
    assert e == [("stock", "MHRIL", "Mahindra Holidays & Resorts India Limited", "nse_title_constituent")]
    e = R.entities("nse_announcements", "Unknown Co Ltd", "", "https://nsearchives.nseindia.com/corporate/TCS_12112026101010_a.pdf", rules)
    assert e[0][1:] == ("TCS", "TCS", "nse_link_symbol")
    e = {x[1] for x in R.entities("et_markets", "Tata Consultancy Services wins deal; rupee weakens, bank stocks fall",
                                  "", None, rules)}
    assert {"TCS", "currency:USDINR", "NSE_IDX:NIFTY_BANK"} <= e


def test_direction_rules_v2():
    cfg = {"direction_min": 0.6, "high_confidence_min": 0.85}
    neutral = {"label": "neutral", "positive": 0.02, "negative": 0.03, "neutral": 0.95}
    pos = {"label": "positive", "positive": 0.92, "negative": 0.03, "neutral": 0.05}
    official = {"routine": False, "official_filing": True, "prior": None, "score": 3}
    assert extract._direction(official, [1], neutral, cfg) == ("unclear", "low")      # boilerplate != neutral impact
    assert extract._direction({**official, "prior": "positive"}, [1], neutral, cfg) == ("positive", "low")
    pub = {"routine": False, "score": 4}
    assert extract._direction(pub, [1], pos, cfg) == ("positive", "high")
    assert extract._direction(pub, [], {**pos, "positive": 0.55}, cfg) == ("unclear", "low")
    assert extract._direction({"routine": True}, [], None, cfg) == ("neutral", "medium")
    assert extract._direction(pub, [1], None, cfg) == ("unclear", "low")             # model unavailable


def test_session_mapping():
    sess = {date(2026, 11, 11), date(2026, 11, 12)}
    utc = lambda *a: datetime(*a)
    assert extract.session_for(utc(2026, 11, 12, 4, 0), "second", sess, date(2026, 11, 12), set()) == date(2026, 11, 12)
    assert extract.session_for(utc(2026, 11, 12, 11, 0), "second", sess, date(2026, 11, 12), set()) == date(2026, 11, 13)  # 16:30 IST
    assert extract.session_for(utc(2026, 11, 13, 11, 0), "second", sess, date(2026, 11, 12), set()) == date(2026, 11, 16)  # Fri eve -> Mon
    assert extract.session_for(utc(2026, 11, 13, 11, 0), "second", sess, date(2026, 11, 12), {date(2026, 11, 16)}) == date(2026, 11, 17)
    assert extract.session_for(None, "none", sess, None, set()) is None


# ------------------------------------------------------------------------------------------------ pipeline
def _pipeline(settings, con, rules):
    _raw(settings, con, "et_markets", FEED, datetime(2026, 11, 12, 6, 0))
    news_rss.load_pending(settings, con)
    return extract.run(settings, con)


def test_extract_without_model_records_unavailable(settings, con, rules):
    r = _pipeline(settings, con, rules)
    assert r["new_events"] == 2 and r["sentiment"].startswith("unavailable")
    rows = con.execute("SELECT direction, interpretation_confidence, sentiment_model, source_reliability FROM events").fetchall()
    assert all(d == "unclear" and c == "low" and m.startswith("unavailable") and rel == "secondary" for d, c, m, rel in rows)
    assert extract.run(settings, con)["new_events"] == 0                    # append-only, no duplicates


def test_review_round_trip_and_validation(settings, con, rules):
    _pipeline(settings, con, rules)
    before = con.execute("SELECT * FROM events ORDER BY item_id").fetchall()
    path, n = review.export(settings, con, limit=10)
    assert n == 2 and review.export(settings, con)[1] == 0                  # queued items are not re-exported
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    good = {"batch_id": doc["batch_id"], "reviewer": "test", "reviews": [
        {"item_id": it["item_id"], "agrees": False, "category": "corporate_earnings", "direction": "positive",
         "confidence": "medium", "entities": ["stock:TCS"], "rationale": "profit beats estimates"} for it in doc["items"]]}
    out = doc["output_file"]
    bad = json.loads(json.dumps(good))
    bad["reviews"][0]["direction"] = "bullish"
    Path(out).write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(review.ReviewError, match="direction"):
        review.import_file(settings, con, out)
    bad = json.loads(json.dumps(good))
    bad["reviews"][0]["item_id"] = "not-in-batch"
    Path(out).write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(review.ReviewError, match="not in batch"):
        review.import_file(settings, con, out)
    Path(out).write_text(json.dumps(good), encoding="utf-8")
    assert review.import_file(settings, con, out) == 2
    assert con.execute("SELECT * FROM events ORDER BY item_id").fetchall() == before     # events untouched
    archived = settings.root / "storage" / "reviews" / "imported" / f"{doc['batch_id']}.review.json"
    assert archived.exists() and con.execute("SELECT count(DISTINCT content_sha256) FROM event_reviews").fetchone()[0] == 1


def test_event_market_cooccurrence(settings, con, rules):
    iid = "NSE:EQ:INE467B01029"
    days = _days(70)
    px = 100.0
    for k, d in enumerate(days):
        _bar(con, "NSE_IDX:NIFTY_50", d, 100.0 + 0.1 * (k % 3))
        prev, px = px, px * (1.0 + (0.004 if k % 2 else -0.004))
        if d == days[-1]:
            px = prev * 1.08                                                 # +8% on the last session
        _cm_bar(con, iid, "TCS", d, px, prev)
    returns.build(con)
    _pipeline(settings, con, rules)                                           # TCS headline at 10:15 IST on 12 Nov
    r = association.build(con, rules)
    assert r["links"] >= 1
    sess, basis, rel, tone = con.execute("""SELECT session_date, link_basis, relation, tone_matches_move
                                            FROM event_market_links WHERE instrument_id = ?""", [iid]).fetchone()
    assert sess == days[-1] and basis == "stock named in event" and rel.startswith("contemporaneous")
    assert tone is None                                                       # tone 'unclear' (no model): no claim


def test_graph_edges_are_labelled_by_basis(settings, con, rules):
    days = _days(300)
    import numpy as np
    rng = np.random.default_rng(0)
    a = b = c = n = 100.0
    for d in days:
        m, e1, e2 = rng.normal(0, 0.01, 3)
        n *= math.exp(m)
        a *= math.exp(m + 0.002 * e1)
        b *= math.exp(m + 0.002 * e2)                                         # Bank ~ Private Bank: strong
        c *= math.exp(e1)                                                      # IT: unrelated
        for iid, v in (("NSE_IDX:NIFTY_50", n), ("NSE_IDX:NIFTY_BANK", a), ("NSE_IDX:NIFTY_PRIVATE_BANK", b),
                       ("NSE_IDX:NIFTY_IT", c)):
            _bar(con, iid, d, v)
    returns.build(con)
    correlations.build(con)
    association.build(con, rules)
    res = graph.build(settings, con, rules)
    bases = dict(con.execute("SELECT relation, any_value(basis) FROM graph_edges GROUP BY 1").fetchall())
    assert bases["transmission"] == "hypothesised" and bases["correlation"] == "observed"
    assert bases["index_membership"] == "structural" and bases["sector_exposure"] == "structural"
    strong = [s for (s,) in con.execute("SELECT subject FROM graph_findings WHERE kind = 'strong'").fetchall()]
    assert any("Bank" in s and "Private Bank" in s for s in strong)
    assert not any("IT" in s.split(" ~ ")[0] + s.split(" ~ ")[1] for s in strong if "Nifty IT" in s)
    w, n_ = con.execute("""SELECT "window", n FROM graph_edges WHERE relation = 'correlation'
                           AND src = 'NSE_IDX:NIFTY_BANK' AND dst = 'NSE_IDX:NIFTY_PRIVATE_BANK'""").fetchone()
    assert w == 250 and n_ == 250 and (settings.root / "storage" / "graphs").exists() and res["graphml"].endswith(".graphml")


def test_bse_announcements_and_notices_rules(settings, con, rules):
    bse_xml = b"""\xef\xbb\xbf<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel>
    <item><title>Tata Consultancy Services Ltd (532540)</title>
    <link>https://www.bseindia.com/xml-data/corpfiling/AttachLive/abc.pdf</link>
    <scripcode>532540</scripcode>
    <description>Intimation of Trading Window Closure period.</description>
    <pubDate>20-Dec-2026 16:38:03</pubDate></item>
    <item><title>Amco India Ltd-$ (530133)</title>
    <link>https://www.bseindia.com/xml-data/corpfiling/AttachLive/def.pdf</link>
    <scripcode>530133</scripcode>
    <description>Please refer the enclosed file.</description>
    <pubDate>20-Dec-2026 14:29:56</pubDate></item>
    </channel></rss>"""
    _raw(settings, con, "bse_announcements", bse_xml, datetime(2026, 12, 20, 12, 0), name="bse_ann.xml")
    res = news_rss.load_pending(settings, con)
    assert res[0]["status"] == "loaded" and res[0]["rows_inserted"] == 2

    assert R.clean_bse_title("Amco India Ltd-$ (530133)") == "Amco India Ltd"
    c_routine = R.classify("bse_announcements", "Tata Consultancy Services Ltd (532540)", "Intimation of Trading Window Closure period.", rules)
    assert c_routine["routine"] is True and c_routine["official_filing"] is True
    c_order = R.classify("bse_announcements", "TCS Ltd (532540)", "Bagging/Receiving of orders from utility.", rules)
    assert (c_order["category"], c_order["sub"], c_order["prior"]) == ("corporate_announcement", "order_win", "positive")
    c_att = R.classify("bse_announcements", "Amco India Ltd-$ (530133)", "Please refer the enclosed file.", rules)
    assert c_att["official_filing"] is True and c_att["prior"] is None and c_att["routine"] is False
    c_not = R.classify("bse_notices", "Daily Bulletin", "Exchange circular update", rules)
    assert c_not["category"] == "regulatory"

    ents = R.entities("bse_announcements", "Tata Consultancy Services Ltd (532540)", "Intimation", None, rules)
    assert ents == [("stock", "TCS", "Tata Consultancy Services Ltd (532540)", "bse_title_constituent")]

