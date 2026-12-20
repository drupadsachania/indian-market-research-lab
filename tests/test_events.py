"""Phase 5: RSS parsing and de-duplication, event rules (v2), session mapping, the review loop,
event-market co-occurrence, and graph edge bases. No network and no model download: in a temp
repository FinBERT is unavailable, which is itself tested."""
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from imrl.events import association, extract, graph, report, review, rules as R, sentiment_index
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


def test_macro_v3_calibration():
    cfg = {
        "direction_min": 0.60,
        "high_confidence_min": 0.85,
        "macro_categories": ["rbi_policy", "economic_release", "global_economy", "government_policy", "geopolitics"],
        "macro_tone_rules": {
            "negative": ["rate hike", "hawkish", "tariffs", "rupee slips"],
            "positive": ["rate cut", "dovish", "inflation eases", "gdp beats"],
        },
    }
    cls = {"category": "rbi_policy", "routine": False, "score": 3}
    pos_high = {"label": "positive", "positive": 0.90, "negative": 0.05, "neutral": 0.05}
    pos_mid = {"label": "positive", "positive": 0.70, "negative": 0.20, "neutral": 0.10}
    assert extract._direction(cls, [1], pos_high, cfg, title="RBI signals rate hike ahead") == ("negative", "medium")
    assert extract._direction(cls, [1], pos_mid, cfg, title="MPC delivers surprise rate cut") == ("positive", "medium")
    assert extract._direction(cls, [1], pos_high, cfg, title="Rate cut hopes fade on rate hike fears") == ("unclear", "low")
    # Neither phrase matches: FinBERT >= 0.75 allowed but capped at medium; < 0.75 -> unclear
    assert extract._direction(cls, [1], pos_high, cfg, title="RBI releases monthly bulletin") == ("positive", "medium")
    assert extract._direction(cls, [1], pos_mid, cfg, title="RBI releases monthly bulletin") == ("unclear", "low")


def test_demerger_relisting_and_co_name_matching(settings, con, rules):
    _stock(con, "TATAPOWER", "INE245A01021", "Tata Power Co. Ltd.", "Power")
    _cm_bar(con, "NSE:EQ:INE245A01021", "TATAPOWER", date(2020, 1, 1), 100.0, 100.0)
    r2 = R.Rules.load(settings, con)

    dem = R.classify("et_markets", "ABC demerger entity lists on NSE; strong debut expected", None, r2)
    assert (dem["category"], dem["sub"], dem["routine"], dem["score"]) == ("corporate_announcement", "demerger", False, 3)

    assert R.norm("Tata Power Co. Ltd.") == "tata power"
    ents = R.entities("et_markets", "Tata Power signs solar deal", "", None, r2)
    assert any(e[0] == "stock" and e[1] == "TATAPOWER" for e in ents)


def test_cached_finbert_reuse_across_versions(settings, con, rules, monkeypatch):
    _raw(settings, con, "et_markets", FEED, datetime(2026, 11, 12, 6, 0))
    news_rss.load_pending(settings, con)
    item_ids = [r[0] for r in con.execute("SELECT item_id FROM news_items ORDER BY item_id").fetchall()]
    for iid in item_ids:
        con.execute(
            """INSERT INTO events VALUES (?, 'v2', 'corporate_earnings', 'results', DATE '2026-11-12',
               'publication', DATE '2026-11-12', 'et_markets', 'secondary',
               'positive', 0.91, 0.04, 0.05, 'ProsusAI/finbert@deadbeef1234',
               'positive', 'high', 'cached test', TIMESTAMP '2026-11-12 06:05:00')""",
            [iid],
        )

    def _fail_load(*args, **kwargs):
        raise AssertionError("FinBERT should not be loaded when all items are cached")

    monkeypatch.setattr(extract.S, "load", _fail_load)
    res = extract.run(settings, con)
    assert res["new_events"] == 2
    assert res["cached"] == 2
    v3_models = con.execute("SELECT sentiment_model, sentiment_positive FROM events WHERE extractor_version = 'v3'").fetchall()
    assert len(v3_models) == 2
    assert all(m == "ProsusAI/finbert@deadbeef1234" and abs(p - 0.91) < 1e-9 for m, p in v3_models)


def test_association_excludes_flagged_and_ex_bonus_moves(settings, con, rules):
    iid = "NSE:EQ:INE467B01029"
    days = _days(70)
    px = 100.0
    for k, d in enumerate(days):
        _bar(con, "NSE_IDX:NIFTY_50", d, 100.0 + 0.1 * (k % 3))
        prev, px = px, px * (1.0 + (0.004 if k % 2 else -0.004))
        if d == days[-2]:
            px = prev * 0.50                                                 # -50% ex-bonus drop (log ret ~ -0.693)
        elif d == days[-1]:
            px = prev * 1.10                                                 # +10% flagged bar
        _cm_bar(con, iid, "TCS", d, px, prev)
    con.execute("UPDATE price_bars SET quality_status = 'flagged' WHERE instrument_id = ? AND obs_date = ?", [iid, days[-1]])
    returns.build(con)
    con.execute(
        """INSERT INTO corporate_action_sightings VALUES
           (?, 'TCS', 'EQ', 'Tata Consultancy', ?, NULL, NULL, ?, 'Bonus 1:1', 'bonus', NULL, 'raw1')""",
        [days[-2] - timedelta(days=2), days[-2], days[-2]],
    )
    res = association.build(con, rules)
    moves = con.execute("SELECT obs_date FROM significant_moves WHERE instrument_id = ?", [iid]).fetchall()
    assert moves == [] and res["moves"] == 0


def test_sentiment_index_polarity_ewma_and_report(settings, con, rules):
    assert sentiment_index.build(con) == 0
    assert con.execute("SELECT count(*) FROM news_sentiment_daily").fetchone()[0] == 0

    days = _days(6)
    # Day 0: 2 pos, 0 neg (official+macro) -> net = +1.0, ewma = 1.0
    # Day 1: 0 pos, 2 neg (secondary+corp) -> net = -1.0, ewma = (1/3)*(-1) + (2/3)*(1) = 1/3
    # Days 2..5: 1 pos, 1 neg -> net = 0.0; Day 5 gets news_vol_z (5 prior sessions)
    spec = [
        (days[0], [("positive", "official", "rbi_policy"), ("positive", "official", "rbi_policy")]),
        (days[1], [("negative", "secondary", "corporate_earnings"), ("negative", "secondary", "corporate_announcement")]),
        (days[2], [("positive", "secondary", "corporate_earnings"), ("negative", "secondary", "corporate_earnings")]),
        (days[3], [("positive", "secondary", "corporate_earnings"), ("negative", "secondary", "corporate_earnings")]),
        (days[4], [("positive", "secondary", "corporate_earnings"), ("negative", "secondary", "corporate_earnings"),
                   ("neutral", "secondary", "corporate_earnings")]),
        (days[5], [("positive", "secondary", "corporate_earnings"), ("negative", "secondary", "corporate_earnings"),
                   ("positive", "secondary", "corporate_earnings")]),
    ]
    idx = 0
    for d, items in spec:
        for direction, rel, cat in items:
            idx += 1
            iid = f"item-{idx}"
            con.execute("""INSERT INTO news_items (item_id, source_id, title, first_seen_utc, raw_file_id, loader_version)
                           VALUES (?, 'et_markets', ?, TIMESTAMP '2026-11-12 06:00:00', 'raw0', '1')""",
                        [iid, f"Title {idx}"])
            con.execute(
                """INSERT INTO events VALUES (?, ?, ?, NULL, ?, 'publication', ?, 'et_markets', ?,
                   ?, 0.8, 0.1, 0.1, 'ProsusAI/finbert@abc', ?, 'medium', 'ev', TIMESTAMP '2026-11-12 06:00:00')""",
                [iid, extract.EXTRACTOR_VERSION, cat, d, d, rel, direction, direction],
            )
    n_sess = sentiment_index.build(con)
    assert n_sess == 6
    rows = con.execute(
        """SELECT session_date, n_non_routine, net_polarity, official_polarity, secondary_polarity,
                  macro_polarity, corporate_polarity, ewma_polarity_5d, news_vol_z
           FROM news_sentiment_daily ORDER BY session_date"""
    ).fetchall()
    assert rows[0][2] == pytest.approx(1.0)
    assert rows[0][3] == pytest.approx(1.0)
    assert rows[0][5] == pytest.approx(1.0)
    assert rows[0][7] == pytest.approx(1.0)
    assert rows[0][8] is None
    assert rows[1][2] == pytest.approx(-1.0)
    assert rows[1][4] == pytest.approx(-1.0)
    assert rows[1][6] == pytest.approx(-1.0)
    assert rows[1][7] == pytest.approx(1.0 / 3.0)
    assert rows[5][8] is not None

    _bar(con, "NSE_IDX:NIFTY_50", days[5], 24000.0)
    con.execute("CREATE OR REPLACE TABLE significant_moves (instrument_id VARCHAR, obs_date DATE, label VARCHAR, kind VARCHAR, ret DOUBLE, z DOUBLE)")
    con.execute("CREATE OR REPLACE TABLE event_market_links (session_date DATE, instrument_id VARCHAR, link_basis VARCHAR, category VARCHAR, direction VARCHAR, source_reliability VARCHAR, title VARCHAR, tone_matches_move BOOLEAN)")
    con.execute("CREATE OR REPLACE TABLE graph_findings (snapshot_date DATE, kind VARCHAR, subject VARCHAR, detail VARCHAR, metric DOUBLE)")
    out = report.write(settings, con, session=days[5])
    text = out.read_text(encoding="utf-8")
    assert "## Daily news & filing sentiment time series" in text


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



def test_bse_free_text_rules_on_real_descriptions(rules):
    """BSE descriptions seen on 2026-12-20: purpose words must not decide the category."""
    cases = [
        ("Newspaper Publication of Unaudited Standalone and Consolidated Financial Results for the quarter ended 30th September 2026.",
         "statutory", True, None),
        ("Minal Industries Ltdhas informed BSE that the meeting of the Board of Directors of the Company is scheduled on "
         "24/12/2026 ,inter alia, to consider and approve the Un-Audited Financial Results", "board_intimation", True, None),
        ("Complete Sports And Management India Ltdhas informed BSE that the meeting of the Board of Directors of the Company "
         "is scheduled on 23/12/2026 ,inter alia, to consider and approve a scheme of amalgamation", "board_intimation", True, None),
        ("Intimation of meeting with Investor Groups which is scheduled on December 23, 2026", "investor_communication", True, None),
        ("Enclosed please find attached schedule of Analysts/ Investors meet to be held on December 23, 2026",
         "investor_communication", True, None),
        ("Outcome of Postal Ballot - Scrutinizer Report and Voting Results", "shareholder_meeting", True, None),
        ("Submission of Intimation of EGM", "shareholder_meeting", True, None),
        ("Interest payment made on 20-11-2026", "debt_servicing", True, None),
        ("Attached herewith the intimation of re-constitution of Audit, NRC & SRC of Board of Directors of the Company.",
         "statutory", True, None),
        ("please be informed that inspection/search proceeding was initiated at APoB of the Company under Section 67 of "
         "the CGST Act, 2017.", "material_issue", False, "negative"),
        ("Board Excerpts on fine levied by the Exchange", "material_issue", False, "negative"),
        ("Submission of Intimation of preferential issue of equity shares and convertible warrants.", "fund_raising", False, None),
        ("Revision in Relevant Dates of Right Issue", "fund_raising", False, None),
        ("Resignation of Mr. Rakesh Kumar Goel - Non-Executive Non-Independent Director", "management_change", False, None),
        ("Bagging/Receiving of orders from utility.", "order_win", False, "positive"),
        ("Please refer the enclosed file.", "other", False, None),
        ("Revised outcome", "other", False, None),
    ]
    for text, sub, routine, prior in cases:
        c = R.classify("bse_announcements", "Some Company Ltd (500001)", text, rules)
        assert (c["sub"], c["routine"], c["prior"], c["official_filing"]) == (sub, routine, prior, True), text

    for title, sub in [("Enhanced Surveillance Measure (ESM)", "surveillance"), ("CHANGES IN PRICE BAND", "surveillance"),
                       ("Graded Surveillance Measure (GSM) - List of securities", "surveillance"),
                       ("Daily Bulletin", "exchange_notice"), ("Listing of new Securities of APOLLO PIPES LIMITED.", "exchange_notice"),
                       ("Clarification Received from Company on News Article", "exchange_notice")]:
        c = R.classify("bse_notices", title, None, rules)
        assert (c["category"], c["sub"], c["routine"]) == ("regulatory", sub, True), title


def test_bse_notices_gmt_label_read_as_ist():
    # BSE labels IST wall-clock times "GMT": 16:35 IST is 11:05 UTC.
    assert news_rss.parse_date("Fri, 18 Dec 2026 16:35:21 GMT", ist_wall_clock=True) == (datetime(2026, 12, 18, 11, 5, 21), "second")
    assert news_rss.parse_date("Fri, 18 Dec 2026 16:35:21 GMT") == (datetime(2026, 12, 18, 16, 35, 21), "second")
    # BSE announcements use the NSE-style IST format and are unaffected
    assert news_rss.parse_date("20-Dec-2026 18:30:44") == (datetime(2026, 12, 20, 13, 0, 44), "second")
