"""NSE PR archive: market cap and corporate actions, and their use as total returns and size in the panel."""
import io
import math
import zipfile
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from imrl.alpha import panel as P
from imrl.alpha import signals
from imrl.loaders import nse_pr


def test_dates_and_purposes():
    assert nse_pr.parse_date("12/11/2021") == date(2021, 11, 12)
    assert nse_pr.parse_date("2026-11-16") == date(2026, 11, 16)
    assert nse_pr.parse_date("12 NOV 2026") == date(2026, 11, 12)
    assert nse_pr.parse_date(" ") is None
    assert nse_pr.file_date("PR091121.zip") == date(2021, 11, 9)
    assert nse_pr.classify("INTDIV - RS 2 PER SH") == ("dividend", 2.0)
    assert nse_pr.classify("INTDIV -RS 90PERSH") == ("dividend", 90.0)
    assert nse_pr.classify("FIN DIV RS 3 + SPL DIV RS 2.50") == ("dividend", 5.5)
    assert nse_pr.classify("INTDIV - RE 0.50 PER SH") == ("dividend", 0.5)
    assert nse_pr.classify("DIVIDEND 50%") == ("dividend", None)
    assert nse_pr.classify("BONUS 1:1")[0] == "bonus"
    assert nse_pr.classify("FACE VALUE SPLIT FROM RS 10 TO RS 2")[0] == "split"
    assert nse_pr.classify("INTEREST PAYMENT")[0] == "interest"
    assert nse_pr.classify("BUY BACK")[0] == "buyback"
    # abbreviations seen in real files (2026-11-14)
    assert nse_pr.classify("INTDVSPDVRS 7.50 & 86.50") == ("dividend", 94.0)
    assert nse_pr.classify("RGHTS 2:21 @PRM RS 748/-")[0] == "rights"
    assert nse_pr.classify("FVSPLT FRM RS 10 TO RS 2")[0] == "split"
    assert nse_pr.classify("FV SPLT FRM RS 5 TO RE 1")[0] == "split"
    assert nse_pr.classify("DIV - RE 0.25 PER SH") == ("dividend", 0.25)
    assert nse_pr.classify("AGM/DIV-20 SPLDIV-15") == ("dividend", 35.0)
    assert nse_pr.classify("AGM/DIV - 13.5 RS PER SH") == ("dividend", 13.5)
    assert nse_pr.classify("AGM/DIV - RS PER 55 SH") == ("dividend", 55.0)
    assert nse_pr.classify("INTDIV RS - 70 PR SH") == ("dividend", 70.0)
    assert nse_pr.classify("SPDV/DIVRS-525/160 PR SH") == ("dividend", 685.0)
    assert nse_pr.classify("AGM/DI-RS 15.50 PER SH") == ("dividend", 15.5)
    assert nse_pr.classify("INTERIM DIVIDEND") == ("dividend", None)
    assert nse_pr.classify("DIV - RS 2 PER SH/BONUS 1:1") == ("dividend", 2.0)
    assert nse_pr.classify("RGHT 36:311 @PRM RS 3.86")[0] == "rights"
    assert nse_pr.classify("RIGHT1:5 @PRM RS 27.50/-")[0] == "rights"
    assert nse_pr.classify("CNSLDATNRE1 TO RS10")[0] == "split"
    assert nse_pr.classify("ANNUAL GENERAL MEETING")[0] == "other"


def _zip(path, fdate: date, mcap_rows, bc_rows):
    tag = fdate.strftime("%d%m%Y")
    with zipfile.ZipFile(path, "w") as z:
        if mcap_rows is not None:
            z.writestr(f"mcap{tag}.csv", "Trade Date,Symbol,Series,Security Name,Category,Last Trade Date,Face Value(Rs.),"
                       "Issue Size,Close Price/Paid up value(Rs.),Market Cap(Rs.)\n" + "\n".join(mcap_rows) + "\n")
        z.writestr(f"bc{tag}.csv", "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
                   + "\n".join(bc_rows) + "\n")


def _register(settings, con, fid, name):
    rel = f"storage/raw/test/{name}"
    con.execute("INSERT INTO raw_files VALUES (?,?,?,?,?,?,?,?)",
                [fid, "nse_pr_archive", "https://x/" + name, name, rel, 1, datetime(2026, 11, 14), "application/zip"])
    return settings.root / rel


def test_load_and_resolve_dividends(settings, con):
    d1, d2 = date(2026, 11, 10), date(2026, 11, 12)
    p1 = _register(settings, con, "f1", "PR101126.zip")
    p1.parent.mkdir(parents=True, exist_ok=True)
    _zip(p1, d1, None, ["EQ,AAA,Aaa Ltd,2026-11-13,,,2026-11-13,,,INTDIV - RS 2 PER SH",
                        "EQ,AAA,Aaa Ltd,2026-11-13,,,2026-11-13,,,INTDIV - RS 2 PER SH",      # duplicate row
                        "N1,BOND1,Some bond,2026-11-13,,,2026-11-13,,,INTEREST PAYMENT"])     # not an equity series
    p2 = _register(settings, con, "f2", "PR121126.zip")
    _zip(p2, d2, ["12 NOV 2026,AAA,EQ,AAA LTD ,Listed ,12 NOV 2026, 10.00, 1000000, 150.00, 150000000.00 "],
         ["EQ,AAA,Aaa Ltd,2026-11-13,,,2026-11-13,,,INTDIV - RS 2.50 PER SH",                 # corrected amount
          "EQ,AAA,Aaa Ltd,2026-11-13,,,2026-11-13,,,SPECIAL DIVIDEND - RS 1 PER SH",          # listed separately
          "BE,BBB,Bbb Ltd,13/11/2026, , ,13/11/2026, , ,DIVIDEND 10%",                        # no rupee amount
          "EQ,CCC,Ccc Ltd,,,,,,,AGM",                                                          # no date at all: skipped
          "EQ,DDD,Ddd Ltd,2026-11-20,,,,,,INTDIV - RS 1 PER SH"])                              # no ex-date: record date
    res = nse_pr.load_pending(settings, con)
    assert [r["status"] for r in res] == ["loaded", "loaded"]
    assert con.execute("SELECT issue_size, market_cap FROM market_cap_daily").fetchone() == (1e6, 1.5e8)
    assert con.execute("SELECT count(*) FROM corporate_action_sightings WHERE series = 'N1'").fetchone()[0] == 0
    divs = nse_pr.dividends(con)
    assert [(s, e, a) for s, e, a, _ in divs] == [("AAA", date(2026, 11, 13), 3.5),   # latest file wins, both rows summed
                                                  ("DDD", date(2026, 11, 20), 1.0)]
    assert con.execute("SELECT count(*) FROM corporate_action_sightings WHERE symbol = 'CCC'").fetchone()[0] == 0
    assert nse_pr.load_pending(settings, con) == []                                     # idempotent


def _panel(T=40):
    d0 = date(2026, 1, 1)
    dates = [d0 + timedelta(days=k) for k in range(T)]
    r = np.full((T, 2), 0.01)
    r[0] = np.nan
    close = 100 * np.exp(np.nancumsum(np.nan_to_num(r), 0))
    return P.Panel("stocks", dates, ["NSE:EQ:A", "NSE:EQ:B"], ["A", "B"], r, close, np.full((T, 2), 1e9),
                   np.ones((T, 2), bool), np.zeros(T))


def _extras(con, p, sym="AAA", iid="NSE:EQ:A"):
    con.executemany("INSERT INTO cm_bar_extras VALUES (?,?,?,?,?,?,?,?,?)",
                    [[iid, d, "nse_cm_bhavcopy", sym, "EQ", "INE000000001", 1.0, 1.0, 1] for d in p.dates])


def test_market_cap_backcast_and_forward(con):
    p = _panel()
    _extras(con, p)
    k = 20
    con.execute("INSERT INTO market_cap_daily VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [p.dates[k], "AAA", "EQ", "A", "Listed", p.dates[k], 10.0, 1e6, 100.0, 1e9, "f"])
    P.attach_market_cap(con, p)
    m, back = p.meta["mcap"], p.meta["mcap_backcast"]
    assert m[k, 0] == pytest.approx(1e9)
    assert m[k + 5, 0] == pytest.approx(1e9 * math.exp(0.05))               # moved by its own returns since the file
    assert m[k - 10, 0] == pytest.approx(1e9 * math.exp(-0.10))             # back-cast
    assert back[k - 10, 0] and not back[k, 0] and not back[k + 5, 0]
    assert np.isnan(m[:, 1]).all()                                           # no file at all: unknown
    assert signals.size_mcap(p, k)[0] == pytest.approx(-math.log(1e9))


def test_dividend_makes_total_return(con):
    p = _panel()
    _extras(con, p)
    ex = p.dates[25]
    con.execute("""CREATE TABLE returns_daily (instrument_id VARCHAR, source_id VARCHAR, obs_date DATE, prev_date DATE,
                   method VARCHAR, base_close DOUBLE, ret_simple DOUBLE, ret_log DOUBLE, prev_close_adjusted BOOLEAN,
                   quality VARCHAR, method_version VARCHAR)""")           # built by `imrl analytics` in real use
    con.execute("""INSERT INTO returns_daily VALUES ('NSE:EQ:A', 'nse_cm_bhavcopy', ?, ?, 'exchange_prev_close', 200.0,
                   0.01, 0.01, false, 'validated', 'returns-v1')""", [ex, p.dates[24]])
    con.execute("INSERT INTO corporate_action_sightings VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [p.dates[20], "AAA", "EQ", "A", ex, None, None, ex, "INTDIV - RS 4 PER SH", "dividend", 4.0, "f"])
    note = P.attach_dividends(con, p)
    assert note["dividends"] == 1
    assert p.r[25, 0] == pytest.approx(math.log(math.exp(0.01) + 4.0 / 200.0))
    assert p.r[25, 1] == pytest.approx(0.01) and p.r[24, 0] == pytest.approx(0.01)
    assert p.meta["divret"][25, 0] == pytest.approx(0.02)
