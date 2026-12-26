"""Tests for nse_pr_text loader and roughness calendar (Roughness spec v1.1 §8 P1, L3-L5)."""
from __future__ import annotations

import io
import zipfile
from datetime import date, datetime, timedelta

from imrl.config import load_yaml
from imrl.loaders import nse_pr_text
from imrl.roughness import calendar as cal


def _make_pr_zip(path, *, an_txt: str = "", bm_txt: str = "", bh_csv: str = "", dt=(2026, 11, 12, 17, 23, 20)):
    fdate = nse_pr_text.file_date(path.name)
    tag6 = f"{fdate:%d%m%y}"
    tag8 = f"{fdate:%d%m%Y}"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for member_name, content in ((f"An{tag6}.txt", an_txt), (f"Bm{tag6}.txt", bm_txt), (f"bh{tag8}.csv", bh_csv)):
            zi = zipfile.ZipInfo(member_name, date_time=dt)
            z.writestr(zi, content.encode("latin-1"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())
    return buf.getvalue()


def _seed_raw_pr(settings, con, fname: str, **kwargs) -> str:
    import hashlib
    rel = f"storage/raw/nse_pr_archive/{fname}"
    p = settings.root / rel
    data = _make_pr_zip(p, **kwargs)
    fid = hashlib.sha256(data).hexdigest()
    con.execute(
        "INSERT INTO raw_files VALUES (?, 'nse_pr_archive', 'https://x', ?, ?, ?, TIMESTAMP '2026-11-12 12:00:00', 'application/zip')",
        [fid, fname, rel, len(data)],
    )
    return fid


def _seed_session(con, d: date, symbol: str = "TCS", isin: str = "INE467B01029") -> str:
    iid = f"NSE:EQ:{isin}"
    con.execute(
        "INSERT OR IGNORE INTO price_bars VALUES ('NSE_IDX:NIFTY_50', ?, 24000, 24100, 23900, 24050, 1, 1e11, 'nse_index_close', 'daily', NULL, TIMESTAMP '2026-11-12 12:00:00', 'validated', 'rf', 'v1')",
        [d],
    )
    con.execute(
        "INSERT OR IGNORE INTO cm_bar_extras VALUES (?, ?, 'nse_cm_bhavcopy', ?, 'EQ', ?, ?, NULL, 1)",
        [iid, d, symbol, isin, 3500.0],
    )
    return iid


# ---------------------------------------------------------------------------
# P1: Real PR archive format fixtures (2016 spliced, 2020 two-part, 2022 empty, 2026)
# ---------------------------------------------------------------------------

def test_p1_parser_fixtures(settings):
    subs = load_yaml(settings.config_dir / "events.yaml")["nse_subjects"]

    # 2016-08-11: spliced subjects + nav_declaration dropped
    an_2016 = (
        "COMPANY NAME    SYMBOL    : ANNOUNCEMENTS\n"
        "Gujarat Pipavav Port Limited    GPPL : GujaraAnalysts/Institutional Investor Meet/Con. Call Updatesat Pipavav Port Limited has informed the Exchange\n"
        "Bharat Wire Ropes Limited    BHARATWIRE : Appointment of Chief Executive Officer\n"
        "continued line for CEO appointment.\n"
        "HDFC Mutual Fund - Direct    HDAIF1BDDP : Declaration of NAV HDFC Asset Management\n"
    )
    recs, tot, unp = nse_pr_text.parse_announcements(an_2016, subs)
    assert unp == 0 and tot == 4
    assert len(recs) == 2  # NAV dropped
    assert recs[0]["symbol"] == "GPPL" and recs[0]["is_routine"] is True
    assert recs[1]["symbol"] == "BHARATWIRE" and "continued line" in recs[1]["text"]

    # 2020-02-12: leading spaces + two-part text
    an_2020 = (
        "COMPANY NAME    SYMBOL    : ANNOUNCEMENTS\n"
        " Infosys Limited    INFY : Bagging/Receiving of orders/contracts INFY : Infosys wins USD 100M deal\n"
    )
    recs_20, _, unp_20 = nse_pr_text.parse_announcements(an_2020, subs)
    assert unp_20 == 0 and len(recs_20) == 1
    assert recs_20[0]["symbol"] == "INFY" and recs_20[0]["subcategory"] == "order_win"

    # 2022-06-15: empty bm list
    bm_2022 = "COMPANY NAME    SYMBOL     : BM DATE    : BM PURPOSE \n\n\n"
    bm_recs, _, unp_bm = nse_pr_text.parse_board_meetings(bm_2022)
    assert bm_recs == [] and unp_bm == 0

    # 2026-11-12: multiline bm notice + bh csv
    bm_2026 = (
        "COMPANY NAME    SYMBOL     : BM DATE    : BM PURPOSE\n"
        "Dhampur Bio Organics Limited DBOL : 14-NOV-2026 : Financial Results/Other business matters\n"
        "Please take the above information on record.\n"
    )
    bm_recs_26, _, unp_26 = nse_pr_text.parse_board_meetings(bm_2026)
    assert unp_26 == 0 and len(bm_recs_26) == 1
    assert bm_recs_26[0]["meeting_date"] == date(2026, 11, 14) and bm_recs_26[0]["is_results"] is True

    bh_2026 = "SYMBOL,SERIES,SECURITY,HIGH/LOW\nTCS,EQ,TATA CONSULTANCY,H\n"
    bh_recs = nse_pr_text.parse_price_band_hits(bh_2026)
    assert bh_recs == [{"symbol": "TCS", "series": "EQ", "side": "H"}]


# ---------------------------------------------------------------------------
# L3, L4, L5: Point-in-time file date, calendar reschedules, missing/partial lists
# ---------------------------------------------------------------------------

def test_l3_l4_l5_calendar_and_late_file_rules(settings, con):
    d0 = date(2026, 11, 9)
    d1 = date(2026, 11, 10)
    d2 = date(2026, 11, 11)
    d3 = date(2026, 11, 12)
    for d in (d0, d1, d2, d3):
        iid = _seed_session(con, d, "TCS", "INE467B01029")

    # d0: notice for meeting on d2 (results)
    _seed_raw_pr(
        settings, con, "PR091126.zip",
        an_txt="COMPANY NAME    SYMBOL    : ANNOUNCEMENTS\nTCS Ltd TCS : Bagging/Receiving of orders/contracts TCS wins deal\n",
        bm_txt="COMPANY NAME    SYMBOL     : BM DATE    : BM PURPOSE\nTCS Ltd TCS : 11-Nov-2026 : Financial Results\n",
        bh_csv="SYMBOL,SERIES,SECURITY,HIGH/LOW\n",
        dt=(2026, 11, 9, 16, 30, 0),
    )
    # d1: reschedule notice moving TCS from d2 -> d3; also empty bm? No, loaded with reschedule
    _seed_raw_pr(
        settings, con, "PR101126.zip",
        an_txt="COMPANY NAME    SYMBOL    : ANNOUNCEMENTS\nTCS Ltd TCS : Declaration of NAV\n",
        bm_txt="COMPANY NAME    SYMBOL     : BM DATE    : BM PURPOSE\nTCS Ltd TCS : 12-Nov-2026 : Re-scheduled Board Meeting for Financial Results\n",
        bh_csv="SYMBOL,SERIES,SECURITY,HIGH/LOW\n",
        dt=(2026, 11, 10, 16, 30, 0),
    )
    # d2: empty bm list -> triggers 'partial' calendar state
    _seed_raw_pr(
        settings, con, "PR111126.zip",
        an_txt="COMPANY NAME    SYMBOL    : ANNOUNCEMENTS\nTCS Ltd TCS : Press Release Q2 update\n",
        bm_txt="COMPANY NAME    SYMBOL     : BM DATE    : BM PURPOSE\n",
        bh_csv="SYMBOL,SERIES,SECURITY,HIGH/LOW\n",
        dt=(2026, 11, 11, 16, 30, 0),
    )
    # d3: late file (generated 10:00 IST on d3+1 > 09:00 cutoff -> status='missing')
    _seed_raw_pr(
        settings, con, "PR121126.zip",
        an_txt="COMPANY NAME    SYMBOL    : ANNOUNCEMENTS\nTCS Ltd TCS : Acquisition of firm\n",
        bm_txt="COMPANY NAME    SYMBOL     : BM DATE    : BM PURPOSE\nTCS Ltd TCS : 16-Nov-2026 : Financial Results\n",
        bh_csv="SYMBOL,SERIES,SECURITY,HIGH/LOW\n",
        dt=(2026, 11, 13, 10, 0, 0),
    )

    res = nse_pr_text.load_pending(settings, con)
    assert len(res) == 4 and all(r["status"] == "loaded" for r in res)

    # Late d3 file must be marked 'missing' and have 0 rows in pr_announcements/board_meetings
    st_d3 = dict(con.execute("SELECT member, status FROM pr_file_status WHERE file_date = ?", [d3]).fetchall())
    assert st_d3 == {"an": "missing", "bm": "missing", "bh": "missing"}
    assert con.execute("SELECT count(*) FROM pr_announcements WHERE file_date = ?", [d3]).fetchone()[0] == 0

    flags = cal.build_session_flags(con, [d0, d1, d2, d3])
    # L4: On d0, meeting is scheduled for d2 (not d1), so results_next=0, results_today=0, calendar='known'
    assert flags[(d0, iid)]["calendar_state"] == "known"
    assert flags[(d0, iid)]["deal"] == 1  # order_win on d0

    # On d1, TCS rescheduled from d2 -> d3 (next_t=d2), so d2 is dropped and results_next=0
    assert flags.get((d1, iid), {}).get("results_next", 0) == 0

    # L5: On d2, bm is empty -> calendar_state == 'partial' (1 empty in 17), and d3 results_next=1 still fires!
    assert flags[(d2, iid)]["calendar_state"] == "partial"
    assert flags[(d2, iid)]["results_next"] == 1
    assert flags[(d2, iid)]["outcome"] == 1  # press_release on d2

    # L3: On d3, late file is invisible; results_today=1 from d1's notice
    assert flags[(d3, iid)]["results_today"] == 1
    assert flags[(d3, iid)]["deal"] == 0
