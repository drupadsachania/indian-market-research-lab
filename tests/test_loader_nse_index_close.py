from datetime import date

from imrl import storage
from imrl.loaders import nse_index_close as L
from tests.conftest import FIXTURES

REAL = (FIXTURES / "nse_ind_close_all_06112026.csv").read_text(encoding="utf-8")
N50_LINE = next(line for line in REAL.splitlines() if line.startswith("Nifty 50,"))


def _archive(settings, con, text, target=None, name="ind_close_all.csv"):
    fid = storage.archive_raw(settings, con, source_id="nse_index_close", data=text.encode("utf-8"),
                              original_name=name)
    if target:
        con.execute("INSERT INTO fetch_events VALUES (?, 'nse_index_close', ?, 'u', 'archived', 200, ?, NULL,"
                    " NULL, now()::TIMESTAMP, NULL, 'test', now()::TIMESTAMP)", [fid[:16] + str(target), target, fid])
    return fid


def _n50(con, d):
    return con.execute("SELECT close, quality_status FROM price_bars WHERE instrument_id='NSE_IDX:NIFTY_50' "
                       "AND obs_date=?", [d]).fetchone()


def test_real_file_loads_and_reload_is_idempotent(settings, con):
    fid = _archive(settings, con, REAL, date(2026, 11, 6))
    assert L.pending_files(con) == [fid]
    r = L.load_pending(settings, con)[0]
    assert (r["status"], r["rows_in_file"], r["rows_mapped"], r["rows_inserted"]) == ("loaded", 167, 37, 37)   # 37 configured indices (incl. equal-weight, CPSE)
    assert _n50(con, date(2026, 11, 6)) == (25030.35, "validated")
    vix = con.execute("SELECT close, volume FROM price_bars WHERE instrument_id='NSE_IDX:INDIA_VIX'").fetchone()
    assert vix == (17.47, None)  # NSE writes '-' for VIX volume -> NULL, not 0
    turnover = con.execute("SELECT turnover FROM price_bars WHERE instrument_id='NSE_IDX:NIFTY_50'").fetchone()[0]
    assert abs(turnover - 49834.48e7) < 1  # Rs crore -> rupees
    assert L.pending_files(con) == []
    again = L.load_file(settings, con, fid)
    assert (again["rows_inserted"], again["rows_existing"]) == (0, 37)
    assert con.execute("SELECT count(*) FROM price_bars").fetchone()[0] == 37


def test_file_dated_differently_from_request_is_rejected(settings, con):
    _archive(settings, con, REAL, date(2026, 11, 5))
    r = L.load_pending(settings, con)[0]
    assert r["status"] == "rejected" and "requested 2026-11-05" in r["detail"]
    assert con.execute("SELECT count(*) FROM price_bars").fetchone()[0] == 0


def test_month_first_date_accepted_only_when_it_equals_the_request(settings, con):
    # as seen in NSE's archive for 6/10/11 Apr 2023: "04-06-2023" meaning 6 April
    _archive(settings, con, REAL.replace("06-11-2026", "11-06-2026"), date(2026, 11, 6))
    r = L.load_pending(settings, con)[0]
    assert r["status"] == "loaded" and r["obs_date"] == date(2026, 11, 6)
    assert _n50(con, date(2026, 11, 6))[0] == 25030.35
    assert con.execute("SELECT count(*) FROM quality_issues WHERE check_name='source_date_format'"
                       ).fetchone()[0] == 1


def test_month_first_reading_that_doesnt_match_is_still_rejected(settings, con):
    _archive(settings, con, REAL.replace("06-11-2026", "11-07-2026"), date(2026, 11, 6))  # neither reading = 6 Nov
    assert L.load_pending(settings, con)[0]["status"] == "rejected"


def test_conflicting_revision_is_never_overwritten(settings, con):
    _archive(settings, con, REAL, date(2026, 11, 6))
    L.load_pending(settings, con)
    revised = REAL.replace(N50_LINE, N50_LINE.replace(",24388.05,25030.35,", ",24388.05,25000,"))
    _archive(settings, con, revised, date(2026, 11, 6), name="revised.csv")
    r = L.load_pending(settings, con)[0]
    assert r["status"] == "rejected" and "conflicting" in r["detail"]
    assert _n50(con, date(2026, 11, 6))[0] == 25030.35
    assert con.execute("SELECT count(*) FROM quality_issues WHERE check_name='conflicting_revision'").fetchone()[0] == 1


def test_changed_source_columns_are_rejected(settings, con):
    _archive(settings, con, REAL.replace("Closing Index Value", "Close"), date(2026, 11, 6))
    r = L.load_pending(settings, con)[0]
    assert r["status"] == "rejected" and "Closing Index Value" in r["detail"]


def test_one_bad_row_rejects_the_whole_file(settings, con):
    bad = N50_LINE.replace("24538.2,25030.35,24388.05", "24538.2,24000,24388.05")  # high < low
    _archive(settings, con, REAL.replace(N50_LINE, bad), date(2026, 11, 6))
    r = L.load_pending(settings, con)[0]
    assert r["status"] == "rejected" and "ohlc_inconsistent" in r["detail"]
    assert con.execute("SELECT count(*) FROM price_bars").fetchone()[0] == 0


def test_day_over_day_outlier_is_flagged_across_files_but_loaded(settings, con):
    day1 = REAL.replace("06-11-2026", "05-11-2026")
    day1 = day1.replace(N50_LINE.replace("06-11-2026", "05-11-2026"),
                        "Nifty 50,05-11-2026,20000,20000,20000,20000,0,0,1,1,20,3,1")
    _archive(settings, con, day1, date(2026, 11, 5), name="d1.csv")
    _archive(settings, con, REAL, date(2026, 11, 6), name="d2.csv")
    results = L.load_pending(settings, con)
    assert [r["status"] for r in results] == ["loaded", "loaded"]  # oldest target date first
    assert _n50(con, date(2026, 11, 6)) == (25030.35, "flagged")    # ln(25030/20000) = 0.22 > 0.15
    assert con.execute("SELECT count(*) FROM price_bars WHERE obs_date='2026-11-06' AND quality_status='flagged'"
                       ).fetchone()[0] == 1
