"""Slim F&O loader on real NSE rows (fixture cut from the archived 6 Nov 2026 F&O bhavcopy)."""
from datetime import date

from imrl.loaders import nse_fo as L
from tests.conftest import FIXTURES
from tests.test_loader_nse_cm import _archive, _rewrite

FIX = (FIXTURES / "fo_udiff_20261106.zip").read_bytes()


def test_slim_filter_keeps_exactly_the_agreed_contracts(settings, con):
    _archive(settings, con, FIX, "nse_fo_bhavcopy", date(2026, 11, 6), "fo.zip")
    r = L.load_pending(settings, con)[0]
    assert (r["status"], r["rows_in_file"], r["rows_mapped"], r["rows_inserted"]) == ("loaded", 19, 13, 13)
    assert r["skipped"] == {"type STO": 2, "other underlying": 2, "far expiry": 1, "outside strike band": 1}
    got = dict(con.execute("SELECT instrument_type || ':' || underlying, count(*) FROM fo_bars GROUP BY 1").fetchall())
    assert got == {"IDF:NIFTY": 3, "IDO:NIFTY": 6, "IDO:BANKNIFTY": 2, **{k: v for k, v in got.items() if k.startswith("STF")}}
    assert sum(v for k, v in got.items() if k.startswith("STF")) == 2
    fut = con.execute("SELECT settle, underlying_price, lot_size FROM fo_bars WHERE contract_id LIKE 'IDF:NIFTY:2026-11-23%'").fetchone()
    assert fut == (25032.4, 25030.35, 65)   # values straight from the NSE file


def test_reload_idempotent(settings, con):
    fid = _archive(settings, con, FIX, "nse_fo_bhavcopy", date(2026, 11, 6), "fo.zip")
    L.load_pending(settings, con)
    again = L.load_file(settings, con, fid)
    assert (again["rows_inserted"], again["rows_existing"]) == (0, 13)


def test_invalid_row_quarantined_and_wrong_date_rejected(settings, con):
    def negative_oi(text):
        lines = text.splitlines()
        h = lines[0].split(",")
        f = lines[1].split(",")
        f[h.index("OpnIntrst")] = "-5"
        return "\n".join([lines[0], ",".join(f)] + lines[2:]) + "\n"
    _archive(settings, con, _rewrite(FIX, negative_oi), "nse_fo_bhavcopy", date(2026, 11, 6), "bad.zip")
    r = L.load_pending(settings, con)[0]
    assert (r["status"], r["rows_inserted"], r["quarantined"]) == ("loaded", 12, 1)
    _archive(settings, con, FIX, "nse_fo_bhavcopy", date(2026, 11, 5), "wrongdate.zip")
    assert L.load_pending(settings, con)[0]["status"] == "rejected"
