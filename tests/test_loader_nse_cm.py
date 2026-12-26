"""Equity/ETF bhavcopy loader, on real NSE rows (fixtures cut from archived 5 and 8 Jul 2024 files)."""
import io
import zipfile
from datetime import date

from imrl import storage
from imrl.loaders import nse_cm as L
from tests.conftest import FIXTURES


def _archive(settings, con, data: bytes, source, target, name):
    fid = storage.archive_raw(settings, con, source_id=source, data=data, original_name=name)
    con.execute("INSERT INTO fetch_events VALUES (?, ?, ?, 'u', 'archived', 200, ?, NULL, NULL, now()::TIMESTAMP,"
                " NULL, 'test', now()::TIMESTAMP)", [fid[:20] + source, source, target, fid])
    return fid


def _fixture(name):
    return (FIXTURES / name).read_bytes()


def _rewrite(zbytes, fn):
    zin = zipfile.ZipFile(io.BytesIO(zbytes))
    inner = zin.namelist()[0]
    text = fn(zin.read(inner).decode("utf-8"))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(inner, text)
    return out.getvalue()


def test_udiff_loads_covered_classes_and_skips_debt(settings, con):
    _archive(settings, con, _fixture("cm_udiff_20240705.zip"), "nse_cm_bhavcopy", date(2024, 7, 5), "u5.zip")
    r = L.load_pending(settings, con)[0]
    assert (r["status"], r["rows_in_file"], r["rows_mapped"], r["rows_inserted"]) == ("loaded", 22, 19, 19)
    assert r["skipped"] == {"E1": 1, "N6": 2}
    classes = dict(con.execute("""SELECT asset_class, count(*) FROM instruments WHERE notes LIKE 'auto%'
                                  GROUP BY 1""").fetchall())
    assert classes == {"equity": 9, "etf": 3, "sgb": 2, "gsec": 2, "tbill": 1, "reit_invit": 2}
    assert con.execute("SELECT count(*) FROM cm_bar_extras").fetchone()[0] == 19
    # every instrument id is NSE:<series>:<ISIN> and matches its extras row
    assert con.execute("""SELECT count(*) FROM cm_bar_extras e WHERE e.instrument_id <> 'NSE:' || e.series || ':' || e.isin""").fetchone()[0] == 0


def test_legacy_and_udiff_agree_on_the_overlap_day(settings, con):
    _archive(settings, con, _fixture("cm_udiff_20240705.zip"), "nse_cm_bhavcopy", date(2024, 7, 5), "u5.zip")
    _archive(settings, con, _fixture("cm_legacy_05JUL2024.zip"), "nse_cm_bhavcopy_legacy", date(2024, 7, 5), "l5.zip")
    assert [r["status"] for r in L.load_pending(settings, con)] == ["loaded", "loaded"]
    diff = con.execute("""SELECT count(*) FROM price_bars u JOIN price_bars l USING (instrument_id, obs_date)
        WHERE u.source_id='nse_cm_bhavcopy' AND l.source_id='nse_cm_bhavcopy_legacy'
          AND NOT (u.open IS NOT DISTINCT FROM l.open AND u.high IS NOT DISTINCT FROM l.high
                   AND u.low IS NOT DISTINCT FROM l.low AND u.close IS NOT DISTINCT FROM l.close
                   AND u.volume IS NOT DISTINCT FROM l.volume AND abs(u.turnover - l.turnover) < 1)""").fetchone()[0]
    matched = con.execute("""SELECT count(*) FROM price_bars u JOIN price_bars l USING (instrument_id, obs_date)
        WHERE u.source_id='nse_cm_bhavcopy' AND l.source_id='nse_cm_bhavcopy_legacy'""").fetchone()[0]
    assert (matched, diff) == (19, 0)


def test_reload_is_idempotent_and_next_day_links(settings, con):
    fid = _archive(settings, con, _fixture("cm_udiff_20240705.zip"), "nse_cm_bhavcopy", date(2024, 7, 5), "u5.zip")
    _archive(settings, con, _fixture("cm_udiff_20240708.zip"), "nse_cm_bhavcopy", date(2024, 7, 8), "u8.zip")
    assert [r["status"] for r in L.load_pending(settings, con)] == ["loaded", "loaded"]
    again = L.load_file(settings, con, fid)
    assert (again["rows_inserted"], again["rows_existing"]) == (0, 19)
    assert L.pending_files(con) == []


def test_bad_row_is_quarantined_not_the_whole_day(settings, con):
    def break_one(text):
        lines = text.splitlines()
        h = lines[0].split(",")
        f = lines[1].split(",")
        f[h.index("HghPric")] = str(float(f[h.index("LwPric")]) / 2)   # high far below low
        return "\n".join([lines[0], ",".join(f)] + lines[2:]) + "\n"
    _archive(settings, con, _rewrite(_fixture("cm_udiff_20240705.zip"), break_one), "nse_cm_bhavcopy",
             date(2024, 7, 5), "u5bad.zip")
    r = L.load_pending(settings, con)[0]
    assert (r["status"], r["rows_inserted"], r["quarantined"]) == ("loaded", 18, 1)
    assert con.execute("SELECT count(*) FROM quality_issues WHERE check_name='ohlc_inconsistent'").fetchone()[0] == 1


def test_two_digit_year_is_read_but_must_still_match_the_requested_date(settings, con):
    """NSE's cm13JUL2020bhav.csv dates its rows '13-Jul-20'."""
    short = _rewrite(_fixture("cm_legacy_05JUL2024.zip"), lambda t: t.replace("05-JUL-2024", "05-Jul-24"))
    _archive(settings, con, short, "nse_cm_bhavcopy_legacy", date(2024, 7, 5), "ok.zip")
    assert [(r["status"], r["obs_date"]) for r in L.load_pending(settings, con)] == [("loaded", date(2024, 7, 5))]
    assert con.execute("SELECT DISTINCT obs_date FROM price_bars").fetchall() == [(date(2024, 7, 5),)]
    other = _rewrite(_fixture("cm_legacy_05JUL2024.zip"), lambda t: t.replace("05-JUL-2024", "06-Jul-24"))
    _archive(settings, con, other, "nse_cm_bhavcopy_legacy", date(2024, 7, 8), "bad.zip")
    assert [r["status"] for r in L.load_pending(settings, con)] == ["rejected"]


def test_wrong_date_rejects_file(settings, con):
    _archive(settings, con, _fixture("cm_udiff_20240705.zip"), "nse_cm_bhavcopy", date(2024, 7, 8), "u5.zip")
    r = L.load_pending(settings, con)[0]
    assert r["status"] == "rejected" and "requested 2024-07-08" in r["detail"]
    assert con.execute("SELECT count(*) FROM price_bars").fetchone()[0] == 0


def test_conflicting_revision_quarantines_row_and_keeps_original(settings, con):
    _archive(settings, con, _fixture("cm_udiff_20240705.zip"), "nse_cm_bhavcopy", date(2024, 7, 5), "u5.zip")
    L.load_pending(settings, con)
    first = con.execute("SELECT instrument_id, close FROM price_bars ORDER BY instrument_id LIMIT 1").fetchone()

    def bump(text):
        lines = text.splitlines()
        h = lines[0].split(",")
        out = [lines[0]]
        for line in lines[1:]:
            f = line.split(",")
            if "NSE:" + f[h.index("SctySrs")] + ":" + f[h.index("ISIN")] == first[0]:
                f[h.index("ClsPric")] = str(float(f[h.index("ClsPric")]) + 0.05)
                f[h.index("HghPric")] = str(max(float(f[h.index("HghPric")]), float(f[h.index("ClsPric")])))
            out.append(",".join(f))
        return "\n".join(out) + "\n"
    _archive(settings, con, _rewrite(_fixture("cm_udiff_20240705.zip"), bump), "nse_cm_bhavcopy", date(2024, 7, 5), "rev.zip")
    r = L.load_pending(settings, con)[0]
    assert r["quarantined"] == 1
    assert con.execute("SELECT close FROM price_bars WHERE instrument_id=?", [first[0]]).fetchone()[0] == first[1]
