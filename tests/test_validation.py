from datetime import date

from imrl import storage, validation
from tests.conftest import FIXTURES

TODAY = date(2026, 11, 9)  # a Monday


def _staging(con):
    # staging tables deliberately have NO primary key, so duplicates can be detected before insert
    con.execute("CREATE TEMP TABLE stg AS SELECT * FROM price_bars LIMIT 0")


def _bar(con, inst, d, o, h, l, c, retrieved="2026-11-07 12:00:00"):
    con.execute("INSERT INTO stg VALUES (?,?,?,?,?,?,0,0,'nse_index_close','daily',NULL,?,"
                "'unchecked','f','0.1.0')", [inst, d, o, h, l, c, retrieved])


def test_clean_data_has_no_issues(settings, con):
    _staging(con)
    for d, c in [("2026-11-04", 100.0), ("2026-11-05", 101.0), ("2026-11-06", 99.5)]:
        _bar(con, "NSE_IDX:NIFTY_50", d, c, c + 1, c - 1, c)
    assert validation.check_price_bars(con, "stg", settings, TODAY) == []


def test_each_planted_fault_is_caught_exactly(settings, con):
    _staging(con)
    N50 = "NSE_IDX:NIFTY_50"
    _bar(con, N50, "2026-11-02", 100, 101, 99, 100)
    _bar(con, N50, "2026-11-03", 100, 101, 99, 100)
    _bar(con, N50, "2026-11-03", 100, 101, 99, 100)            # duplicate
    _bar(con, N50, "2026-11-04", 100, 99, 101, 100)            # high < low
    _bar(con, N50, "2026-11-05", 100, 130, 99, 125)            # +22% jump -> outlier warning
    _bar(con, N50, "2026-11-07", 125, 126, 124, 125)           # Saturday
    _bar(con, N50, "2026-11-12", 125, 126, 124, 125, "2026-11-12 12:00:00")  # future
    _bar(con, N50, "2026-11-06", 125, 126, 124, None)          # missing close
    _bar(con, "NSE_IDX:NOT_REAL", "2026-11-06", 1, 1, 1, 1)    # not in master
    _bar(con, "NSE_IDX:NIFTY_IT", "2026-11-06", 1, 1, 1, 1, "2026-11-05 03:00:00")  # retrieved too early
    found = {(i.check, i.record_key.split("|")[1]) for i in validation.check_price_bars(con, "stg", settings, TODAY)}
    assert found == {
        ("duplicate_key", "2026-11-03"),
        ("ohlc_inconsistent", "2026-11-04"),
        ("return_outlier", "2026-11-05"),
        ("weekend_date", "2026-11-07"),
        ("future_date", "2026-11-12"),
        ("missing_value", "2026-11-06"),
        ("unknown_instrument", "2026-11-06"),
        ("retrieved_before_observation", "2026-11-06"),
    }


def test_listed_special_session_is_not_a_weekend_error(settings, con):
    _staging(con)
    _bar(con, "NSE_IDX:NIFTY_50", "2023-11-12", 100, 101, 99, 100)   # Sunday Muhurat, listed in config
    _bar(con, "NSE_IDX:NIFTY_50", "2023-11-11", 100, 101, 99, 100)   # Saturday, not listed
    weekend = [i.record_key.split("|")[1] for i in validation.check_price_bars(con, "stg", settings, TODAY)
               if i.check == "weekend_date"]
    assert weekend == ["2023-11-11"]


def test_return_check_never_spans_a_gap_in_sessions(settings, con):
    _staging(con)
    for d in ("2026-11-02", "2026-11-03", "2026-11-04"):
        _bar(con, "NSE_IDX:NIFTY_50", d, 100, 101, 99, 100)           # defines the sessions
    _bar(con, "NSE_IDX:NIFTY_IT", "2026-11-02", 100, 101, 99, 100)
    _bar(con, "NSE_IDX:NIFTY_IT", "2026-11-04", 190, 191, 189, 190)   # missing 03: +64% over 2 sessions
    assert [i for i in validation.check_price_bars(con, "stg", settings, TODAY) if i.check == "return_outlier"] == []


def test_sync_quality_status_clears_stale_flags_only(settings, con):
    con.execute("""INSERT INTO price_bars VALUES
        ('NSE_IDX:NIFTY_50', DATE '2026-11-05', 1,1,1,1,0,0,'nse_index_close','daily',NULL,TIMESTAMP '2026-11-06 12:00:00','flagged','f','0.1.0'),
        ('NSE_IDX:NIFTY_IT', DATE '2026-11-05', 1,1,1,1,0,0,'nse_index_close','daily',NULL,TIMESTAMP '2026-11-06 12:00:00','validated','f','0.1.0')""")
    issues = [validation.Issue("return_outlier", "price_bars", "warning", "NSE_IDX:NIFTY_IT|2026-11-05|nse_index_close", "x")]
    validation.sync_quality_status(con, issues)
    got = dict(con.execute("SELECT instrument_id, quality_status FROM price_bars").fetchall())
    assert got == {"NSE_IDX:NIFTY_50": "validated", "NSE_IDX:NIFTY_IT": "flagged"}
    assert con.execute("SELECT close FROM price_bars WHERE instrument_id='NSE_IDX:NIFTY_IT'").fetchone()[0] == 1


def test_schema_check_reports_missing_and_mistyped_columns(settings, con):
    con.execute("CREATE TEMP TABLE bad AS SELECT 'x' AS instrument_id, '2026-01-01' AS obs_date")
    issues = validation.check_price_bars(con, "bad", settings, TODAY)
    assert {i.record_key for i in issues if "missing" in i.detail} >= {"close", "raw_file_id"}
    assert any(i.record_key == "obs_date" and "VARCHAR" in i.detail for i in issues)


def test_issues_are_recorded_not_fixed(settings, con):
    _staging(con)
    _bar(con, "NSE_IDX:NIFTY_50", "2026-11-04", 100, 99, 101, 100)
    issues = validation.check_price_bars(con, "stg", settings, TODAY)
    validation.save_issues(con, issues, "run1")
    assert con.execute("SELECT count(*) FROM quality_issues WHERE run_id='run1'").fetchone()[0] == 1
    assert con.execute("SELECT high, low FROM stg").fetchone() == (99, 101)  # untouched


def test_business_days_and_freshness(settings, con):
    assert validation.business_days_between(date(2026, 11, 6), date(2026, 11, 9), set()) == 1   # Fri -> Mon
    assert validation.business_days_between(date(2026, 11, 6), date(2026, 11, 9), {date(2026, 11, 9)}) == 0
    con.execute("""INSERT INTO price_bars VALUES
        ('NSE_IDX:NIFTY_50', DATE '2026-11-06', 1,1,1,1,0,0,'nse_index_close','daily',NULL,
         TIMESTAMP '2026-11-06 12:00:00','unchecked','f','0.1.0'),
        ('NSE_IDX:NIFTY_IT', DATE '2026-10-30', 1,1,1,1,0,0,'nse_index_close','daily',NULL,
         TIMESTAMP '2026-10-30 12:00:00','unchecked','f','0.1.0')""")
    rep = {r["instrument_id"]: r for r in validation.freshness_report(con, settings, TODAY)}
    assert rep["NSE_IDX:NIFTY_50"]["status"] == "fresh" and rep["NSE_IDX:NIFTY_50"]["lag"] == 1
    assert rep["NSE_IDX:NIFTY_IT"]["status"] == "stale" and rep["NSE_IDX:NIFTY_IT"]["lag"] == 6
    assert rep["NSE_IDX:NIFTY_BANK"]["status"] == "unavailable" and rep["NSE_IDX:NIFTY_BANK"]["last_obs"] is None
    assert rep["NSE_IDX:NIFTY_50"]["calendar"] == "weekdays_only"  # holiday file not yet populated


def test_real_nse_file_end_to_end(settings, con):
    """Archive the real NSE file, map it through the instrument master, validate. This
    proves the platform handles a real source. The production loader is Phase 2."""
    fid = storage.archive_raw(settings, con, source_id="nse_index_close",
                              data=(FIXTURES / "nse_ind_close_all_06112026.csv").read_bytes(),
                              original_name="ind_close_all_06112026.csv")
    path = storage.raw_path(settings, con, fid).as_posix()
    con.execute(f"""
        CREATE TEMP TABLE stg AS
        SELECT i.instrument_id, strptime(r."Index Date", '%d-%m-%Y')::DATE AS obs_date,
               TRY_CAST(r."Open Index Value" AS DOUBLE) AS open, TRY_CAST(r."High Index Value" AS DOUBLE) AS high,
               TRY_CAST(r."Low Index Value" AS DOUBLE) AS low, TRY_CAST(r."Closing Index Value" AS DOUBLE) AS close,
               TRY_CAST(r."Volume" AS DOUBLE) AS volume, TRY_CAST(r."Turnover (Rs. Cr.)" AS DOUBLE) AS turnover,
               'nse_index_close' AS source_id, 'daily' AS frequency, NULL::TIMESTAMP AS published_at_utc,
               TIMESTAMP '2026-11-08 05:00:00' AS retrieved_at_utc, 'unchecked' AS quality_status,
               '{fid}' AS raw_file_id, '0.1.0' AS processing_version
        FROM read_csv('{path}', header=true, all_varchar=true) r
        JOIN instruments i ON i.source_symbol = r."Index Name" AND i.source_id = 'nse_index_close'""")
    n = con.execute("SELECT count(*) FROM stg").fetchone()[0]
    assert n == con.execute("SELECT count(*) FROM instruments WHERE source_id='nse_index_close'").fetchone()[0]
    close = con.execute("SELECT close FROM stg WHERE instrument_id='NSE_IDX:NIFTY_50'").fetchone()[0]
    assert close == 25030.35  # matches the raw file
    assert validation.check_price_bars(con, "stg", settings, TODAY) == []


def test_split_with_prev_close_published_is_not_flagged(settings, con):
    _staging(con)
    iid = "NSE:EQ:INE000000001"
    con.execute("INSERT INTO instruments VALUES (?, 'Test Co', 'equity', 'eq', 'NSE', 'nse_cm_bhavcopy', "
                "'TESTCO', 'INE000000001', 'INR', 'daily', TRUE, 't')", [iid])
    con.execute("INSERT INTO stg VALUES (?, '2026-11-05', 200, 200, 200, 200, 0, 0, 'nse_cm_bhavcopy', 'daily', "
                "NULL, TIMESTAMP '2026-11-07 12:00:00', 'unchecked', 'f', '0.1.0')", [iid])
    con.execute("INSERT INTO stg VALUES (?, '2026-11-06', 101, 101, 101, 101, 0, 0, 'nse_cm_bhavcopy', 'daily', "
                "NULL, TIMESTAMP '2026-11-07 12:00:00', 'unchecked', 'f', '0.1.0')", [iid])
    con.execute("INSERT INTO cm_bar_extras VALUES (?, '2026-11-06', 'nse_cm_bhavcopy', 'TESTCO', 'EQ', "
                "'INE000000001', 100.0, NULL, 1)", [iid])
    outliers = [i for i in validation.check_price_bars(con, "stg", settings, TODAY) if i.check == "return_outlier"]
    assert outliers == []


def test_volatility_index_uses_higher_return_outlier_threshold(settings, con):
    _staging(con)
    _bar(con, "NSE_IDX:INDIA_VIX", "2026-11-04", 10.0, 10.5, 9.5, 10.0)
    _bar(con, "NSE_IDX:INDIA_VIX", "2026-11-05", 12.2, 12.5, 11.8, 12.2)   # +20% (ln=0.199) <= 0.35: ok
    _bar(con, "NSE_IDX:INDIA_VIX", "2026-11-06", 18.0, 18.5, 17.5, 18.0)   # ln(18/12.2)=0.389 > 0.35: flagged
    outliers = [i.record_key.split("|")[1]
                for i in validation.check_price_bars(con, "stg", settings, TODAY)
                if i.check == "return_outlier"]
    assert outliers == ["2026-11-06"]


def test_returns_quality_keeps_legitimate_move_and_flags_unadjusted_bonus(con):
    from imrl.market import returns
    iid = "NSE:EQ:INE000000002"
    con.execute("INSERT INTO instruments VALUES (?, 'Move Co', 'equity', 'eq', 'NSE', 'nse_cm_bhavcopy', "
                "'MOVECO', 'INE000000002', 'INR', 'daily', TRUE, 't')", [iid])
    for d, c, q in [("2026-11-04", 100.0, "validated"),
                    ("2026-11-05", 119.0, "flagged"),     # +19% move (ln=0.174 <= 0.35): stays validated
                    ("2026-11-06", 42.84, "flagged")]:    # -64% unadjusted bonus (|ln|=1.02 > 0.60): flagged
        con.execute("INSERT INTO price_bars VALUES (?,?,?,?,?,?,0,0,'nse_cm_bhavcopy','daily',NULL,"
                    "TIMESTAMP '2026-11-07 12:00:00',?,'f','0.1.0')", [iid, d, c, c, c, c, q])
    returns.build(con)
    got = [(str(d), q) for d, q in con.execute(
        "SELECT obs_date, quality FROM returns_daily ORDER BY obs_date").fetchall()]
    assert got == [("2026-11-05", "validated"), ("2026-11-06", "flagged")]
