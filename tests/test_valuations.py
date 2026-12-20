"""Tests for index valuation loading (P/E, P/B, Div Yield), backfill, and index_valuations_latest."""
from datetime import date, timedelta

import pytest

from imrl import storage
from imrl.loaders import nse_index_close
from imrl.market import returns, valuations
from tests.conftest import FIXTURES


def test_nse_index_close_loads_valuations_and_is_idempotent(settings, con):
    fid = storage.archive_raw(
        settings,
        con,
        source_id="nse_index_close",
        data=(FIXTURES / "nse_ind_close_all_06112026.csv").read_bytes(),
        original_name="ind_close_all_06112026.csv",
    )
    res1 = nse_index_close.load_file(settings, con, fid)
    assert res1["status"] == "loaded"

    obs = {
        r[0]: (r[1], r[2], r[3])
        for r in con.execute(
            "SELECT series_id, value, unit, quality_status FROM observations WHERE obs_date = DATE '2026-11-06'"
        ).fetchall()
    }
    assert obs["NSE_IDX:NIFTY_50:PE"] == (pytest.approx(20.65), "ratio", "validated")
    assert obs["NSE_IDX:NIFTY_50:PB"] == (pytest.approx(3.07), "ratio", "validated")
    assert obs["NSE_IDX:NIFTY_50:DIV_YIELD"] == (pytest.approx(1.41), "pct", "validated")
    # India VIX has '-' for P/E, P/B, Div Yield -> not inserted
    assert "NSE_IDX:INDIA_VIX:PE" not in obs

    count_after_first = con.execute("SELECT count(*) FROM observations").fetchone()[0]
    res2 = nse_index_close.load_file(settings, con, fid)
    assert res2["status"] == "loaded"
    assert con.execute("SELECT count(*) FROM observations").fetchone()[0] == count_after_first


def test_backfill_valuations_is_idempotent(settings, con):
    fid = storage.archive_raw(
        settings,
        con,
        source_id="nse_index_close",
        data=(FIXTURES / "nse_ind_close_all_06112026.csv").read_bytes(),
        original_name="ind_close_all_06112026.csv",
    )
    nse_index_close.load_file(settings, con, fid)
    expected = con.execute("SELECT count(*) FROM observations WHERE source_id = 'nse_index_close'").fetchone()[0]
    assert expected > 0

    con.execute("DELETE FROM observations WHERE source_id = 'nse_index_close'")
    inserted = nse_index_close.backfill_valuations(settings, con)
    assert inserted == expected
    assert nse_index_close.backfill_valuations(settings, con) == 0


def test_valuations_build_empty_observations(con):
    n = valuations.build(con)
    assert n == 0
    cols = [r[0] for r in con.execute("DESCRIBE index_valuations_latest").fetchall()]
    assert cols == [
        "instrument_id", "obs_date", "pe", "pb", "div_yield", "earnings_yield",
        "pe_pct", "pb_pct", "dy_pct", "n_pe", "drift_3m", "drift_1y", "drift_3y",
        "erp_proxy", "method_version",
    ]


def test_valuations_build_percentiles_drifts_and_erp_proxy(con):
    # Insert 4 days of valuation observations for NIFTY_50
    for d, pe, pb, dy in [
        ("2026-11-02", 18.0, 2.8, 1.5),
        ("2026-11-03", 20.0, 3.0, 1.3),
        ("2026-11-04", 22.0, 3.2, 1.1),
        ("2026-11-05", 20.0, 3.1, 1.2),
    ]:
        for suffix, val, unit in [("PE", pe, "ratio"), ("PB", pb, "ratio"), ("DIV_YIELD", dy, "pct")]:
            con.execute(
                "INSERT INTO observations VALUES (?, ?, ?, ?, ?, 'nse_index_close', 'daily', NULL, "
                "TIMESTAMP '2026-11-06 12:00:00', 'validated', 'f', '0.1.0')",
                [f"NSE_IDX:NIFTY_50:{suffix}", d, d, val, unit],
            )

    # Insert 260 consecutive sessions of price_bars for NIFTY_50 (+0.1%/session log) and RATE_1D (+0.025%/session log)
    d0 = date(2026, 1, 1)
    n50, r1d = 100.0, 1000.0
    import math
    for i in range(260):
        d = d0 + timedelta(days=i)
        if i > 0:
            n50 *= math.exp(0.001)
            r1d *= math.exp(0.00025)
        for iid, c in [("NSE_IDX:NIFTY_50", n50), ("NSE_IDX:RATE_1D", r1d)]:
            con.execute(
                "INSERT INTO price_bars VALUES (?,?,?,?,?,?,0,0,'nse_index_close','daily',NULL,"
                "TIMESTAMP '2026-11-06 12:00:00','validated','f','0.1.0')",
                [iid, d, c, c, c, c],
            )
    returns.build(con)
    n = valuations.build(con)
    assert n == 1

    row = con.execute("SELECT * FROM index_valuations_latest WHERE instrument_id = 'NSE_IDX:NIFTY_50'").fetchone()
    cols = [r[0] for r in con.execute("DESCRIBE index_valuations_latest").fetchall()]
    rec = dict(zip(cols, row))

    assert rec["obs_date"] == date(2026, 11, 5)
    assert rec["pe"] == pytest.approx(20.0)
    assert rec["pb"] == pytest.approx(3.1)
    assert rec["div_yield"] == pytest.approx(1.2)
    assert rec["earnings_yield"] == pytest.approx(5.0)
    assert rec["pe_pct"] == pytest.approx(0.75)   # 3 of 4 <= 20.0
    assert rec["pb_pct"] == pytest.approx(0.75)   # 3 of 4 <= 3.1
    assert rec["dy_pct"] == pytest.approx(0.50)   # 2 of 4 <= 1.2
    assert rec["n_pe"] == 4
    assert rec["drift_3m"] == pytest.approx(0.252)
    assert rec["drift_1y"] == pytest.approx(0.252)
    assert rec["drift_3y"] is None
    # rate_1d_ann = 252 * 0.00025 * 100 = 6.3%; erp_proxy = 5.0 - 6.3 = -1.3
    assert rec["erp_proxy"] == pytest.approx(-1.3)
    assert rec["method_version"] == valuations.METHOD_VERSION
