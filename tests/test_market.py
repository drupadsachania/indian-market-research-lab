"""Phase 3 calculations against hand-checkable values."""
import math
from datetime import date, timedelta

import numpy as np
import pytest

from imrl.market import breadth, returns, snapshot, stylized


def _bar(con, inst, d, close, source="nse_index_close", q="validated"):
    con.execute("INSERT INTO price_bars VALUES (?,?,?,?,?,?,0,0,?, 'daily', NULL, TIMESTAMP '2026-11-12 12:00:00', ?, 'f', 't')",
                [inst, d, close, close, close, close, source, q])


def _equity(con, isin, series="EQ"):
    iid = f"NSE:{series}:{isin}"
    con.execute("INSERT INTO instruments VALUES (?, ?, 'equity', 'eq', 'NSE', 'nse_cm_bhavcopy', ?, ?, 'INR', 'daily', TRUE, 't')",
                [iid, isin, isin, isin])
    return iid


def _cm(con, iid, d, close, prev_pub, series="EQ"):
    _bar(con, iid, d, close, source="nse_cm_bhavcopy")
    isin = iid.split(":")[2]
    con.execute("INSERT INTO cm_bar_extras VALUES (?, ?, 'nse_cm_bhavcopy', ?, ?, ?, ?, NULL, 1)",
                [iid, d, isin, series, isin, prev_pub])


def test_returns_only_across_consecutive_sessions(con):
    for d, c in (("2026-11-02", 100.0), ("2026-11-03", 110.0), ("2026-11-04", 99.0)):
        _bar(con, "NSE_IDX:NIFTY_50", d, c)
    _bar(con, "NSE_IDX:NIFTY_IT", "2026-11-02", 50.0)
    _bar(con, "NSE_IDX:NIFTY_IT", "2026-11-04", 60.0)          # missing 03: no return across the gap
    returns.build(con)
    got = {(r[0], str(r[1])): r[2] for r in con.execute(
        "SELECT instrument_id, obs_date, ret_simple FROM returns_daily").fetchall()}
    assert got == {("NSE_IDX:NIFTY_50", "2026-11-03"): pytest.approx(0.10),
                   ("NSE_IDX:NIFTY_50", "2026-11-04"): pytest.approx(-0.10)}


def test_equity_split_uses_exchange_previous_close(con):
    iid = _equity(con, "INE000000001")
    _cm(con, iid, "2026-11-02", 200.0, 198.0)
    _cm(con, iid, "2026-11-03", 101.0, 100.0)                   # 2:1 split: stored prev 200, published prev 100
    returns.build(con)
    method, r, adj = con.execute("SELECT method, ret_simple, prev_close_adjusted FROM returns_daily "
                                 "WHERE obs_date='2026-11-03'").fetchone()
    assert (method, adj) == ("exchange_prev_close", True) and r == pytest.approx(0.01)   # not -49.5%


def test_drawdown_ewma_and_trailing():
    mdd, pk, tr, cur = snapshot.drawdown(np.array([100, 120, 90, 130, 117.0]))
    assert (mdd, pk, tr) == (pytest.approx(-0.25), 1, 2) and cur == pytest.approx(-0.10)
    assert snapshot.ewma_vol(np.full(100, 0.01)) == pytest.approx(0.01 * math.sqrt(252))
    ds = [date(2025, 1, 1) + timedelta(days=i) for i in range(400)]
    closes = np.array([100.0 + i for i in range(400)])
    assert snapshot.trailing(ds, closes, 365) == pytest.approx(closes[-1] / closes[399 - 365] - 1)


def test_latest_run_ignores_stray_early_bar():
    d = lambda s: date.fromisoformat(s)  # noqa: E731
    # a stray 2016 bar, then a chain from 2020-01-27; the 2016 bar has no return (gap), so the chain starts 2020-01-27
    dates = [d("2020-01-28"), d("2020-01-29"), d("2020-01-30")]
    prevs = [d("2020-01-27"), d("2020-01-28"), d("2020-01-29")]
    assert snapshot.latest_run(dates, prevs) == d("2020-01-27")
    # a break inside the history: the chain restarts after it
    dates2 = [d("2020-01-28"), d("2020-03-03"), d("2020-03-04")]
    prevs2 = [d("2020-01-27"), d("2020-03-02"), d("2020-03-03")]
    assert snapshot.latest_run(dates2, prevs2) == d("2020-03-02")


def test_stylized_detects_known_properties():
    ds = [date(2010, 1, 1) + timedelta(days=i) for i in range(5000)]
    alt = np.array([0.01, -0.01] * 2500)
    d = stylized.describe(alt, ds)
    assert d["acf1_r"] == pytest.approx(-1, abs=1e-3) and d["lb10_r_p"] < 1e-10
    rng = np.random.default_rng(0)
    normal = stylized.describe(rng.normal(0, 0.01, 5000), ds)
    fat = stylized.describe(rng.standard_t(4, 5000) * 0.01, ds)
    assert abs(normal["excess_kurtosis"]) < 0.3 and normal["jb_p"] > 0.01
    assert fat["excess_kurtosis"] > 1.0 and fat["jb_p"] < 1e-6
    crash = np.r_[np.full(4999, 0.001), -0.2]
    assert stylized.describe(crash, ds)["skew"] < -10


def test_breadth_counts_main_board_only_and_survives_splits(con):
    up, down, flat, split = (_equity(con, f"INE00000000{i}") for i in range(1, 5))
    be = _equity(con, "INE000000009", series="BE")
    for iid, (c, p) in zip((up, down, flat, split), ((105, 100), (95, 100), (100, 100), (101, 100))):
        _cm(con, iid, "2026-11-03", c, p)
    _cm(con, be, "2026-11-03", 50, 40, series="BE")             # not main board: excluded
    breadth.build(con)
    row = con.execute("SELECT n, advances, declines, unchanged, ad_ratio FROM breadth_daily").fetchone()
    assert row == (4, 2, 1, 1, 2.0)
