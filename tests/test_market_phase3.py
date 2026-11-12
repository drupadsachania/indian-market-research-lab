"""Phase 3 completion: window returns, correlations, regimes (point-in-time), trend strength,
volume anomalies, new-listing returns across series changes, derivatives positioning."""
import math
from datetime import date, timedelta

import numpy as np
import pytest

from imrl.market import correlations, derivatives, ipo, regimes, returns, snapshot, volume
from imrl.market.common import rolling_corr, window_return
from tests.test_market import _bar, _cm, _equity


def _sessions(n, start=date(2024, 1, 1)):
    out, d = [], start
    while len(out) < n:
        if d.isoweekday() <= 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def test_window_return_requires_coverage_and_last_day():
    cal = _sessions(20)
    rets = {d: 0.01 for d in cal}
    r, n, cov = window_return(rets, cal, cal[9], cal[-1])           # 10 sessions in (start, end]
    assert (n, cov) == (10, 1.0) and r == pytest.approx(math.exp(0.10) - 1)
    del rets[cal[12]]                                                # 9/10 = 90% < 95%
    assert window_return(rets, cal, cal[9], cal[-1])[0] is None
    rets = {d: 0.01 for d in cal[:-1]}                               # last session missing
    assert window_return(rets, cal, cal[0], cal[-1])[0] is None


def test_rolling_corr_matches_numpy():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    y = 0.5 * x + rng.normal(size=300)
    c = rolling_corr(x, y, 60)
    assert len(c) == 241
    assert c[-1] == pytest.approx(np.corrcoef(x[-60:], y[-60:])[0, 1])
    assert rolling_corr(x, x, 60)[0] == pytest.approx(1.0)


def test_sql_correlations_match_reference(con):
    rng = np.random.default_rng(2)
    days = _sessions(320)
    a, b = 100.0, 100.0
    for d, e1, e2 in zip(days, rng.normal(0, 0.01, 320), rng.normal(0, 0.01, 320)):
        a *= math.exp(e1)
        b *= math.exp(0.6 * e1 + 0.8 * e2)
        _bar(con, "NSE_IDX:NIFTY_50", d, a)
        _bar(con, "NSE_IDX:NIFTY_BANK", d, b)
    returns.build(con)
    correlations.build(con)
    got = con.execute("""SELECT corr FROM corr_rolling WHERE a='NSE_IDX:NIFTY_BANK' AND "window"=250
                         ORDER BY obs_date""").fetchall()
    ra = [x for (x,) in con.execute("SELECT ret_log FROM returns_daily WHERE instrument_id='NSE_IDX:NIFTY_50' ORDER BY obs_date").fetchall()]
    rb = [x for (x,) in con.execute("SELECT ret_log FROM returns_daily WHERE instrument_id='NSE_IDX:NIFTY_BANK' ORDER BY obs_date").fetchall()]
    ref = rolling_corr(np.array(rb), np.array(ra), 250)
    assert np.allclose([g for (g,) in got], ref, atol=1e-12)


def test_regimes_are_point_in_time_and_correct():
    rng = np.random.default_rng(3)
    n = 700
    rets = np.r_[rng.normal(0.001, 0.005, 600), rng.normal(-0.004, 0.03, 100)]   # calm uptrend, then volatile fall
    closes = 100 * np.exp(np.cumsum(rets))
    dates = _sessions(n)
    full = regimes.classify(dates, closes, [0.0] + list(rets[1:]))
    part = regimes.classify(dates[:650], closes[:650], [0.0] + list(rets[1:650]))
    assert [r["regime"] for r in full[:650]] == [r["regime"] for r in part]     # future data changes nothing
    assert full[599]["trend"] == "up" and full[620]["vol"] == "volatile"          # 20 sessions into the shock
    assert full[-1]["regime"] == "down_volatile"
    assert full[269]["regime"] is None and full[270]["regime"] is not None        # warm-up: 20 + 250 sessions


def test_trend_strength_straight_line():
    t = snapshot.trend_strength(np.linspace(100, 200, 300))
    assert t["efficiency_60"] == pytest.approx(1.0) and t["up_days_60"] == pytest.approx(1.0)
    assert t["sma200_slope_20"] > 0


def test_volume_anomaly_flags_a_spike(con):
    iid = _equity(con, "INE000000005")
    days = _sessions(62)
    for k, d in enumerate(days):
        _cm(con, iid, d, 100.0, 100.0)
        v = 1e6 * (1.2 if k % 2 else 0.8) if k < 61 else 2e7                    # last day: ~20x typical
        con.execute("UPDATE price_bars SET volume=?, turnover=? WHERE instrument_id=? AND obs_date=?", [v, v * 100, iid, d])
    returns.build(con)
    volume.build(con)
    z, mult = con.execute("SELECT z, volume_vs_typical FROM volume_anomalies").fetchone()
    assert z > 10 and mult == pytest.approx(2e7 / math.exp(np.mean(np.log([1.2e6 if k % 2 else 0.8e6 for k in range(1, 61)]))))


def test_listing_returns_survive_a_series_change(con):
    days = _sessions(40, date(2024, 3, 1))
    for d in days:
        _bar(con, "NSE_IDX:NIFTY_50", d, 100.0)
        _bar(con, "NSE_IDX:NIFTY_500", d, 100.0)
    # bhavcopy history must start before the listing (15-session buffer): an old stock from day 1
    old = _equity(con, "INE000000099")
    for d in days:
        _cm(con, old, d, 50.0, 50.0)
    st = _equity(con, "INE00000000S", series="ST")
    sm = _equity(con, "INE00000000S", series="SM")
    px = 10.0
    for k, d in enumerate(days[20:]):                                            # listed on session 21
        prev, px = px, px * 1.01
        _cm(con, st if k < 3 else sm, d, px, prev if k else px, series="ST" if k < 3 else "SM")
    con.execute("UPDATE cm_bar_extras SET symbol='NEWSME' WHERE isin='INE00000000S'")
    returns.build(con)
    ipo.build(con)
    seg, r1w = con.execute("SELECT segment, ret_1w FROM ipo_listings WHERE isin='INE00000000S'").fetchone()
    assert seg == "SME" and r1w == pytest.approx(1.01 ** 5 - 1)                 # spans the ST -> SM switch


def test_derivatives_pcr_and_basis(con):
    rows = [("IDO:NIFTY:2026-11-23:25000:CE", "IDO", "2026-11-23", 25000, "CE", 100.0, 3000),
            ("IDO:NIFTY:2026-11-23:25000:PE", "IDO", "2026-11-23", 25000, "PE", 90.0, 1500),
            ("IDO:NIFTY:2026-11-30:25000:PE", "IDO", "2026-11-30", 25000, "PE", 120.0, 2500),
            ("IDF:NIFTY:2026-11-23:-:FUT", "IDF", "2026-11-23", None, None, 25100.0, 10000)]
    for cid, t, exp, k, ot, settle, oi in rows:
        con.execute("""INSERT INTO fo_bars VALUES (?, DATE '2026-11-13', 'nse_fo_bhavcopy', ?, 'NIFTY', ?, ?, ?,
                       0,0,0,0, ?, 25000.0, ?, 0, 0, 0, 0, 65, now()::TIMESTAMP, 'validated', 'f', 't')""",
                    [cid, t, exp, k, ot, settle, oi])
    derivatives.build(con)
    pn, pa, basis, ann, dte = con.execute("""SELECT pcr_near, pcr_all, basis_near, basis_annualised, days_to_expiry
                                            FROM deriv_index_daily""").fetchone()
    assert pn == pytest.approx(1500 / 3000) and pa == pytest.approx(4000 / 3000)
    assert basis == pytest.approx(0.004) and dte == 10 and ann == pytest.approx(0.004 * 36.5)


def test_concentration_spread(con):
    from imrl.market import performance
    a = b = 100.0
    for d in _sessions(30):
        a, b = a * 1.01, b * 1.005
        _bar(con, "NSE_IDX:NIFTY_50", d, 100.0)                                    # session calendar
        _bar(con, "NSE_IDX:NIFTY_100", d, a)
        _bar(con, "NSE_IDX:NIFTY100_EQUAL_WEIGHT", d, b)
    returns.build(con)
    performance.build_concentration(con)
    cap, ew, spread, n = con.execute("""SELECT cap_ret, ew_ret, spread, n_sessions FROM concentration
                                       WHERE pair LIKE 'Nifty 100%' AND "window" = '1w'""").fetchone()
    assert n == 5 and cap == pytest.approx(1.01 ** 5 - 1) and ew == pytest.approx(1.005 ** 5 - 1)
    assert spread == pytest.approx((1.01 / 1.005) ** 5 - 1)                     # cap-weight led: gains concentrated
