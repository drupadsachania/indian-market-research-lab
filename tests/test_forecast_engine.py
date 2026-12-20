"""Unit and end-to-end tests for the quantitative forecast & sentiment engine."""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest

from imrl.market import forecast, returns
from tests.test_market import _bar


def _sessions(n: int, start: date = date(2020, 1, 1)) -> list[date]:
    out: list[date] = []
    d = start
    while len(out) < n:
        if d.isoweekday() <= 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def test_lo_mackinlay_vr_white_noise_and_ar1():
    rng = np.random.default_rng(42)
    wn = rng.normal(0.0, 0.01, size=2000)
    vr_wn, z_wn = forecast.lo_mackinlay_vr(wn, q=5)
    assert 0.85 <= vr_wn <= 1.15
    assert abs(z_wn) < 2.5

    # AR(1) with phi = 0.25 produces positive autocorrelation -> VR(5) > 1.2 & z* > 2
    n = 2000
    ar = np.empty(n, dtype=np.float64)
    eps = rng.normal(0.0, 0.01, size=n)
    ar[0] = eps[0]
    for t in range(1, n):
        ar[t] = 0.25 * ar[t - 1] + eps[t]
    vr_ar, z_ar = forecast.lo_mackinlay_vr(ar, q=5)
    assert vr_ar > 1.2
    assert z_ar > 2.0


def test_garman_klass_vol_synthetic_ohlc():
    o = np.array([100.0, 100.0, np.nan])
    h = np.array([104.0, 100.0, 105.0])
    l = np.array([98.0, 100.0, 95.0])
    c = np.array([102.0, 100.0, 100.0])
    fb = np.array([0.01, 0.02, 0.03])

    gk = forecast.garman_klass_var(o, h, l, c, ret_fallback=fb)
    expected_0 = 0.5 * (math.log(104.0 / 98.0) ** 2) - (2.0 * math.log(2.0) - 1.0) * (math.log(102.0 / 100.0) ** 2)
    assert gk[0] == pytest.approx(expected_0, rel=1e-10)
    assert gk[1] == pytest.approx(1e-10)
    assert gk[2] == pytest.approx(0.03 ** 2)


def test_gjr_garch_fit_stability_and_leverage():
    rng = np.random.default_rng(123)
    n = 1500
    omega, alpha, gamma, beta = 2e-6, 0.04, 0.12, 0.85
    r = np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    h[0] = omega / (1.0 - (alpha + 0.5 * gamma + beta))
    z = rng.standard_normal(n)
    r[0] = math.sqrt(h[0]) * z[0]
    for t in range(1, n):
        neg = 1.0 if r[t - 1] < 0.0 else 0.0
        h[t] = omega + (alpha + gamma * neg) * (r[t - 1] ** 2) + beta * h[t - 1]
        r[t] = math.sqrt(h[t]) * z[t]

    res = forecast.fit_gjr_garch(r)
    assert res.omega > 1e-10
    assert res.alpha >= 0.0
    assert res.gamma > 0.0
    assert res.beta >= 0.0
    assert res.persistence < 0.999
    assert 2.1 <= res.student_t_df <= 100.0


def test_hamilton_hmm_strict_point_in_time_invariance(con):
    rng = np.random.default_rng(7)
    n_is = 450
    n_oos = 100
    r_calm = rng.normal(0.0005, 0.006, size=n_is)
    r_stress = rng.normal(-0.002, 0.025, size=n_oos)
    r_full = np.concatenate([r_calm, r_stress])

    dates = _sessions(n_is + n_oos, date(2021, 1, 1))
    split_d = dates[n_is - 1]

    # Direct filter invariance
    params = forecast.fit_hmm_2state(r_full[:n_is])
    f_part = forecast.filter_hmm_2state(r_full[: n_is + 50], params)
    f_full = forecast.filter_hmm_2state(r_full, params)
    assert np.allclose(f_part[:, 1], f_full[: n_is + 50, 1], atol=0.0)

    # End-to-end DB invariance when appending 50 future bars
    closes = 10000.0 * np.exp(np.cumsum(np.insert(r_full, 0, 0.0)))
    for d, c in zip(dates[: n_is + 50], closes[: n_is + 50]):
        _bar(con, "NSE_IDX:NIFTY_50", d, float(c))
    returns.build(con)
    forecast.build(con, split_date=split_d)
    p_before = [
        row[0]
        for row in con.execute("SELECT p_stressed FROM hmm_regime_daily ORDER BY obs_date").fetchall()
    ]

    for d, c in zip(dates[n_is + 50 :], closes[n_is + 50 :]):
        _bar(con, "NSE_IDX:NIFTY_50", d, float(c))
    returns.build(con)
    forecast.build(con, split_date=split_d)
    p_after = [
        row[0]
        for row in con.execute("SELECT p_stressed FROM hmm_regime_daily ORDER BY obs_date").fetchall()
    ]
    assert len(p_after) == len(p_before) + 50
    assert np.allclose(p_before, p_after[: len(p_before)], atol=1e-12)


def test_absorption_ratio_boundary_values():
    rng = np.random.default_rng(99)
    n_sec, t_len = 8, 250

    # Identical sectors -> top-1 PC captures 100% of variance
    base = rng.normal(0.0, 0.01, size=t_len)
    identical = np.tile(base, (n_sec, 1))
    assert forecast.absorption_ratio(identical, k=1) == pytest.approx(1.0, abs=1e-12)

    # Independent sectors -> top-k PCs capture ~ k / N (with large T)
    indep = rng.normal(0.0, 0.01, size=(n_sec, 5000))
    ar1 = forecast.absorption_ratio(indep, k=1)
    ar3 = forecast.absorption_ratio(indep, k=3)
    assert ar1 == pytest.approx(1.0 / n_sec, abs=0.05)
    assert ar3 == pytest.approx(3.0 / n_sec, abs=0.08)


def test_fhs_cones_reproducibility_and_end_to_end_build(con):
    # Empty DB should create all 6 tables with 0 rows and no errors
    res_empty = forecast.build(con)
    assert all(v == 0 for v in res_empty.values())
    for tbl in (
        "drift_diagnostics",
        "vol_forecasts",
        "hmm_regime_daily",
        "hmm_regime_params",
        "systemic_sentiment_daily",
        "probabilistic_cones",
    ):
        assert con.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0] == 0

    # Populate synthetic multi-index + VIX + 6 sector indices over 550 sessions
    rng = np.random.default_rng(2026)
    n_days = 550
    days = _sessions(n_days, date(2021, 6, 1))
    split_d = days[449]

    nifty_rets = rng.normal(0.0005, 0.011, size=n_days)
    nifty_closes = 18000.0 * np.exp(np.cumsum(nifty_rets))
    for d, c in zip(days, nifty_closes):
        spread = abs(float(rng.normal(0.0, 0.005))) * float(c)
        con.execute(
            "INSERT INTO price_bars VALUES (?,?,?,?,?,?,0,0,'nse_index_close','daily',NULL,TIMESTAMP '2026-11-12 12:00:00','validated','f','t')",
            ["NSE_IDX:NIFTY_50", d, float(c) * 0.999, float(c) + spread, float(c) - spread, float(c)],
        )
        _bar(con, "NSE_IDX:INDIA_VIX", d, 14.0 + 3.0 * float(rng.random()))

    sectors = [
        "NSE_IDX:NIFTY_BANK",
        "NSE_IDX:NIFTY_IT",
        "NSE_IDX:NIFTY_PHARMA",
        "NSE_IDX:NIFTY_FMCG",
        "NSE_IDX:NIFTY_AUTO",
        "NSE_IDX:NIFTY_METAL",
    ]
    for idx_s, sec in enumerate(sectors):
        sec_rets = 0.6 * nifty_rets + rng.normal(0.0002, 0.008, size=n_days)
        sec_closes = (10000.0 + 500.0 * idx_s) * np.exp(np.cumsum(sec_rets))
        for d, c in zip(days, sec_closes):
            _bar(con, sec, d, float(c))

    returns.build(con)
    summary = forecast.build(con, split_date=split_d)

    assert summary["drift_diagnostics"] >= 7
    assert summary["vol_forecasts"] >= 7
    assert summary["hmm_regime_daily"] == n_days - 1
    assert summary["hmm_regime_params"] == 2
    assert summary["systemic_sentiment_daily"] > 100
    assert summary["probabilistic_cones"] >= 15

    # Verify quantile ordering and Nifty 50 OOS calibration
    cones = con.execute("""
        SELECT horizon_sessions, p05, p10, p25, p50, p75, p90, p95, oos_n_periods
        FROM probabilistic_cones
        WHERE instrument_id = 'NSE_IDX:NIFTY_50'
        ORDER BY horizon_sessions
    """).fetchall()
    assert [row[0] for row in cones] == [5, 21, 63]
    for _, p05, p10, p25, p50, p75, p90, p95, oos_n in cones:
        assert p05 <= p10 <= p25 <= p50 <= p75 <= p90 <= p95
        assert oos_n is not None and oos_n >= 1

    # Reproducibility check
    cones_first = con.execute(
        "SELECT instrument_id, horizon_sessions, p50 FROM probabilistic_cones ORDER BY 1, 2"
    ).fetchall()
    forecast.build(con, split_date=split_d)
    cones_second = con.execute(
        "SELECT instrument_id, horizon_sessions, p50 FROM probabilistic_cones ORDER BY 1, 2"
    ).fetchall()
    assert cones_first == cones_second
