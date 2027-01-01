"""Tests for Roughness Forecaster v1 (spec v1.1 §8: L1, L2, L6, S1 & overlap deduplication)."""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from imrl.roughness import features as F
from imrl.roughness import ledger
from imrl.roughness import model as M


def _seed_synthetic_roughness_db(con, n_sessions: int = 90) -> tuple[list[date], str]:
    con.execute(
        """CREATE TABLE IF NOT EXISTS returns_daily (
               instrument_id VARCHAR, source_id VARCHAR, obs_date DATE, prev_date DATE,
               method VARCHAR, base_close DOUBLE, ret_simple DOUBLE, ret_log DOUBLE,
               prev_close_adjusted BOOLEAN, quality VARCHAR, method_version VARCHAR, ca_factor DOUBLE
           )"""
    )
    sessions: list[date] = []
    d = date(2024, 1, 1)
    while len(sessions) < n_sessions:
        if d.isoweekday() <= 5:
            sessions.append(d)
        d += timedelta(days=1)

    iid = "NSE:EQ:INE467B01029"
    rng = np.random.default_rng(42)
    px = 3500.0
    mpx = 20000.0
    now_ts = datetime(2024, 6, 1, 12, 0)
    prev_px = px
    prev_mpx = mpx

    for idx, dt in enumerate(sessions):
        mr = float(rng.normal(0.0, 0.008))
        mpx_new = prev_mpx * math.exp(mr)
        m_spread = 0.012 + 0.005 * abs(mr) / 0.01
        con.execute(
            "INSERT INTO price_bars VALUES ('NSE_IDX:NIFTY_50', ?, ?, ?, ?, ?, 1, 1e11, 'nse_index_close', 'daily', NULL, ?, 'validated', 'rf', 'v1')",
            [dt, mpx_new, mpx_new * (1 + m_spread / 2), mpx_new * (1 - m_spread / 2), mpx_new, now_ts],
        )
        con.execute(
            "INSERT INTO price_bars VALUES ('NSE_IDX:NIFTY_500', ?, ?, ?, ?, ?, 1, 1e11, 'nse_index_close', 'daily', NULL, ?, 'validated', 'rf', 'v1')",
            [dt, mpx_new, mpx_new * (1 + m_spread / 2), mpx_new * (1 - m_spread / 2), mpx_new, now_ts],
        )
        con.execute(
            "INSERT INTO returns_daily VALUES ('NSE_IDX:NIFTY_500', 'nse_index_close', ?, ?, 'v1', ?, ?, ?, FALSE, 'validated', 'returns-v2', NULL)",
            [dt, dt, prev_mpx, math.exp(mr) - 1.0, mr],
        )
        prev_mpx = mpx_new

        sr = float(rng.normal(0.0, 0.015))
        px_new = prev_px * math.exp(sr)
        spread = 0.02 + 0.01 * abs(sr) / 0.015
        tv = float(1e8 * math.exp(rng.normal(0.0, 0.3)))
        con.execute(
            "INSERT INTO price_bars VALUES (?, ?, ?, ?, ?, ?, 10000, ?, 'nse_cm_bhavcopy', 'daily', NULL, ?, 'validated', 'rf', 'v1')",
            [iid, dt, px_new, px_new * (1 + spread / 2), px_new * (1 - spread / 2), px_new, tv, now_ts],
        )
        con.execute(
            "INSERT INTO cm_bar_extras VALUES (?, ?, 'nse_cm_bhavcopy', 'TCS', 'EQ', 'INE467B01029', NULL, 1, ?)",
            [iid, dt, prev_px],
        )
        con.execute(
            "INSERT INTO returns_daily VALUES (?, 'nse_cm_bhavcopy', ?, ?, 'v1', ?, ?, ?, FALSE, 'validated', 'returns-v2', NULL)",
            [iid, dt, dt, prev_px, math.exp(sr) - 1.0, sr],
        )
        prev_px = px_new

        con.execute(
            "INSERT INTO pr_file_status VALUES (?, 'bm', ?, 1, 500, 'loaded', 'rf', '1')",
            [dt, datetime.combine(dt, datetime.min.time())],
        )
        con.execute(
            "INSERT INTO pr_file_status VALUES (?, 'an', ?, 1, 5000, 'loaded', 'rf', '1')",
            [dt, datetime.combine(dt, datetime.min.time())],
        )
        if idx == 65:
            # Future results meeting on sessions[67]
            con.execute(
                "INSERT INTO board_meetings VALUES (?, 'TCS', ?, 'h1', ?, 'Financial Results', TRUE, 'rf', '1')",
                [dt, sessions[67], iid],
            )
    return sessions, iid


def test_l1_l2_truncation_and_future_noise_invariance(con):
    sessions, _ = _seed_synthetic_roughness_db(con, n_sessions=85)
    t_cut = sessions[70]

    p_full = F.build_panel(con, max_data_date=t_cut)
    m_full = p_full["session_date"] == t_cut
    assert np.sum(m_full) == 1

    # L2: Corrupt all prices, returns, and meetings AFTER t_cut
    con.execute("UPDATE price_bars SET high = high * 5.0, low = low * 0.2, close = close * 3.0, turnover = 1e12 WHERE obs_date > ?", [t_cut])
    con.execute("UPDATE returns_daily SET ret_log = 0.50 WHERE obs_date > ?", [t_cut])
    con.execute("INSERT INTO board_meetings VALUES (?, 'TCS', ?, 'h_fut', 'NSE:EQ:INE467B01029', 'Financial Results', TRUE, 'rf', '1')", [sessions[72], sessions[74]])

    p_pert = F.build_panel(con, max_data_date=t_cut)
    m_pert = p_pert["session_date"] == t_cut
    for col in F.R1_COLS + ("results_next", "results_today", "results_prev", "log_tv_std"):
        assert np.allclose(p_full[col][m_full], p_pert[col][m_pert], equal_nan=True)

    # L1: Delete all future rows after t_cut and verify identical features
    con.execute("DELETE FROM price_bars WHERE obs_date > ?", [t_cut])
    con.execute("DELETE FROM returns_daily WHERE obs_date > ?", [t_cut])
    con.execute("DELETE FROM board_meetings WHERE file_date > ?", [t_cut])
    p_trunc = F.build_panel(con)
    m_trunc = p_trunc["session_date"] == t_cut
    for col in F.R1_COLS + ("results_next", "results_today", "results_prev"):
        assert np.allclose(p_full[col][m_full], p_trunc[col][m_trunc], equal_nan=True)


def test_l6_error_pools_causal_and_fallback_hierarchy():
    d0 = date(2025, 1, 1)
    dates = np.array([d0 + timedelta(days=i) for i in range(200)], dtype=object)
    y_hat = np.full(200, -3.5)
    l21 = np.full(200, -3.5)
    errs = np.linspace(-0.2, 0.2, 200)
    # Inject extreme future errors after day 150
    errs[151:] = 9.0
    rn = np.zeros(200)
    rt = np.zeros(200)
    rn[10:20] = 1.0  # only 10 results_next rows (< 150 -> falls back to ordinary)

    pools = M.ErrorPools.fit(dates, y_hat, l21, errs, rn, rt, as_of_date=dates[150])
    # Future errors (9.0) must never enter ordinary bins
    assert all(np.max(b) <= 0.2001 for b in pools.ord_bins)

    p10, p90, pdbl, tags = pools.predict(np.array([-3.5, -3.5]), np.array([-3.5, -3.5]), np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert tags[0] == "ordinary" and tags[1] == "ordinary"
    assert np.all(p90 > p10) and np.all((pdbl >= 0.0) & (pdbl <= 1.0))


def test_s1_ledger_hash_lock_and_single_opening(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "config").mkdir()
    (tmp_path / "docs" / "roughness_v1_spec.md").write_text("spec v1.1", encoding="utf-8")
    (tmp_path / "config" / "roughness.yaml").write_text("seed: 42\n", encoding="utf-8")

    # Opening before lock -> refuses
    with pytest.raises(ledger.LedgerError, match="hash-locked"):
        ledger.open_sealed(tmp_path, "step_a", "R1")

    ledger.lock(tmp_path)
    rec = ledger.open_sealed(tmp_path, "step_a", "R1")
    assert rec["event"] == "open"

    # Second opening of same (window, layer) -> refuses
    with pytest.raises(ledger.LedgerError, match="second opening"):
        ledger.open_sealed(tmp_path, "step_a", "R1")

    # Modifying config hash -> refuses another layer
    (tmp_path / "config" / "roughness.yaml").write_text("seed: 99\n", encoding="utf-8")
    with pytest.raises(ledger.LedgerError, match="differs from lock"):
        ledger.open_sealed(tmp_path, "step_a", "R2")


def test_overlap_date_dedup_prevents_duplicate_rows(con):
    sessions, iid = _seed_synthetic_roughness_db(con, n_sessions=65)
    d_dup = sessions[62]
    # Add duplicate legacy source row on d_dup (simulating 2024-07-05)
    con.execute(
        "INSERT INTO price_bars VALUES (?, ?, 3500, 3550, 3450, 3500, 10000, 1e8, 'nse_cm_bhavcopy_legacy', 'daily', NULL, TIMESTAMP '2024-07-05 12:00:00', 'validated', 'rf', 'v1')",
        [iid, d_dup],
    )
    con.execute(
        "INSERT INTO cm_bar_extras VALUES (?, ?, 'nse_cm_bhavcopy_legacy', 'TCS', 'EQ', 'INE467B01029', NULL, 1, 3500.0)",
        [iid, d_dup],
    )
    panel = F.build_panel(con, start_date=d_dup, end_date=d_dup, include_calendar=False)
    assert panel["n"] == 1


def test_evaluate_gates_placebos_and_diagnostics(con):
    from imrl.roughness import evaluate as E
    from imrl.roughness import score as S

    sessions, iid = _seed_synthetic_roughness_db(con, n_sessions=120)
    # Add 2 more liquid stocks so cross-sectional tertiles & session pooling work cleanly
    rng = np.random.default_rng(7)
    now_ts = datetime(2024, 6, 1, 12, 0)
    for extra_sym, extra_iid, tv_scale in [("INFY", "NSE:EQ:INE009A01021", 2e8), ("WIPRO", "NSE:EQ:INE075A01022", 6e7)]:
        px = 1500.0
        for idx, dt in enumerate(sessions):
            sr = float(rng.normal(0.0, 0.015))
            px_new = px * math.exp(sr)
            spread = 0.02 + 0.01 * abs(sr) / 0.015
            con.execute(
                "INSERT INTO price_bars VALUES (?, ?, ?, ?, ?, ?, 10000, ?, 'nse_cm_bhavcopy', 'daily', NULL, ?, 'validated', 'rf', 'v1')",
                [extra_iid, dt, px_new, px_new * (1 + spread / 2), px_new * (1 - spread / 2), px_new, tv_scale, now_ts],
            )
            con.execute(
                "INSERT INTO cm_bar_extras VALUES (?, ?, 'nse_cm_bhavcopy', ?, 'EQ', ?, NULL, 1, ?)",
                [extra_iid, dt, extra_sym, extra_iid.split(":")[-1], px],
            )
            con.execute(
                "INSERT INTO returns_daily VALUES (?, 'nse_cm_bhavcopy', ?, ?, 'v1', ?, ?, ?, FALSE, 'validated', 'returns-v2', NULL)",
                [extra_iid, dt, dt, px, math.exp(sr) - 1.0, sr],
            )
            px = px_new
            if idx % 15 == 5:
                con.execute(
                    "INSERT INTO pr_announcements VALUES (?, ?, ?, ?, 'Routine notice', 'routine_other', TRUE, 'rf', '1')",
                    [dt, extra_sym, f"rh_{extra_sym}_{idx}", extra_iid],
                )

    panel = F.build_panel(con, include_calendar=True)
    wf_r0 = M.run_walkforward(panel, "R0", score_start=sessions[65], score_end=sessions[-2], refit_every=20, min_scored_for_pools=10)
    wf_r1 = M.run_walkforward(panel, "R1", score_start=sessions[65], score_end=sessions[-2], refit_every=20, min_scored_for_pools=10)
    wf_nm = M.run_walkforward(panel, "R1_nomkt", score_start=sessions[65], score_end=sessions[-2], refit_every=20, min_scored_for_pools=10)
    assert wf_nm["y_hat"][wf_nm["score_mask"]].shape[0] > 0

    g0 = E.run_g0_placebos(panel, wf_r1["y_hat"], wf_r1["score_mask"], shift_sessions=30)
    assert "routine" in g0 and "shifted_30" in g0

    g6 = E.g6_slice_check(panel, wf_r1["y_hat"], wf_r0["y_hat"], wf_r1["score_mask"] & wf_r0["score_mask"])
    assert "by_year" in g6 and set(g6["by_turnover_tertile"].keys()) == {"low", "mid", "high"}

    g4e = E.g4e_event_calibration(panel, wf_r1, wf_r1["score_mask"])
    assert "results_next" in g4e and "results_today" in g4e

    diag = E.diagnostics_bundle(panel, wf_r1, wf_r0, wf_r1["score_mask"], wf_r1["locked_score_mask"])
    assert "true_range_overall" in diag and "locked_rows" in diag and "close_up_top10" in diag

    assert S.benjamini_hochberg([0.001, 0.04, 0.5], q=0.10) == [True, True, False]


def test_end_to_end_validation_runner_on_temp_root(con, tmp_path):
    from imrl.config import load_settings
    from imrl.roughness import evaluate as E

    sessions, _ = _seed_synthetic_roughness_db(con, n_sessions=160)
    # Add second stock so daily MSE & tertiles are populated cleanly
    rng = np.random.default_rng(11)
    now_ts = datetime(2024, 6, 1, 12, 0)
    px = 1200.0
    for idx, dt in enumerate(sessions):
        sr = float(rng.normal(0.0, 0.015))
        px_new = px * math.exp(sr)
        spread = 0.02 + 0.01 * abs(sr) / 0.015
        con.execute(
            "INSERT INTO price_bars VALUES ('NSE:EQ:INE009A01021', ?, ?, ?, ?, ?, 10000, 1.5e8, 'nse_cm_bhavcopy', 'daily', NULL, ?, 'validated', 'rf', 'v1')",
            [dt, px_new, px_new * (1 + spread / 2), px_new * (1 - spread / 2), px_new, now_ts],
        )
        con.execute(
            "INSERT INTO cm_bar_extras VALUES ('NSE:EQ:INE009A01021', ?, 'nse_cm_bhavcopy', 'INFY', 'EQ', 'INE009A01021', NULL, 1, ?)",
            [dt, px],
        )
        con.execute(
            "INSERT INTO returns_daily VALUES ('NSE:EQ:INE009A01021', 'nse_cm_bhavcopy', ?, ?, 'v1', ?, ?, ?, FALSE, 'validated', 'returns-v2', NULL)",
            [dt, dt, px, math.exp(sr) - 1.0, sr],
        )
        px = px_new

    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "config").mkdir(exist_ok=True)
    (tmp_path / "storage" / "roughness").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "roughness_v1_spec.md").write_text("synthetic spec", encoding="utf-8")
    (tmp_path / "config" / "roughness.yaml").write_text(
        f"""spec_version: "v1.1"
model_version: "roughness-v1.1"
seed: 42
universe:
  min_median_turnover_inr: 50000000.0
  diagnostic_turnover_inr: 10000000.0
walkforward:
  refit_every_sessions: 20
  newey_west_lags: 5
error_pools:
  min_scored_sessions: 10
windows:
  step_a:
    score_start: "{sessions[65].isoformat()}"
    score_end: "{sessions[100].isoformat()}"
  step_b:
    score_start: "{sessions[65].isoformat()}"
    score_end: "{sessions[115].isoformat()}"
  step_c:
    score_start: "{sessions[116].isoformat()}"
    score_end: "{sessions[-2].isoformat()}"
gates:
  G0:
    placebo_shift_sessions: 10
    placebo_max_abs_pct: 0.03
  G1:
    min_loss_cut: 0.01
    min_t: 2.0
  G2:
    min_event_loss_cut: 0.05
    min_t: 3.0
    other_max_worse: 0.001
  G3:
    min_flag_loss_cut: 0.01
    min_t: 3.0
    other_max_worse: 0.001
  G4:
    slope_min: 0.90
    slope_max: 1.10
    band_cov_min: 0.77
    band_cov_max: 0.83
    p_double_ratio_min: 0.80
    p_double_ratio_max: 1.25
  G4e:
    p_double_ratio_min: 0.80
    p_double_ratio_max: 1.25
  G5:
    min_lift: 2.0
  G6:
    max_worse: 0.01
  G7:
    bh_q: 0.10
""",
        encoding="utf-8",
    )

    settings = load_settings(tmp_path)
    report = E.run_spec_v1_1_validation(settings, con)
    assert (tmp_path / "storage" / "roughness" / "ledger.jsonl").exists()
    assert (tmp_path / "storage" / "roughness" / "v1_validation_report.json").exists()
    assert (tmp_path / "storage" / "roughness" / "v1_validation_report.md").exists()
    assert "promoted_layers" in report and "R0" in report["promoted_layers"]


def test_live_promoted_forecasts_calendar_fallback_and_dashboard(con, tmp_path):
    from imrl import console, dashboard
    from imrl.config import load_settings
    from imrl.roughness import score as S

    sessions, iid = _seed_synthetic_roughness_db(con, n_sessions=100)
    (tmp_path / "config").mkdir(exist_ok=True)
    (tmp_path / "config" / "roughness.yaml").write_text(
        """spec_version: "v1.1"
model_version: "roughness-v1.1"
seed: 42
universe:
  min_median_turnover_inr: 50000000.0
walkforward:
  refit_every_sessions: 20
error_pools:
  min_scored_sessions: 10
""",
        encoding="utf-8",
    )
    (tmp_path / "config" / "market_holidays.yaml").write_text("covered_years: [2024]\nnse_equity: []\n", encoding="utf-8")
    settings = load_settings(tmp_path)
    now = datetime(sessions[-1].year, sessions[-1].month, sessions[-1].day, 14, 30)   # 20:00 IST that evening

    # Known calendar -> writes R0, R1, R2
    res_known = S.write_promoted_forecasts(settings, con, now=now)
    assert set(res_known["layers"].keys()) == {"R0", "R1", "R2"}
    assert res_known["layers"]["R2"] == 1

    # Partial calendar (2 empty bm files in last 17 sessions) -> R2 tagged "some meetings may be missing"
    con.execute("UPDATE pr_file_status SET status = 'empty' WHERE member = 'bm' AND file_date IN (?, ?)", [sessions[-2], sessions[-3]])
    res_part = S.write_promoted_forecasts(settings, con, now=now + timedelta(minutes=1))
    assert res_part["layers"]["R2"] == 1
    row_p = con.execute("SELECT calendar_state, drivers FROM roughness_forecasts WHERE layer = 'R2' ORDER BY made_at_utc DESC LIMIT 1").fetchone()
    assert row_p[0] == "partial" and "some meetings may be missing" in row_p[1]

    # Unknown calendar (5 empty bm files) -> R2 falls back to R1 values + driver note
    con.execute(
        "UPDATE pr_file_status SET status = 'empty' WHERE member = 'bm' AND file_date IN (?, ?, ?)",
        [sessions[-4], sessions[-5], sessions[-6]],
    )
    S.write_promoted_forecasts(settings, con, now=now + timedelta(minutes=2))
    r1_v, r2_v, r2_drv, r2_cs = con.execute(
        """SELECT (SELECT range_median FROM roughness_forecasts WHERE layer='R1' ORDER BY made_at_utc DESC LIMIT 1),
                  range_median, drivers, calendar_state
           FROM roughness_forecasts WHERE layer='R2' ORDER BY made_at_utc DESC LIMIT 1"""
    ).fetchone()
    assert r2_cs == "unknown"
    assert abs(r1_v - r2_v) < 1e-12
    assert "fell back to price layer R1" in r2_drv

    # Console & dashboard integration
    col = console.collect(con, [d.isoformat() for d in sessions], {})
    assert col["roughness"]["layer"] == "R2" and len(col["roughness"]["rows"]) == 1
    html_out = dashboard.build(settings, con)
    assert "Rough means big moves, up or down. Ranges are within the session; an overnight gap comes on top. This is not a buy or sell signal." in html_out
