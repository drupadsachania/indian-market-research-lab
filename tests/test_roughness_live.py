"""Live roughness forecasts: next-session flags, holidays, the 09:15 rule, append-only writes (audit of 1 Jan 2027)."""
from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from imrl.roughness import calendar as cal
from imrl.roughness import capture
from imrl.roughness import features as F
from imrl.roughness import score as S

sys.path.insert(0, str(Path(__file__).parent))
from test_roughness import _seed_synthetic_roughness_db  # noqa: E402

CAL = {"nse_equity": [date(2026, 12, 25), date(2027, 1, 26)], "covered_years": [2024, 2026, 2027],
       "special_sessions": [{"date": date(2027, 10, 29), "event": "Muhurat"}]}


def _settings(settings, monkeypatch):
    """Small walk-forward settings for the 100-session synthetic database."""
    cfg = {"model_version": "roughness-v1.1", "universe": {"min_median_turnover_inr": 5e7},
           "walkforward": {"refit_every_sessions": 20}, "error_pools": {"min_scored_sessions": 10}}
    monkeypatch.setattr(S, "load_yaml", lambda p: CAL if "holidays" in str(p) else cfg)
    return settings


def _evening(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, 14, 30)   # 20:00 IST, naive UTC


def test_next_session_skips_holidays_and_weekends():
    assert cal.next_trading_session(date(2026, 12, 24), CAL) == date(2026, 12, 28)   # Christmas, then a weekend
    assert cal.next_trading_session(date(2027, 1, 25), CAL) == date(2027, 1, 27)     # Republic Day
    assert cal.next_trading_session(date(2027, 10, 28), CAL) == date(2027, 10, 29)   # weekday Muhurat is a session
    with pytest.raises(ValueError, match="2028"):
        cal.next_trading_session(date(2027, 12, 31), CAL)


def test_truncated_build_equals_full_build_for_every_flag(con):
    """The bug: on the last loaded session no meeting could ever be 'next session'."""
    sessions, _ = _seed_synthetic_roughness_db(con, n_sessions=85)
    t, nxt = sessions[66], sessions[67]                      # the seeded results meeting is on sessions[67]
    full = F.build_panel(con)
    cut = F.build_panel(con, max_data_date=t, next_session=nxt)
    a, b = full["session_date"] == t, cut["session_date"] == t
    assert full["results_next"][a].tolist() == [1.0]
    for col in F.R1_COLS + F.R2_BASE_COLS + F.R3_FLAG_COLS:
        assert np.allclose(full[col][a], cut[col][b], equal_nan=True), col
    assert not cut["target_valid"][b].any()                  # knowing the date of t+1 must not reveal its outcome
    with pytest.raises(ValueError):
        F.build_panel(con, max_data_date=t, next_session=t)


def test_live_forecast_flags_results_due_next_session(con, settings, monkeypatch):
    sessions, iid = _seed_synthetic_roughness_db(con, n_sessions=100)
    t, nxt = sessions[-1], sessions[-1] + timedelta(days=1)
    while nxt.isoweekday() > 5:
        nxt += timedelta(days=1)
    con.execute("INSERT INTO board_meetings VALUES (?, 'TCS', ?, 'h9', ?, 'Financial Results', TRUE, 'rf', '1')",
                [sessions[-5], nxt, iid])
    seen = {}
    real = F.build_panel
    monkeypatch.setattr(S.F, "build_panel", lambda *a, **k: seen.setdefault("p", real(*a, **k)))
    res = S.write_promoted_forecasts(_settings(settings, monkeypatch), con, now=_evening(t))
    p = seen["p"]
    assert p["results_next"][p["session_date"] == t].tolist() == [1.0]
    assert res["session_date"] == str(nxt) and res["layers"] == {"R0": 1, "R1": 1, "R2": 1}


def test_late_or_stale_forecasts_are_refused(con, settings, monkeypatch):
    sessions, _ = _seed_synthetic_roughness_db(con, n_sessions=100)
    s = _settings(settings, monkeypatch)
    with pytest.raises(S.ForecastRefused, match="09:15"):
        S.write_promoted_forecasts(s, con, now=_evening(sessions[-1] + timedelta(days=7)))
    clock = iter([_evening(sessions[-1]), _evening(sessions[-1] + timedelta(days=7))])   # starts in time, finishes late
    with monkeypatch.context() as m:
        m.setattr(S, "utc_now", lambda: next(clock))
        with pytest.raises(S.ForecastRefused, match="09:15"):
            S.write_promoted_forecasts(s, con)
    with pytest.raises(S.ForecastRefused, match="not a loaded session"):
        S.write_promoted_forecasts(s, con, as_of_date=date(2024, 1, 6), now=_evening(date(2024, 1, 6)))
    con.execute("DELETE FROM price_bars WHERE instrument_id LIKE 'NSE:EQ:%' AND obs_date = ?", [sessions[-1]])
    with pytest.raises(S.ForecastRefused, match="no eligible stocks"):   # index file loaded, bhavcopy not
        S.write_promoted_forecasts(s, con, now=_evening(sessions[-1]))
    assert con.execute("SELECT count(*) FROM roughness_forecasts").fetchone()[0] == 0


def test_missing_sessions_and_short_sessions_are_refused(con, settings, monkeypatch):
    sessions, _ = _seed_synthetic_roughness_db(con, n_sessions=100)
    s, t = _settings(settings, monkeypatch), sessions[-1]
    nxt = cal.next_trading_session(t, CAL)
    monkeypatch.setitem(CAL, "special_sessions", [{"date": nxt, "event": "Muhurat"}])
    with pytest.raises(S.ForecastRefused, match="short special session"):
        S.write_promoted_forecasts(s, con, now=_evening(t))
    monkeypatch.setitem(CAL, "special_sessions", [])
    con.execute("DELETE FROM price_bars WHERE obs_date IN (?, ?)", [sessions[-4], sessions[-3]])
    with pytest.raises(S.ForecastRefused, match=f"missing from the database: {sessions[-4]}, {sessions[-3]}"):
        S.write_promoted_forecasts(s, con, now=_evening(t))
    assert cal.missing_sessions([date(2026, 12, 24), date(2027, 1, 1)], CAL) == [date(2026, 12, d) for d in (28, 29, 30, 31)]


def test_real_holiday_file_matches_the_year(settings):
    hol = S.load_yaml(settings.config_dir / "market_holidays.yaml")
    days = [date.fromisoformat(str(d)) for d in hol["nse_equity"]]
    assert all(d.isoweekday() <= 5 for d in days) and len(set(days)) == len(days)
    assert [sum(d.year == y for d in days) for y in (2026, 2027)] == [16, 9]   # the tenth 2027 date is the Muhurat day
    assert cal.next_trading_session(date(2026, 12, 24), hol) == date(2026, 12, 28)


def test_rerun_appends_and_dashboard_ignores_late_sets(con, settings, monkeypatch):
    from imrl import console
    sessions, iid = _seed_synthetic_roughness_db(con, n_sessions=100)
    s, t = _settings(settings, monkeypatch), _evening(sessions[-1])
    S.write_promoted_forecasts(s, con, now=t)
    S.write_promoted_forecasts(s, con, now=t + timedelta(minutes=5))
    assert con.execute("SELECT count(DISTINCT made_at_utc) FROM roughness_forecasts").fetchone()[0] == 2
    # a set stored after its own session opened (like the 25 Dec 2026 one) is never shown
    con.execute("""INSERT INTO roughness_forecasts SELECT made_at_utc + INTERVAL 30 DAY, session_date, instrument_id, layer,
                   model_version, range_median, times_normal, range_p10, range_p90, p_double, drivers, calendar_state
                   FROM roughness_forecasts WHERE made_at_utc = ?""", [t])
    shown = console.collect(con, [d.isoformat() for d in sessions], {})["roughness"]
    assert shown["made_at_utc"] == str(t + timedelta(minutes=5))


def test_model_is_fixed_between_refits(con, settings, monkeypatch):
    """Two evenings in the same refit block use the same coefficients."""
    sessions, _ = _seed_synthetic_roughness_db(con, n_sessions=100)
    _settings(settings, monkeypatch)
    betas = []
    for k in (-3, -1):
        t = sessions[k]
        panel = F.build_panel(con, max_data_date=t)
        betas.append(S._fit_evening_layer(panel, "R1", t_date=t, refit_every=20)["beta"])
    assert np.array_equal(betas[0], betas[1])


def test_capture_slot_must_finish_before_nine(tmp_path):
    f = tmp_path / "log.jsonl"
    f.write_text('{"ts_ist":"2026-12-28T09:54:20+05:30","slot":"0850","exit_code":0}\n'
                 '{"ts_ist":"2026-12-31T08:50:16+05:30","slot":"0850","exit_code":0}\n', encoding="utf-8")
    assert not capture._morning_0850_ok(f, date(2026, 12, 28))
    assert capture._morning_0850_ok(f, date(2026, 12, 31))
