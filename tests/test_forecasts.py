import os
import stat
from datetime import date, datetime

import pytest

from imrl import forecasts as F

LOCK = datetime(2026, 11, 8, 8, 35)  # 14:05 IST


def _rec(settings, con, now, **over):
    base = dict(locks_before_utc=LOCK, event="muhurat-2026", instrument="Nifty 50", horizon="session",
                reference_date=date(2026, 11, 6), reference_value=100.0, target_date=date(2026, 11, 8),
                direction="up", range_low=-0.006, range_high=0.009, probability=0.77,
                probability_method="Laplace base rate", confidence="low", evidence="e",
                contrary_evidence="c", limitations="l", model_version="t")
    base.update(over)
    return F.record(settings, con, now_utc=now, **base)


def test_forecast_after_lock_is_refused(settings, con):
    with pytest.raises(F.ForecastLocked):
        _rec(settings, con, datetime(2026, 11, 8, 8, 35))
    assert con.execute("SELECT count(*) FROM forecasts").fetchone()[0] == 0


def test_probability_requires_a_method(settings, con):
    with pytest.raises(ValueError, match="method"):
        _rec(settings, con, datetime(2026, 11, 8, 7, 0), probability_method=None)


def test_score_and_tamper_detection(settings, con):
    fid = _rec(settings, con, datetime(2026, 11, 8, 7, 0))
    assert F.verify(settings, con) == []
    out = F.score(con, fid, 100.5)
    assert out["direction_correct"] is True and out["in_range"] is True
    assert abs(out["brier"] - (0.77 - 1) ** 2) < 1e-12
    assert con.execute("SELECT count(*) FROM forecasts").fetchone()[0] == 1  # scoring never edits forecasts
    flat = F.score(con, fid, 100.01)
    assert flat["direction_correct"] is False                               # +0.01% is inside the flat band
    con.execute("UPDATE forecasts SET direction='down' WHERE forecast_id=?", [fid])  # simulate tampering
    assert F.verify(settings, con) == [fid]


def test_json_copy_is_read_only(settings, con):
    fid = _rec(settings, con, datetime(2026, 11, 8, 7, 0))
    p = settings.root / "storage" / "forecasts" / f"{fid}.json"
    assert not os.stat(p).st_mode & stat.S_IWRITE


def test_outperform_needs_benchmark(settings, con):
    fid = _rec(settings, con, datetime(2026, 11, 8, 7, 0), direction="outperform")
    with pytest.raises(ValueError):
        F.score(con, fid, 101.0)
    assert F.score(con, fid, 101.0, benchmark_return=0.005)["direction_correct"] is True
