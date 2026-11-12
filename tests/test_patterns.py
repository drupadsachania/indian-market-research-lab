"""Phase 4: statistics (HAC, cluster-robust, BH, bootstrap), sample splitting, verdicts, registry."""
from datetime import date, timedelta

import numpy as np
import pytest
from scipy import stats as sps

from imrl.patterns import engine, families, stats
from imrl.patterns import report as preport
from imrl.patterns.engine import Hypothesis, Sample

CFG = engine.Settings(split=date(2020, 12, 31), short_split=date(2022, 6, 30), alpha=0.05, horizon=21,
                      min_eff=10, reps=200, seed=1)


def _days(n, start=date(2016, 1, 1)):
    out, d = [], start
    while len(out) < n:
        if d.isoweekday() <= 5:
            out.append(d)
        d += timedelta(days=1)
    return out


# ------------------------------------------------------------------------------------------------ statistics
def test_hac_zero_lags_mean_equals_classic_se():
    x = np.array([0.3, -1.2, 0.8, 2.0, -0.4, 0.1, 0.9])
    r = stats.ols(x, np.ones((7, 1)), lags=0)
    assert r.beta[0] == pytest.approx(x.mean())
    assert r.se[0] == pytest.approx(x.std(ddof=1) / np.sqrt(7))


def test_newey_west_matches_hand_computation():
    x = np.array([1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 0.0, 1.5])
    n, L = len(x), 2
    e = x - x.mean()
    gam = [np.sum(e[l:] * e[:n - l]) for l in range(L + 1)]
    s = gam[0] + 2 * sum((1 - l / (L + 1)) * gam[l] for l in range(1, L + 1))
    se = np.sqrt(n / (n - 1) * s / n ** 2)
    assert stats.ols(x, np.ones((n, 1)), lags=L).se[0] == pytest.approx(se)


def test_ols_coefficients_and_cluster_singletons_equal_hc():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = 1.5 + 0.7 * x + rng.normal(size=200)
    X = np.column_stack([np.ones(200), x])
    r = stats.ols(y, X, lags=0)
    assert r.beta == pytest.approx(np.polyfit(x, y, 1)[::-1])
    rc = stats.ols(y, X, clusters=np.arange(200))          # every observation its own cluster: CR1 = HC1
    assert rc.se == pytest.approx(r.se)


def test_hac_widens_se_for_overlapping_sums():
    rng = np.random.default_rng(5)
    e = rng.normal(size=3000)
    y = np.convolve(e, np.ones(21), "valid")                 # overlapping 21-period sums
    X = np.ones((len(y), 1))
    assert stats.ols(y, X, lags=21).se[0] / stats.ols(y, X, lags=0).se[0] > 3


def test_bh_qvalues_known_example_and_scipy():
    p = [0.01, 0.04, 0.03, 0.005]
    assert stats.bh_qvalues(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    rnd = np.random.default_rng(2).uniform(size=40) ** 2
    assert stats.bh_qvalues(rnd) == pytest.approx(sps.false_discovery_control(rnd, method="bh"))
    assert np.isnan(stats.bh_qvalues([0.01, np.nan])[1])


def test_bootstrap_is_reproducible_and_covers_the_effect():
    rng = np.random.default_rng(3)
    d = (rng.uniform(size=600) < 0.3).astype(float)
    y = 0.5 * d + rng.normal(size=600)
    X = np.column_stack([np.ones(600), d])
    a = stats.block_bootstrap(y, X, 1, block=10, reps=300, seed=7)
    assert a == stats.block_bootstrap(y, X, 1, block=10, reps=300, seed=7)
    assert a[0] < 0.5 < a[1] and a[0] > 0


# ------------------------------------------------------------------------------------------------ engine
def _hyp(id_="h1", family="f", short=False):
    return Hypothesis(id_, family, "title", "definition", "effect", ["alt"], ["limit"], short_history=short)


def _sample(effect_is, effect_oos, n=2000, h=1, seed=0):
    rng = np.random.default_rng(seed)
    days = _days(n)
    d = (rng.uniform(size=n) < 0.4).astype(float)
    eff = np.array([effect_is if x <= CFG.split else effect_oos for x in days])
    y = eff * d + rng.normal(0, 0.01, n)
    known = [days[min(i + h, n - 1)] for i in range(n)] if h > 1 else days
    return Sample(days, known, y, d, horizon=h)


def test_split_has_no_leakage_across_the_split_date():
    s = _sample(0.01, 0.01, h=21)
    est = engine.evaluate(_hyp(), s, CFG)
    ins, oos = est[0], est[1]
    assert ins.end <= CFG.split and oos.start > CFG.split
    last_is = max(i for i, t in enumerate(s.t_obs) if t <= ins.end)
    assert s.t_known[last_is] <= CFG.split                   # its 21-session outcome ended before the split
    assert ins.n + oos.n < len(s.y)                          # the straddling observations are dropped


def _run_one(con, s, id_="h1"):
    rid = engine.run(con, CFG, [(_hyp(id_), s)], s.t_obs[-1])
    return con.execute("SELECT status FROM pattern_verdicts WHERE run_id = ?", [rid]).fetchone()[0], rid


def test_verdicts_for_planted_effects(con):
    assert _run_one(con, _sample(0.005, 0.005, seed=1), "a")[0] == "validated_oos"
    assert _run_one(con, _sample(0.005, -0.005, seed=2), "b")[0] == "failed_oos"
    assert _run_one(con, _sample(0.0, 0.0, seed=3), "c")[0] == "not_significant"
    tiny = _sample(0.005, 0.005, seed=4)
    tiny.d[:] = 0
    tiny.d[:5] = 1                                           # 5 observations in the condition group
    assert _run_one(con, tiny, "d")[0] == "insufficient_data"


def test_bh_is_applied_within_family(con):
    items = [(_hyp(f"x{k}"), _sample(0.0, 0.0, seed=10 + k)) for k in range(5)]
    rid = engine.run(con, CFG, items, None)
    rows = con.execute("""SELECT p_value, q_value FROM pattern_results WHERE run_id = ? AND sample = 'in_sample'
                          ORDER BY hypothesis_id""", [rid]).fetchall()
    assert [q for _, q in rows] == pytest.approx(list(stats.bh_qvalues([p for p, _ in rows])))


def test_registry_refuses_a_silently_changed_definition(con):
    engine.register(con, [_hyp("r1")])
    engine.register(con, [_hyp("r1")])                       # same spec: fine, no duplicate
    assert con.execute("SELECT count(*) FROM pattern_hypotheses").fetchone()[0] == 1
    changed = _hyp("r1")
    changed.definition = "something else"
    with pytest.raises(ValueError, match="new id"):
        engine.register(con, [changed])


def test_report_has_every_required_field(settings, con):
    gap = Hypothesis("g1", "unavailable", "Crude vs sectors", "n/a", "-", [], [], data_status="unavailable",
                     needs="crude prices")
    rid = engine.run(con, CFG, [(_hyp("h1", "calendar"), _sample(0.005, 0.005, seed=1)), (gap, None)], date(2023, 8, 1))
    text = preport.write(settings, con, rid).read_text(encoding="utf-8")
    for field in ("**Description:**", "**Sample and period:**", "**Statistical evidence:**", "**Limitations:**",
                  "**Alternative explanations:**", "**Out-of-sample status:**", "Not testable yet", "crude prices"):
        assert field in text


# ------------------------------------------------------------------------------------------------ helpers
def test_forward_needs_a_complete_path_and_starts_next_session():
    cal = _days(10)
    rets = {d: 0.01 for d in cal}
    del rets[cal[5]]
    f = families.forward(rets, cal, 3)
    assert f[cal[0]][0] == pytest.approx(0.03) and f[cal[0]][2] == cal[3]   # sessions 1..3, not 0
    assert cal[2] not in f and cal[4] not in f                              # their paths include the gap


def test_weekly_groups_by_iso_week():
    w = families.weekly({date(2026, 11, 9): 0.01, date(2026, 11, 13): 0.02, date(2026, 11, 16): -0.01})
    assert w[date(2026, 11, 9)] == (pytest.approx(0.03), 2) and w[date(2026, 11, 16)] == (pytest.approx(-0.01), 1)
