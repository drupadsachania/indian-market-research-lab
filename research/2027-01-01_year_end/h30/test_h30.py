"""pytest -q test_h30.py   (tests on the real panel use the development cache only)"""
import json
import math
from datetime import date

import h30_core as k
import numpy as np
import pytest


def synth(T=900, N=150, drift=0.0, seed=0):
    """Weekday panel; `drift` is the cross-sectional sd of a persistent daily drift (planted momentum)."""
    g = np.random.default_rng(seed)
    days = np.arange(np.datetime64("2016-01-01"), np.datetime64("2024-01-01"))
    days = days[((days.astype(int) + 3) % 7) < 5][:T]
    b = g.normal(0, 0.01, T)
    r = g.normal(0, 0.02, (T, N)) + b[:, None] * g.uniform(0.5, 1.5, N) + drift * g.normal(0, 1, N)
    r[0] = np.nan
    c = 200 * np.exp(np.cumsum(np.nan_to_num(r), 0) * 0.2)          # raw close stays above Rs 20
    o = c * np.exp(g.normal(0, 0.005, (T, N)))
    h, l = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
    v = np.exp(g.normal(19.5, 0.3, (T, N)))
    z = np.zeros((T, N), bool)
    return k.Panel(days, np.array([f"S{i}" for i in range(N)]), r, o, h, l, c, v, np.ceil(v / 5e4), b, z, z.copy())


def real():
    if not (k.CACHE / f"panel_{k.DEV_CUTOFF}.npz").exists():
        pytest.skip("no development cache")
    return k.load_panel()


def noisy_future(p, t, seed=1):
    g = np.random.default_rng(seed)
    d = {f: getattr(p, f).copy() for f in k.Panel.FIELDS}
    for f in ("r", "o", "h", "l", "c", "v", "n"):
        d[f][t + 1:] = np.exp(g.normal(0, 1, d[f][t + 1:].shape))
    d["bench"][t + 1:] = g.normal(0, 1, len(d["bench"]) - t - 1)
    return k.Panel(**d)


@pytest.mark.parametrize("make", [synth, real])
def test_inputs_use_nothing_after_t(make):
    p = make()
    for t in (len(p.dates) // 3, len(p.dates) - 40):
        u, X = k.inputs(p, t)
        assert len(u) > 50 and np.isfinite(X).all() and np.abs(X).max() <= 0.5
        for q in (p.truncated(t), noisy_future(p, t)):
            u2, X2 = k.inputs(q, t)
            assert np.array_equal(u, u2) and np.array_equal(X, X2)


@pytest.mark.parametrize("make", [synth, real])
def test_training_outcomes_end_before_refit(make):
    p = make()
    D = k.build_data(p)
    assert D.refits
    for r in D.refits:
        use, tr, va = k.split(D.s, r)
        assert p.dates[D.s[use].max() + k.H_TGT] < p.dates[r]
        assert D.s[tr].max() + k.H_TGT < D.s[va].min()
        assert not (tr & va).any()
        assert int(p.dates[r].astype("datetime64[M]").astype(int) % 12) in (0, 6)
    for f, g in D.form:
        assert max(r for r in D.refits if r <= f) <= f and g + k.LAG < len(p.dates)


def test_fit_ignores_prices_from_refit_date_on():
    p = synth(T=700, N=80, drift=0.001)
    D = k.build_data(p)
    r = D.refits[0]
    D2 = k.build_data(noisy_future(p, r - 1))                     # everything from the refit session on is noise
    use, tr, va = k.split(D.s, r)
    use2, tr2, va2 = k.split(D2.s, r)
    a, b = k.fit_ridge(D.X, D.y, tr, va, use), k.fit_ridge(D2.X, D2.y, tr2, va2, use2)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]


def test_ridge_recovers_known_weights():
    g = np.random.default_rng(0)
    X, w = g.uniform(-0.5, 0.5, (20000, 20)), g.normal(0, 0.3, 20)
    y = X @ w + 0.1 + g.normal(0, 0.05, 20000)
    got, b = k.ridge_fit(X, y, 1.0)
    assert np.abs(got - w).max() < 0.01 and abs(b - 0.1) < 0.005


def test_trees_find_an_interaction_that_ridge_misses():
    g = np.random.default_rng(0)
    X = g.uniform(-0.5, 0.5, (24000, 20))
    f = 0.5 * np.sign(X[:, 3]) * np.sign(X[:, 7])
    y = f + g.normal(0, 0.5, len(f))
    tr = slice(0, 20000)
    w, b = k.ridge_fit(X[tr], y[tr], 10.0)
    m = k.boost(X[tr], y[tr], 200, np.random.default_rng(1))
    pt, pr = k.boost_predict(m, X[20000:]), X[20000:] @ w + b
    assert abs(np.corrcoef(pr, f[20000:])[0, 1]) < 0.1
    assert np.corrcoef(pt, f[20000:])[0, 1] > 0.9
    imp = np.zeros(20)
    for t in m[1]:
        np.add.at(imp, t[0], t[3])
    assert set(np.argsort(imp)[-2:]) == {3, 7}


def test_tree_matches_brute_force_split_and_leaf_rule():
    g = np.random.default_rng(3)
    X = g.uniform(-0.5, 0.5, (3000, 4))
    y = np.where(X[:, 2] > 0.1, 1.0, 0.0) + 0.3 * X[:, 0] + g.normal(0, 0.1, 3000)
    B = k.codes(X).T
    gr = y.mean() - y
    feat, thr, leaf, gain = k.grow_tree(B, gr, np.arange(3000), np.arange(4))
    best = (-1, None, None)
    for j in range(4):
        for s in range(63):
            L = B[j] <= s
            if min(L.sum(), (~L).sum()) < k.MIN_LEAF:
                continue
            sc = gr[L].sum() ** 2 / (L.sum() + 10) + gr[~L].sum() ** 2 / ((~L).sum() + 10) - gr.sum() ** 2 / 3010
            best = max(best, (sc, j, s))
    assert (feat[0], thr[0]) == best[1:] and math.isclose(gain[0], best[0], rel_tol=1e-9)
    pred = k.tree_predict(B, (feat, thr, leaf, gain))
    for v in np.unique(pred):
        m = pred == v
        assert m.sum() >= k.MIN_LEAF and math.isclose(v, -gr[m].sum() / (m.sum() + 10), rel_tol=1e-9)


def _walk(p, D, which, y=None):
    sc = {}
    for r in D.refits:
        sc.update(k.fit_refit(D, r, (which,), y)["scores"][which])
    return k.backtest(p, D.form, {t: D.FX[t][0] for t, _ in D.form}, sc, k.cost_cfg())


@pytest.mark.parametrize("which", ["A", "B"])
def test_planted_signal_is_found(which):
    p = synth(T=1000, N=250, drift=0.0015)
    if which == "B":
        k_trees, k.MAX_TREES = k.MAX_TREES, 60
    b = _walk(p, k.build_data(p), which)
    if which == "B":
        k.MAX_TREES = k_trees
    assert k.nw(b["net_ex"])[2] > 3 and b["ic"].mean() > 0.1


def test_shuffled_targets_give_nothing_on_real_inputs():
    """Ridge, 30 within-date shuffles of the real training targets: mean IC and mean gross excess are about zero."""
    p = real()
    D = k.build_data(p)
    g = np.random.default_rng(0)
    ic, gross, net = [], [], []
    for _ in range(30):
        y = D.y.copy()
        for s in np.unique(D.s):
            m = np.flatnonzero(D.s == s)
            y[m] = y[g.permutation(m)]
        b = _walk(p, D, "A", y)
        ic.append(b["ic"].mean()); gross.append(b["gross_ex"].mean()); net.append(b["net_ex"].mean())
    ic, gross = np.array(ic), np.array(gross)
    print(f"\nshuffled: IC {ic.mean():+.4f} (sd {ic.std(ddof=1):.4f}), gross {gross.mean():+.4%} (sd {gross.std(ddof=1):.4%}), net {np.mean(net):+.4%}")
    assert abs(ic.mean()) < 3 * ic.std(ddof=1) / 30 ** .5 + 0.003
    assert abs(gross.mean()) < 3 * gross.std(ddof=1) / 30 ** .5 + 0.0005


def test_costs_and_turnover_by_hand(monkeypatch):
    c = k.cost_cfg()
    fee = (0.0003 + 0.0000325 + 0.000001) * 1.18
    buy, sell = k.side_rates(c, np.array([0.02]), np.array([5e7]))      # impact 0.5 x 0.02 x sqrt(0.01) = 0.001
    assert math.isclose(buy[0], 0.001 + 0.00015 + fee + 0.0005 + 0.001) and math.isclose(sell[0], 0.001 + fee + 0.0005 + 0.001)
    # A, B held at 50/50, A +10%, B -10% -> 55/45. New basket B, C at 50/50: sell A 0.55, buy B 0.05, buy C 0.50
    cost, to = k.trade_cost({0: .55, 1: .45}, {1: .5, 2: .5}, dict.fromkeys(range(3), buy[0]), dict.fromkeys(range(3), sell[0]))
    assert math.isclose(to, 0.55) and math.isclose(cost, 0.55 * sell[0] + 0.55 * buy[0]) and math.isclose(cost, 0.00326538, rel_tol=1e-5)
    # the same through the whole backtest
    T = 140
    z = np.zeros((T, 3))
    r = z.copy()
    r[100] = np.log([1.1, 0.9, 1.0])
    px = np.full((T, 3), 100.0)
    days = np.datetime64("2020-01-01") + np.arange(T)
    p = k.Panel(days, np.array(list("ABC")), r, px, px * 1.01, px * 0.99, px, z + 5e7, z + 100, z[:, 0], z > 0, z > 0)
    monkeypatch.setattr(k, "top_quintile", lambda s: s > 0)
    u = np.arange(3)
    form = [(90, 110), (110, 130)]
    b = k.backtest(p, form, {90: u, 110: u}, {90: np.array([1., 2, 0]), 110: np.array([0., 1, 2])}, c)
    sd = lambda x: math.sqrt((x - x / 60) ** 2 / 59 + 59 * (x / 60) ** 2 / 59)
    flat = {"b": 0.00115 + fee + 0.0005, "s": 0.001 + fee + 0.0005}
    ia, ib = 0.5 * sd(math.log(1.1)) * 0.1, 0.5 * sd(-math.log(0.9)) * 0.1
    assert math.isclose(b["cost"][0], flat["b"], rel_tol=1e-9)
    want = .55 * (flat["s"] + ia) + .05 * (flat["b"] + ib) + .5 * flat["b"] + .5 * (flat["s"] + ib) + .5 * flat["s"]   # + final sale
    assert math.isclose(b["cost"][1], want, rel_tol=1e-9)
    assert np.allclose(b["gross"], [0, 0], atol=1e-12) and np.allclose(b["uni"], 0, atol=1e-12) and math.isclose(b["to"][1], 0.55)


def test_locked_and_untraded_names_are_not_bought():
    p = synth(T=120, N=6)
    p.h[101, 0] = p.l[101, 0]; p.c[101, 1] = np.nan; p.h[101, 2] = p.l[101, 2] * 1.0004
    assert k.holdings(p, 100, np.arange(6), set()).tolist() == [3, 4, 5]
    assert k.holdings(p, 100, np.arange(6), {0, 1}).tolist() == [0, 3, 4, 5]


def test_weekend_return_is_chained_into_next_weekday():
    ret = np.array([[.01, .01], [.02, np.nan], [.03, .03], [np.nan, .04]])        # Fri, Sun, Tue, Wed
    wk = np.array([True, False, True, True])
    no = np.zeros((4, 2), bool)
    r, b, _, _ = k.weekday_chain(ret, np.array([.1, .2, .3, .4]), no, no, wk)
    assert np.allclose(r, [[.01, .01], [.05, .03], [np.nan, .04]], equal_nan=True) and np.allclose(b, [.1, .5, .4])


def test_absent_session_is_bridged_close_to_close():
    days = np.array(["2024-01-19", "2024-01-22", "2024-01-23"], "datetime64[D]")            # 20 Jan is absent
    close = np.array([[100., 100, 100, np.nan], [110, 55, 110, 50], [110, 55, 110, 50]])
    ret = np.array([[0, 0, 0, np.nan], [.01, .02, .03, .04], [0, 0, 0, 0.]])
    skip = np.zeros((3, 4), bool); skip[1, 2] = True                                       # name 2: corporate action that day
    out = k.bridge_absent(ret, close, skip, days, [date(2024, 1, 20)])
    assert np.allclose(ret[1], [np.log(1.1), .02, .03, .04]) and out == {"2024-01-20": [1, 2]}     # name 1 halved: left alone
    assert all(d > k.DEV_CUTOFF for d in k.ABSENT_SESSIONS)


def test_newey_west_by_hand():
    x = np.array([1., 2, 4, 3, 5])
    e = x - 3
    s = e @ e + 2 * (.75 * e[1:] @ e[:-1] + .5 * e[2:] @ e[:-2] + .25 * e[3:] @ e[:-3])
    assert math.isclose(k.nw(x)[1], math.sqrt(5 / 4 * s) / 5)


def test_holdout_guard(tmp_path):
    after = date(2022, 1, 3)
    with pytest.raises(k.HoldoutSealed):
        k.load_panel(after)
    with pytest.raises(k.HoldoutSealed):                                # a fresh ledger with no opening entry
        k.check_open(after, True, "A", tmp_path / "none.jsonl")
    L = tmp_path / "l.jsonl"
    L.write_text(json.dumps({"event": "holdout_open", "hypothesis": "H30", "variant": "B"}) + "\n")
    with pytest.raises(k.HoldoutSealed):
        k.check_open(after, True, "A", L)
    with pytest.raises(k.HoldoutSealed):
        k.check_open(after, False, "B", L)
    k.check_open(after, True, "B", L)


def test_development_panel_ends_at_cutoff():
    p = real()
    assert p.dates.max() <= np.datetime64("2021-12-31") and (((p.dates.astype(int) + 3) % 7) < 5).all()
