"""Tests for H31. Everything runs on hand-made or simulated data; no market data is read.

    python -m pytest research/2027-01-01_year_end/h31/test_h31.py -q"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h31 as H  # noqa: E402

ZERO = dict(stt_buy=0.0, stt_sell=0.0, stamp_buy=0.0, exchange_txn=0.0, sebi_fee=0.0, brokerage=0.0, gst_rate=0.0,
            half_spread=0.0, impact_coef=0.0, position_inr=500000)


def days(n, start=date(2020, 1, 1)):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(1)
    return out


def bars_of(r, close=None):
    T, K = r.shape
    c = np.full((T, K), 100.0) if close is None else close
    return {"dates": days(T), "isins": [f"INE{j}" for j in range(K)], "r": r.copy(), "bad": np.zeros((T, K), int), "has_r": np.ones((T, K), bool),
            "high": c * 1.02, "low": c * 0.98, "close": c.copy(), "turnover": np.full((T, K), 1e8), "eq": np.isfinite(c)}


def inputs_of(signals, K, fc, tr=None, cols=None):
    cols = np.arange(K) if cols is None else cols
    return [{"t": t, "cols": cols, "FC": np.asarray(fc, float), "TR": np.asarray(fc if tr is None else tr, float), "EW": np.ones(len(cols)),
             "vol": np.full(K, 0.02), "adv": np.full(K, 1e8)} for t in signals]


# ---------------------------------------------------------------- weights
def test_fill_hand_worked():
    # 1, 2, 7 -> 0.1, 0.2, 0.7. Bound 0.5: the third stops at 0.5 and the other 0.5 is shared 1:2.
    np.testing.assert_allclose(H.fill([1, 2, 7], 1.0, [1, 1, 1]), [0.1, 0.2, 0.7])
    np.testing.assert_allclose(H.fill([1, 2, 7], 1.0, [.5, .5, .5]), [1 / 6, 1 / 3, 0.5])


def test_fill_redistribution_can_cap_a_second_name():
    # 1,1,4,10 over bound 0.4: last 0.625 -> 0.4; rest 0.6 in 1:1:4 = .1,.1,.4 (at the bound, not over it).
    np.testing.assert_allclose(H.fill([1, 1, 4, 10], 1.0, [.4] * 4), [.1, .1, .4, .4])
    w = H.fill([1, 1, 6, 10], 1.0, [.4] * 4)                     # .6 in 1:1:6 gives .45 -> capped too; .2 left in halves
    np.testing.assert_allclose(w, [.1, .1, .4, .4])
    assert H.fill([1, 1], 1.0, [.3, .3]).sum() == pytest.approx(.6)   # bounds can leave cash, never more than asked


def test_cap_is_three_times_equal_weight_in_the_simulator():
    K = 10
    sim = H.simulate(bars_of(np.zeros((4, K))), inputs_of([0], K, [100] + [1] * 9), "FC", ZERO)
    np.testing.assert_allclose(sim["rebal"][0]["w"], [.3] + [.7 / 9] * 9)


# ---------------------------------------------------------------- drift, cost, timing
def test_hand_worked_drift_and_cost():
    cfg = dict(ZERO, stt_buy=0.001, stt_sell=0.002, half_spread=0.0005, impact_coef=0.5)
    r = np.zeros((8, 2))
    r[1] = [9.0, 9.0]                                            # session of the first trade: earned by nobody
    r[2] = [0.10, 0.0]
    inp = inputs_of([0, 5], 2, [1, 1])
    sim = H.simulate(bars_of(r), inp, "FC", cfg)
    imp = 0.5 * 0.02 * np.sqrt(5e5 / 1e8)                        # position exactly Rs 5 lakh: 0.000707
    c0 = 0.001 + 0.0005 + imp
    assert sim["cost"][0] == pytest.approx(c0) and sim["net"][0] == pytest.approx(-c0)
    assert sim["gross"][1] == pytest.approx(0.05)                # 0.5 x 10%
    a = 0.55 / 1.05                                              # drifted weight of the first name, back to 0.5 at session 6
    d = a - 0.5
    sell = d * (0.002 + 0.0005 + imp * np.sqrt(a / 0.5))         # larger of old and new position: old 0.5238
    buy = d * (0.001 + 0.0005 + imp)                             # second name: old 0.4762, new 0.5
    assert sim["cost"][5] == pytest.approx(sell + buy, rel=1e-12)
    assert sim["rebal"][1]["turn"] == pytest.approx(d)
    assert sim["net"][5] == pytest.approx(-(sell + buy))


def test_signal_at_t_trades_at_t_plus_1_close():
    r = np.zeros((4, 2))
    r[2] = [0.02, 0.04]
    sim = H.simulate(bars_of(r), inputs_of([0], 2, [3, 1]), "FC", ZERO)
    np.testing.assert_allclose(sim["gross"], [0, .75 * .02 + .25 * .04, 0])
    assert sim["dates"][0] == days(4)[1]


def test_locked_and_untraded_names_are_not_bought():
    b = bars_of(np.zeros((8, 4)))
    b["high"][1, 0] = b["low"][1, 0] = 100.0                     # locked on the trade date
    b["close"][1, 1] = np.nan                                    # no bar on the trade date
    sim = H.simulate(b, inputs_of([0], 4, [1, 1, 1, 1]), "FC", ZERO)
    np.testing.assert_allclose(sim["rebal"][0]["w"], [0, 0, .5, .5])


def test_locked_name_already_held_is_cut_but_never_raised():
    b = bars_of(np.zeros((8, 2)))
    b["high"][6, 0] = b["low"][6, 0] = 100.0
    up = [dict(inputs_of([0], 2, [1, 1])[0]), dict(inputs_of([5], 2, [3, 1])[0])]
    np.testing.assert_allclose(H.simulate(b, up, "FC", ZERO)["rebal"][1]["w"], [.5, .5])
    down = [up[0], dict(inputs_of([5], 2, [1, 3])[0])]
    np.testing.assert_allclose(H.simulate(b, down, "FC", ZERO)["rebal"][1]["w"], [.25, .75])


def test_stopped_name_exits_at_last_close_and_halted_name_keeps_its_loss():
    r = np.zeros((14, 2))
    b = bars_of(r)
    b["close"][4:, 0] = np.nan                                   # stops for good after session 3
    ins = inputs_of([0], 2, [1, 1]) + inputs_of([5, 10], 2, [1], cols=np.array([1]))
    sim = H.simulate(b, ins, "FC", ZERO)
    assert np.prod(1 + sim["net"]) == pytest.approx(1) and sim["rebal"][1]["dead"] == 1
    b["close"][9:, 0] = 60.0                                     # instead it reopens on session 9, 40% lower
    b["r"][9, 0] = -0.4
    sim = H.simulate(b, ins, "FC", ZERO)
    assert sim["rebal"][1]["stuck"] == 1 and np.prod(1 + sim["net"]) == pytest.approx(0.8)
    assert sim["rebal"][2]["stuck"] == 0


def test_series_variant_moves_a_spell_outside_eq_to_the_next_eq_close():
    r = np.array([[0.0], [-.1], [-.1], [.05], [-.5]])
    b = bars_of(r)
    b["eq"][:, 0] = [True, False, False, True, False]
    np.testing.assert_allclose(H.eq_only(b)["r"][:, 0], [0, 0, 0, .81 * 1.05 - 1, 0])


# ---------------------------------------------------------------- equal and permuted forecasts
def market(T=900, K=60, seed=1):
    rng = np.random.default_rng(seed)
    sd = np.exp(rng.normal(np.log(0.02), 0.5, K))
    return sd, rng.normal(0, .008, (T, 1)) * (sd / sd.mean()) + rng.normal(0, 1, (T, K)) * sd


def test_equal_forecasts_reproduce_equal_weights_exactly():
    sd, r = market(300)
    b = bars_of(r)
    b["close"][57, 3] = np.nan
    cfg = dict(ZERO, stt_buy=.001, stt_sell=.001, half_spread=.0005, impact_coef=.5)
    ins = inputs_of(range(0, 299, 5), 60, np.full(60, 37.123))
    f, e = (H.simulate(b, ins, k, cfg) for k in ("FC", "EW"))
    for k in ("gross", "net", "cost"):
        np.testing.assert_allclose(f[k], e[k], rtol=0, atol=1e-14)


def test_permuting_forecasts_within_a_date_removes_the_volatility_benefit():
    sd, r = market()
    b, ins = bars_of(r), inputs_of(range(0, 899, 5), 60, 1 / sd)
    ew = H.vol(H.simulate(b, ins, "EW", ZERO)["net"])
    real = H.vol(H.simulate(b, ins, "FC", ZERO)["net"]) / ew
    rng = np.random.default_rng(0)
    perm = [H.vol(H.simulate(b, ins, "FC", ZERO, scores=[rng.permutation(x["FC"]) for x in ins])["net"]) / ew for _ in range(10)]
    assert real < 0.85 and min(perm) > 0.97


# ---------------------------------------------------------------- statistics
def test_drawdown_months_and_bootstrap():
    d = days(5)
    x = H.drawdown(np.array([.1, -.5, .2, .9, 0]), d)
    assert x["max_drawdown"] == pytest.approx(-.5) and (x["peak"], x["trough"], x["recovered"]) == (str(d[0]), str(d[1]), str(d[3]))
    assert H.months(np.array([.1, .1]), [date(2020, 1, 1), date(2020, 1, 2)])[(2020, 1)] == pytest.approx(.21)
    ix = H.block_index(100)
    assert ix.shape == (2000, 100) and ix.max() <= 99 and (np.diff(ix[:, :21], axis=1) == 1).all()


def test_gate_arithmetic():
    rng = np.random.default_rng(0)
    ds, m = days(900), rng.normal(5e-4, .01, 900)
    mk = lambda x: {"net": x, "gross": x, "dates": ds, "rebal": [dict(turn=1, cost=0, impact=0, n=5, capped=0)] * 2}
    g = H.gates({"FC": mk(.8 * m + 1e-4), "EW": mk(m), "TR": mk(.85 * m + 1e-4)})
    assert g["all_pass"] and g["gate1"]["ratio_to_EW"] == pytest.approx(.8)
    g = H.gates({"FC": mk(.8 * m + 1e-4), "EW": mk(m), "TR": mk(.8 * m + 1e-4)})
    assert not g["gate3"]["pass"] and g["finding"] == "use the simple trailing range"
    assert not H.gates({"FC": mk(.8 * m - 2e-4), "EW": mk(m), "TR": mk(.9 * m)})["gate2"]["pass"]


# ---------------------------------------------------------------- the whole pipeline on a made-up database
@pytest.fixture(scope="module")
def fake_db(tmp_path_factory):
    """60 stocks, 9 Nov 2015 to 30 Jun 2022, plus one Saturday session, in the three tables the loaders use."""
    tmp = tmp_path_factory.mktemp("db")
    rng = np.random.default_rng(5)
    ds = [d for d in days(1800, date(2015, 11, 9)) if d <= date(2022, 6, 30)] + [date(2020, 2, 1)]
    ds.sort()
    path = tmp / "fake.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE price_bars(instrument_id VARCHAR, obs_date DATE, high DOUBLE, low DOUBLE, close DOUBLE, turnover DOUBLE, source_id VARCHAR)")
    con.execute("CREATE TABLE cm_bar_extras(instrument_id VARCHAR, obs_date DATE, source_id VARCHAR, symbol VARCHAR, series VARCHAR, isin VARCHAR)")
    con.execute("CREATE TABLE returns_daily(instrument_id VARCHAR, obs_date DATE, source_id VARCHAR, base_close DOUBLE, ret_simple DOUBLE, ret_log DOUBLE, quality VARCHAR)")
    f = open(tmp / "x.csv", "w")
    T = len(ds)
    for j in range(62):
        sd = .01 if j >= 60 else float(np.exp(rng.normal(np.log(.02), .4)))
        iid = ["NSE_IDX:NIFTY_50", "NSE_IDX:NIFTY_500"][j - 60] if j >= 60 else f"NSE:EQ:INE{j:03d}"
        sig = sd * np.exp(.5 * np.sin(np.arange(T) / 40 + j))
        ret = np.clip(rng.normal(3e-4, 1, T) * sig, -.19, .19)
        c = 500 * np.cumprod(1 + ret)
        base = c / (1 + ret)
        hi, lo = np.maximum(c, base) * (1 + .3 * sig * rng.random(T)), np.minimum(c, base) * (1 - .3 * sig * rng.random(T))
        to = np.exp(rng.normal(np.log(3e8), .4, T))
        for i, d in enumerate(ds):
            f.write(f"{iid},{d},{hi[i]!r},{lo[i]!r},{c[i]!r},{to[i]!r},{base[i]!r},{ret[i]!r}\n".replace("np.float64(", "").replace(")", ""))
    f.close()
    con.execute(f"CREATE TEMP TABLE x AS SELECT * FROM read_csv('{(tmp / 'x.csv').as_posix()}', header=false, columns={{'i':'VARCHAR','d':'DATE','h':'DOUBLE','l':'DOUBLE','c':'DOUBLE','t':'DOUBLE','b':'DOUBLE','r':'DOUBLE'}})")
    con.execute("INSERT INTO price_bars SELECT i,d,h,l,c,t,'nse_cm_bhavcopy_legacy' FROM x")
    con.execute("INSERT INTO returns_daily SELECT i,d,'nse_cm_bhavcopy_legacy',b,r,ln(1+r),'validated' FROM x")
    con.execute("INSERT INTO cm_bar_extras SELECT i,d,'nse_cm_bhavcopy_legacy',i,'EQ',split_part(i,':',3) FROM x WHERE i LIKE 'NSE:EQ:%'")
    con.close()
    return path


def test_guard_refuses_dates_after_the_cutoff(fake_db, tmp_path):
    con = duckdb.connect(str(fake_db), read_only=True)
    led = tmp_path / "ledger.jsonl"
    late = date(2022, 1, 3)
    for kw in ({"ledger": led}, {"ledger": led, "open_holdout": True}):   # the flag alone is not enough
        with pytest.raises(H.HoldoutSealed):
            H.load_panel(con, late, **kw)
        with pytest.raises(H.HoldoutSealed):
            H.load_bars(con, [late], ["INE000"], late, late, **kw)
        with pytest.raises(H.HoldoutSealed):
            H.run("holdout", db=fake_db, **kw)
    led.write_text(json.dumps({"event": "open_holdout", "hypothesis": "H30"}) + "\n")
    with pytest.raises(H.HoldoutSealed):
        H.check_cutoff(late, True, led)
    led.write_text(json.dumps({"event": "open_holdout", "hypothesis": "H31"}) + "\n")
    with pytest.raises(H.HoldoutSealed):
        H.check_cutoff(late, False, led)
    H.check_cutoff(late, True, led)
    con.close()


def test_opening_needs_passed_gates_same_code_and_happens_once(tmp_path):
    led, dev = tmp_path / "ledger.jsonl", tmp_path / "development_results.json"
    with pytest.raises(H.HoldoutSealed):
        H.open_holdout_entry(led, tmp_path)
    for passed, code in ((False, H.sha(H.__file__)), (True, "other")):
        dev.write_text(json.dumps({"gates": {"all_pass": passed}, "code_sha256": code}))
        with pytest.raises(H.HoldoutSealed):
            H.open_holdout_entry(led, tmp_path)
        assert not led.exists()
    dev.write_text(json.dumps({"gates": {"all_pass": True}, "code_sha256": H.sha(H.__file__)}))
    H.open_holdout_entry(led, tmp_path)
    assert H.holdout_opened(led)
    with pytest.raises(H.HoldoutSealed):
        H.open_holdout_entry(led, tmp_path)


def test_development_run_and_no_lookahead(fake_db):
    res, x = H.run("development", db=fake_db, permutations=2, log=lambda *_: None)
    assert res["first_trade"] == "2018-02-09" and res["last_session"] == "2021-12-31"
    assert max(x["bars"]["dates"]) <= H.DEV_CUTOFF and max(x["panel"]["session_date"]) <= H.DEV_CUTOFF
    assert res["portfolios"]["EW"]["names_min"] >= 55 and res["counts"]["weekend_rows_chained"] == 60
    # the Saturday return is in the next Monday's
    con = duckdb.connect(str(fake_db), read_only=True)
    sat, mon = (con.execute("SELECT ret_simple FROM returns_daily WHERE instrument_id='NSE:EQ:INE007' AND obs_date=?", [d]).fetchone()[0]
                for d in (date(2020, 2, 1), date(2020, 2, 3)))
    b = x["bars"]
    assert b["r"][b["dates"].index(date(2020, 2, 3)), b["isins"].index("INE007")] == pytest.approx((1 + sat) * (1 + mon) - 1)
    # the same forecasts and weights when everything after 15 Jan 2020 is removed
    cut = date(2020, 1, 15)
    p2 = H.load_panel(con, cut)
    y2, _ = H.r1_forecasts(p2, H.DEV_FIRST_SIGNAL)
    full = {(d, i): v for d, i, v in zip(x["panel"]["session_date"], x["panel"]["instrument_id"], x["yhat"]) if d <= cut}
    both = [(full[k], v) for k, v in zip(zip(p2["session_date"], p2["instrument_id"]), y2)]
    assert len(both) == len(full) and np.isfinite(y2).sum() > 20000
    np.testing.assert_allclose(*np.array(both).T, rtol=0, atol=1e-10)
    b2 = H.load_bars(con, p2["sessions"], b["isins"], b["dates"][0], cut)
    con.close()
    i2 = H.make_inputs(p2, y2, b2, H.schedule(len(b2["dates"]), b2["dates"].index(H.DEV_FIRST_SIGNAL)))
    cfg = dict(ZERO, half_spread=.0005, impact_coef=.5)
    s2, s1 = H.simulate(b2, i2, "FC", cfg), H.simulate(b, x["inputs"], "FC", cfg)
    np.testing.assert_allclose(s2["net"], s1["net"][:len(s2["net"])], atol=1e-12)


def test_forecasts_match_the_package_where_the_package_makes_one(fake_db):
    con = duckdb.connect(str(fake_db), read_only=True)
    p = H.load_panel(con)
    con.close()
    y, _ = H.r1_forecasts(p, H.DEV_FIRST_SIGNAL)
    w = H.M.run_walkforward(p, "R1", score_start=date(2018, 2, 9), score_end=H.DEV_CUTOFF, min_scored_for_pools=10 ** 9)["y_hat"]
    m = np.isfinite(w)
    assert m.sum() > 50000
    np.testing.assert_allclose(y[m], w[m], atol=1e-10)


def test_holdout_path_runs_end_to_end_on_made_up_data(fake_db, tmp_path):
    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps({"event": "open_holdout", "hypothesis": "H31"}) + "\n")
    res, x = H.run("holdout", db=fake_db, ledger=led, open_holdout=True, permutations=1, log=lambda *_: None)
    assert res["first_signal"] == "2021-12-31" and res["first_trade"] == "2022-01-03" and res["last_session"] == "2022-06-30"
    H.save(res, x["sims"], tmp_path)
    assert (tmp_path / "holdout_results.json").exists()
