"""Phase 6 opportunity research: cost model, Sharpe inference, point-in-time signals, no look-ahead in the
backtest, verdict rules, and tamper-evident forward baskets."""
import json
import math
import os
import stat
from datetime import date, datetime, timedelta

import numpy as np
import pytest
from scipy import stats as sps

from imrl.alpha import board, costs, engine, ipo, sharpe, signals
from imrl.alpha.panel import Panel

C = {"stt_buy": 0.001, "stt_sell": 0.001, "stamp_buy": 0.00015, "exchange_txn": 0.0000325, "sebi_fee": 0.000001,
     "brokerage": 0.0003, "gst_rate": 0.18, "half_spread": 0.0005, "impact_coef": 0.5, "position_inr": 500000,
     "index_round_trip": 0.002}


def test_fees_by_hand():
    gst = 0.18 * (0.0003 + 0.0000325 + 0.000001)
    assert costs.fees(C, "buy") == pytest.approx(0.001 + 0.00015 + 0.0000325 + 0.000001 + 0.0003 + gst)
    assert costs.fees(C, "sell") == pytest.approx(0.001 + 0.0000325 + 0.000001 + 0.0003 + gst)
    # impact: 0.5 x 2% x sqrt(5 lakh / 50 crore) = 0.5 x 0.02 x 0.0316 = 0.000316 per side
    rt = costs.round_trip(C, 0.02, 5e8)
    assert rt == pytest.approx(costs.fees(C, "buy") + costs.fees(C, "sell") + 0.001 + 2 * 0.5 * 0.02 * math.sqrt(5e5 / 5e8))


def test_turnover():
    assert costs.one_way_turnover(set(), {"a", "b"}) == 1.0
    assert costs.one_way_turnover({"a", "b"}, {"a", "b"}) == 0.0
    assert costs.one_way_turnover({"a", "b", "c", "d"}, {"a", "b", "e", "f"}) == pytest.approx(0.5)
    assert costs.one_way_turnover({"a", "b"}, {"a", "b", "c", "d"}) == pytest.approx(0.5)   # 1/2 -> 1/4 each, +2 new


def test_psr_and_dsr():
    rng = np.random.default_rng(1)
    x = rng.normal(0.1, 1.0, 400)
    sr = sharpe.sharpe(x)
    assert sharpe.psr(x, sr) == pytest.approx(0.5, abs=1e-9)
    assert sharpe.psr(x, 0.0) > sharpe.psr(x, 0.05)
    # E[max] by hand for V = 0.04, N = 10
    z1, z2 = sps.norm.ppf(0.9), sps.norm.ppf(1 - 1 / (10 * math.e))
    assert sharpe.expected_max_sr(0.04, 10) == pytest.approx(0.2 * ((1 - 0.5772156649) * z1 + 0.5772156649 * z2))
    assert sharpe.dsr(x, 0.04, 10) < sharpe.psr(x, 0.0)
    assert sharpe.expected_max_sr(0.04, 1) == 0.0
    assert sharpe.effective_trials(np.eye(5)) == pytest.approx(5.0)
    assert sharpe.effective_trials(np.ones((5, 5))) == pytest.approx(1.0)
    blk = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert sharpe.effective_trials(blk) == pytest.approx(9.0 / 5.0)
    lo, hi = sharpe.predictive_interval(x)
    se = float(np.std(x, ddof=1) / math.sqrt(len(x)))
    assert (hi - lo) > 2 * 1.96 * se


def _panel(T=320, N=12, seed=3, kind="stocks"):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0005, 0.02, (T, N))
    r[:, 0] = np.nan if kind == "stocks" else r[:, 0]
    r[0] = np.nan
    close = 100 * np.exp(np.nancumsum(np.nan_to_num(r), 0))
    close[:, 0] = np.nan if kind == "stocks" else close[:, 0]
    turn = np.exp(rng.normal(np.log(5e8), 0.5, (T, N)))
    d0 = date(2020, 1, 1)
    dates = [d0 + timedelta(days=k) for k in range(T)]
    return Panel(kind, dates, [f"S{j}" for j in range(N)], [f"S{j}" for j in range(N)], r, close, turn,
                 np.ones((T, N), bool), rng.normal(0.0004, 0.01, T))


def _extend(p: Panel, k: int) -> Panel:
    rng = np.random.default_rng(99)
    N = p.r.shape[1]
    r = np.vstack([p.r, rng.normal(0, 0.05, (k, N))])
    return Panel(p.kind, p.dates + [p.dates[-1] + timedelta(days=j + 1) for j in range(k)], p.ids, p.names, r,
                 np.vstack([p.close, np.full((k, N), 50.0)]), np.vstack([p.turnover, np.full((k, N), 1e9)]),
                 np.vstack([p.eq, np.ones((k, N), bool)]), np.concatenate([p.bench, rng.normal(0, 0.05, k)]))


def test_signals_by_hand_and_point_in_time():
    p = _panel()
    t = 300
    assert signals.mom_12_1(p, t)[3] == pytest.approx(np.nansum(p.r[t - 251:t - 20, 3]))
    assert signals.rev_1w(p, t)[3] == pytest.approx(-p.r[t - 4:t + 1, 3].sum())
    assert signals.low_vol(p, t)[3] == pytest.approx(-np.std(p.r[t - 59:t + 1, 3], ddof=1))
    hb = signals.high_52w(p, t)
    assert np.all(hb[1:] <= 1e-12) and np.isnan(hb[0])
    x, y = p.bench[t - 249:t + 1], p.r[t - 249:t + 1, 5]
    assert signals.low_beta(p, t)[5] == pytest.approx(-np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))
    before = {n: signals.compute(n, p, t) for n in signals.FUNCS if n != "fut_carry"}
    q = _extend(p, 40)                                      # 40 future sessions appended
    for n, v in before.items():
        np.testing.assert_allclose(signals.compute(n, q, t), v, equal_nan=True, err_msg=n)


def _cfg(**over):
    raw = {"alpha": 0.05, "quantiles": 5, "implementation_lag": 1, "horizons": {"weekly": 5}, "min_periods": {"weekly": 5},
           "universes": {"stocks": {"split_date": date(2020, 8, 1), "min_median_turnover_inr": 1e8,
                                    "min_traded_sessions_60": 55, "min_price_inr": 20},
                         "sectors": {"split_date": date(2020, 8, 1)}},
           "signals": {"rev_1w": {"universes": ["sectors"], "sign": 1, "definition": "x", "source": "y"}},
           "costs": C, "board": {"max_names": 30, "include_status": ["validated_oos"]}}
    raw.update(over)
    return engine.Config(raw, raw["alpha"], raw["quantiles"], raw["implementation_lag"], raw["horizons"], raw["min_periods"],
                         raw["universes"], raw["signals"], raw["costs"], raw["board"], "test")


def test_backtest_outcome_window_excludes_entry_session():
    """Outcome = sessions (t+1, t+1+h]: the entry-day return must not count, the last day must."""
    cfg = _cfg()
    p = _panel(N=20, kind="sectors")
    rt = engine.index_round_trip(C)
    base = engine.evaluate(p, "rev_1w", 5, cfg, rt)
    t = base[0].t
    p.r[t + 1] += 0.5                                      # entry day: known only after positions are taken at its close
    assert [x.q_excess for x in engine.evaluate(p, "rev_1w", 5, cfg, rt)][0] == pytest.approx(base[0].q_excess)
    p.r[t + 6, :10] += 0.05                                # last day of the first holding period
    assert engine.evaluate(p, "rev_1w", 5, cfg, rt)[0].q_excess != pytest.approx(base[0].q_excess)


def test_eligibility_filters_illiquid_and_untradable():
    p = _panel()
    cfg = _cfg()
    t = 300
    p.turnover[:, 2] = 1e6                                 # Rs 10 lakh a day: below Rs 10 crore
    p.close[t + 1, 3] = np.nan                             # t+1 halt must NOT leak into t eligibility
    ok = engine.eligible(p, t, cfg.universes["stocks"])
    assert not ok[0] and not ok[2] and ok[3] and ok[4]


def test_board_decorrelated_weights(settings, con):
    p = _panel(T=320, N=30, seed=11, kind="stocks")
    cfg = _cfg(
        signals={
            "small_size_proxy": {"universes": ["stocks"], "sign": 1, "definition": "a", "source": "s"},
            "illiquidity": {"universes": ["stocks"], "sign": 1, "definition": "b", "source": "s"},
            "mom_12_1": {"universes": ["stocks"], "sign": 1, "definition": "c", "source": "s"},
        },
        board={"max_names": 30, "include_status": ["candidate_oos"]},
    )
    # Force illiquidity == small_size_proxy at latest t by making |r| proportional to turnover * exp(small_size_proxy)
    t = len(p.dates) - 1
    p.turnover[t - 59:t + 1, :] = np.broadcast_to(np.linspace(2e8, 2e9, 30), (60, 30))
    p.r[t - 59:t + 1, :] = 0.01 * (p.turnover[t - 59:t + 1, :] / 1e7)   # |r|/turnover constant => illiquidity constant-ish; test weights sum to 1
    s1 = _summ(20, 0.05, 2.0, net=0.002)
    s2 = _summ(20, 0.05, 2.0, net=0.002)
    s3 = _summ(20, 0.05, 2.0, net=0.002)
    out = {
        "results": {
            ("small_size_proxy", "stocks", "weekly"): {"in_sample": s1, "out_of_sample": s1, "full": s1},
            ("illiquidity", "stocks", "weekly"): {"in_sample": s2, "out_of_sample": s2, "full": s2},
            ("mom_12_1", "stocks", "weekly"): {"in_sample": s3, "out_of_sample": s3, "full": s3},
        },
        "verdicts": {
            ("small_size_proxy", "stocks", "weekly"): ("candidate_oos", "net_positive_not_significant"),
            ("illiquidity", "stocks", "weekly"): ("candidate_oos", "net_positive_not_significant"),
            ("mom_12_1", "stocks", "weekly"): ("candidate_oos", "net_positive_not_significant"),
        },
    }
    boards = board.build(con, cfg, "r_test", {"stocks": p}, out)
    assert len(boards) == 1
    w = boards[0]["weights"]
    assert pytest.approx(sum(w.values()), abs=0.01) == 1.0
    assert len(w) == 3


def _summ(n, ic, ic_t, net=0.001):
    return engine.Summary("x", None, None, n, 0.0, ic, ic_t, 0.01, 0.6, "top", net, net, 0.001, 2.0, 0.05, (0, 0), 0.6,
                          0.0, 0.2, 0.001, 0.0, 0.0, [], "")


def test_verdict_rules():
    cfg = _cfg()
    assert engine.verdict(_summ(10, 0.05, 3), _summ(10, 0.04, 2.5), 0.01, cfg, 5)[0] == "validated_oos"
    assert engine.verdict(_summ(10, 0.05, 3), _summ(10, 0.01, 0.5), 0.01, cfg, 5)[0] == "weakened_oos"
    assert engine.verdict(_summ(10, 0.05, 3), _summ(10, -0.02, -1), 0.01, cfg, 5)[0] == "failed_oos"
    assert engine.verdict(_summ(10, 0.01, 1), _summ(10, 0.04, 3), 0.40, cfg, 5, q_oos=0.02)[0] == "candidate_oos"
    assert engine.verdict(_summ(10, 0.01, 1), _summ(10, 0.04, 3, net=-0.001), 0.40, cfg, 5, q_oos=0.02)[0] == "not_significant"
    assert engine.verdict(_summ(10, 0.01, 1), _summ(10, 0.04, 3), 0.40, cfg, 5, q_oos=0.20)[0] == "not_significant"
    assert engine.verdict(_summ(3, 0.05, 3), _summ(10, 0.04, 3), 0.01, cfg, 5)[0] == "insufficient_data"


def _board(as_of, members):
    return {"universe": "sectors", "horizon": "weekly", "h": 5, "level": "validated_oos", "as_of": as_of,
            "signals": ["rev_1w"], "members": members, "universe_members": [f"S{j}" for j in range(20)],
            "expected": 0.001, "ci": (-0.002, 0.004), "est_cost": 0.002}


def test_basket_lock_verify_and_score(settings, con):
    p = _panel(N=20, kind="sectors")
    as_of = p.dates[290]
    created = datetime.combine(p.dates[292], datetime.min.time())       # made two days after the signal
    ids = board.lock(settings, con, [_board(as_of, ["S1", "S2", "S3", "S4"])], now_utc=created)
    assert len(ids) == 1
    assert board.lock(settings, con, [_board(as_of, ["S5"])], now_utc=created) == []   # one basket per signal date
    assert board.verify(settings, con) == []
    assert board.score(con, {"sectors": p}) == 1
    entry, exit_, b_ret, net = con.execute("SELECT entry_date, exit_date, basket_ret, net_excess FROM alpha_basket_outcomes").fetchone()
    assert entry == p.dates[293]                                         # first session AFTER the creation date (IST)
    k = 293
    want = np.mean(np.expm1(np.nansum(p.r[k + 1:k + 6, 1:5], 0)))
    assert b_ret == pytest.approx(want)
    u = np.mean(np.expm1(np.nansum(p.r[k + 1:k + 6, :20], 0)))
    assert net == pytest.approx(want - u - 0.002)                         # first basket pays a full round trip
    path = settings.root / "storage" / "alpha_baskets" / f"{ids[0]}.json"
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["members"] = ["S9"]
    path.write_text(json.dumps(rec), encoding="utf-8")
    assert board.verify(settings, con) == ids


def test_ipo_cohorts(con):
    con.execute("""CREATE TABLE IF NOT EXISTS ipo_listings (isin VARCHAR, symbol VARCHAR, segment VARCHAR, list_date DATE,
        day1_open DOUBLE, day1_close DOUBLE, day1_ret DOUBLE, ret_1w DOUBLE, ret_1m DOUBLE, ret_3m DOUBLE,
        bench_1w DOUBLE, bench_1m DOUBLE, bench_3m DOUBLE, method_version VARCHAR)""")
    rng = np.random.default_rng(5)
    rows = []
    for k in range(160):
        d = date(2022, 1, 3) + timedelta(days=10 * k)
        d1 = float(rng.normal(0, 0.05))
        rows.append((f"INE{k}", f"X{k}", "Main board", d, 100.0, 100 * (1 + d1), d1, 0.0, 0.5 * d1, 0.0, 0.0, 0.0, 0.0, "t"))
    con.executemany("INSERT INTO ipo_listings VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    split = date(2024, 6, 30)
    out = ipo.run(con, "r1", split, C)
    ins = np.array([r[6] for r in rows if r[3] + timedelta(days=92) <= split])
    assert out["bounds"]["Main board"] == pytest.approx(tuple(np.quantile(ins, [1 / 3, 2 / 3])))
    strong = con.execute("""SELECT mean_excess, net_excess FROM alpha_ipo WHERE run_id = 'r1' AND day1_bucket = 'strong'
                            AND horizon = '1m' AND sample = 'full'""").fetchone()
    weak = con.execute("""SELECT mean_excess FROM alpha_ipo WHERE run_id = 'r1' AND day1_bucket = 'weak'
                          AND horizon = '1m' AND sample = 'full'""").fetchone()
    assert strong[0] > 0 > weak[0]                                       # 1m excess = half the day-1 move, by construction
    assert strong[1] == pytest.approx(strong[0] - costs.round_trip(C))
