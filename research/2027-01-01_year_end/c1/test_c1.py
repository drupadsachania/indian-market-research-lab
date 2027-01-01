"""Leakage and sanity tests for C1, on seen data only. `python test_c1.py` runs all and records the code hash."""
import json, sys
from datetime import date
import numpy as np
import c1lib as C
from imrl.roughness import model as M

CACHE = {}
def panel(corrupt=None):                # built beforehand by walk_seen.py; the clean panel plus at most one noisy one in memory
    if corrupt not in CACHE:
        for k in [k for k in CACHE if k is not None]: del CACHE[k]
        CACHE[corrupt] = C.load(C.HERE / ("_seen_walk_panel.npz" if corrupt is None else f"_noise_{corrupt}.npz"))
    return CACHE[corrupt]
def sess(): return panel()["sessions"]
F0 = 563 + 3 * 63                      # a refit session in the middle of the seen walk
def rowkey(p, m): return [(d, i) for d, i in zip(p["session_date"][m], p["instrument_id"][m])]
def nets(p, f, last, leak=0):
    C.wait_for_memory(); r = C.one_refit(p, f, last, leak); print(f"   refit {r['sec']:.0f}s peak {C.peak_gb():.2f} GB", flush=True)
    m = np.zeros(p["n"], bool); m[r["te"]] = True; return m, r["mlp"], r["gru"], r

def test_window_is_limited_in_sql():
    for w in (C.SEEN, (date(2023, 1, 2), date(2023, 6, 30))):
        c = C.connect(w)
        for t in ("price_bars", "cm_bar_extras", "returns_daily"):
            lo, hi = c.execute(f"SELECT min(obs_date), max(obs_date) FROM {t}").fetchone(); assert w[0] <= lo and hi <= w[1]
        c.close()

def test_refits_use_known_outcomes_and_r1_schedule():
    p = panel(); b = C.blocks_for(p, sess()[564], C.SEEN[1]); r = C.r1_walk(p, "R1", sess()[564], C.SEEN[1])
    assert [sess()[f] for f, _ in b] == [d for d, _ in r["betas_history"]]            # same dates as R1
    assert b[0][0] == 563 and all(b[i + 1][0] - b[i][0] == 63 for i in range(len(b) - 1))
    for f, _ in b:
        tr, va = C.split(p["t"], p["t_out"], p["target_valid"], f); o = p["t_out"]
        assert o[va].max() == f and o[tr].max() < p["t"][va].min() and len(set(p["t"][va])) == 70 and p["t"][tr].min() >= 64

def test_future_noise_does_not_change_forecast():
    """Noise replaces everything after session T. Forecasts up to T must not move. T = the refit day itself, and mid-block."""
    base = panel(); m0, a0, g0, _ = nets(base, F0, F0 + 30); k0 = rowkey(base, m0)
    for T in (F0 + 30, F0):
        q = panel(sess()[T]); assert q['sessions'] == base['sessions']; m1, a1, g1, _ = nets(q, F0, F0 + 30); k1 = rowkey(q, m1)
        u0 = base["t"][m0] <= T; u1 = q["t"][m1] <= T
        assert [k for k, u in zip(k0, u0) if u] == [k for k, u in zip(k1, u1) if u]
        d = max(np.abs(a0[u0] - a1[u1]).max(), np.abs(g0[u0] - g1[u1]).max()); print("   T", sess()[T], "rows", u0.sum(), "max change", d); assert d < 1e-6
        if T == F0:
            after = np.abs(np.nanmean(q["y_next"][q["t"] > T + 1]) - np.nanmean(base["y_next"][base["t"] > T + 1])); print("   noise really moved later targets by", after); assert after > .05
            # Positive controls. One session of leak reaches only validation targets (they pick the epoch), so the forecast can stay
            # equal by luck: check the rows themselves. An 80-session leak reaches training targets: the forecast must move.
            ch = {}
            for leak in (0, 1, 80):
                v = [{k: y for k, y in zip(rowkey(x, r), x["y_next"][r])} for x in (base, q) for r in [np.concatenate(C.split(x["t"], x["t_out"], x["target_valid"], F0, leak))]]
                ch[leak] = sum(abs(y - v[1].get(k, 99)) > 1e-12 for k, y in v[0].items()) + len(v[1].keys() - v[0].keys())
            _, a2, g2, _ = nets(base, F0, F0 + 30, leak=80); _, a3, g3, _ = nets(q, F0, F0 + 30, leak=80)
            dl = min(np.abs(a2[u0] - a3[u1]).max(), np.abs(g2[u0] - g3[u1]).max()); print("   fit targets touched by noise, by leak", ch, "| forecast change with an 80-session leak", dl)
            assert ch[0] == 0 and ch[1] > 100 and dl > 1e-3
    w = [C.r1_walk(x, "R1", sess()[564], C.SEEN[1])["y_hat"] for x in (base, panel(sess()[F0]))]
    i, j = (x["r1_valid"] & x["traded_next"] & (x["t"] <= F0) & (x["t"] >= 563) for x in (base, panel(sess()[F0])))
    i &= base["t"] < F0; j &= panel(sess()[F0])["t"] < F0                            # next-day trading flag at F0 is an outcome
    assert i.sum() == j.sum() and np.abs(w[0][i] - w[1][j]).max() < 1e-9

def test_sequence_ends_at_t_and_matches_inputs():
    p = panel(); m = np.flatnonzero(p["target_valid"]); g = np.nan_to_num(p["G"][:, p["t"][m], p["j"][m]])
    assert np.abs(g[0] - p["L_1"][m]).max() < 1e-12 and np.abs(g[1] - (p["rise"] - p["fall"])[m]).max() < 1e-12 and np.abs(g[2] - p["V_anom"][m]).max() < 1e-12
    assert np.nanmax(np.abs(p["mlr"][p["t"][m]] - p["mkt_L_1"][m])) < 1e-12

def small(p, f, n=20000, nv=5000, nt=8000):
    rg = np.random.default_rng(1); tr, va = C.split(p["t"], p["t_out"], p["target_valid"], f); te = np.flatnonzero(p["target_valid"] & (p["t"] >= f) & (p["t"] < f + 63))
    return [np.sort(rg.choice(a, k, False)) for a, k in ((tr, n), (va, nv), (te, nt))]
def dat(p, y): return dict(X=p["X"], y=y, t=p["t"], j=p["j"], G=p["G"], mlr=p["mlr"])

def test_standardised_with_training_rows_only():
    p = panel(); tr, va, te = small(p, F0, 5000, 2000, 500); last = int(p["t"][tr].max()); r = C.fit_nets(dat(p, p["y_next"]), tr, va, te, last)
    X, y, mlr = p["X"].copy(), p["y_next"].copy(), p["mlr"].copy(); out = np.ones(len(y), bool); out[tr] = False
    X[out] += 5; y[out] += 5; mlr[last + 1:] += 5
    s = C.fit_nets({**dat(p, y), "X": X, "mlr": mlr}, tr, va, te, last)
    for k in r["scale"]: assert np.array_equal(r["scale"][k], s["scale"][k]), k
    assert np.allclose(r["scale"]["mu"], p["X"][tr].mean(0))

def test_shuffled_target_gives_no_skill():
    """12 shuffles. One shuffle can score +-0.03 by chance (few rows, 13 inputs), and validation rows carry the recent level of y,
    which is legitimate knowledge; so the level is removed and the mean over shuffles is tested."""
    p = panel(); tr, va, te = small(p, F0); y = p["y_next"]; last = int(p["t"][tr].max()); z = y[te] - y[te].mean(); S = {}
    def run(yy):
        r = C.fit_nets(dat(p, yy), tr, va, te, last); lin = M.predict_ols(p["X"][te], M.fit_ols(p["X"][tr], yy[tr])); q = {"mlp": r["mlp"], "gru": r["gru"], "c1": (lin + r["mlp"] + r["gru"]) / 3}
        return {k: 1 - ((z - v + v.mean()) ** 2).mean() / (z ** 2).mean() for k, v in q.items()}
    real = run(y); print("   real", {k: round(float(v), 4) for k, v in real.items()}); assert min(real.values()) > .15
    for s in range(12):
        rg = np.random.default_rng(200 + s); ys = y.copy()
        for a in (tr, va): ys[a] = y[rg.permutation(a)]
        for k, v in run(ys).items(): S.setdefault(k, []).append(v)
    for k, v in S.items():
        m, se = np.mean(v), np.std(v, ddof=1) / 12 ** .5; print(f"   shuffled {k}: mean {m:+.4f} se {se:.4f}"); assert m < .01 and m < 3 * se

def test_deterministic():
    p = panel(); tr, va, te = small(p, F0, 5000, 2000, 500); a, b = (C.fit_nets(dat(p, p["y_next"]), tr, va, te, int(p["t"][tr].max())) for _ in range(2))
    assert np.array_equal(a["mlp"], b["mlp"]) and np.array_equal(a["gru"], b["gru"])

def test_sealed_run_cannot_repeat():
    from run_step_a import guard
    op, rs = ('{"event":"%s","test":"C1","window":"step_a"}' % e for e in ("open", "result")); guard([], False, False); guard([op], False, True)
    for a in (([op], False, False), ([op, rs], False, True), ([op], True, True)):
        try: guard(*a)
        except SystemExit: continue
        raise AssertionError(a)

def test_r1_pools_match_package():
    p = panel(); a, b = sess()[564], C.SEEN[1]; r = C.r1_walk(p, "R1", a, b); lo, hi, pd = C.pools_for(p, r["y_hat"], C.blocks_for(p, a, b)); m = r["score_mask"] & np.isfinite(r["p10"])
    assert m.sum() > 1e5 and np.allclose(lo[m], r["p10"][m]) and np.allclose(hi[m], r["p90"][m]) and np.allclose(pd[m], r["p_double"][m])

if __name__ == "__main__":
    import time, traceback
    res = {}
    for n, f in [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]:
        t0 = time.time()
        try: f(); res[n] = "pass"
        except Exception: traceback.print_exc(); res[n] = "FAIL"
        print(f"{res[n]} {n} {time.time()-t0:.0f}s", flush=True)
    ok = all(v == "pass" for v in res.values())
    (C.HERE / "tests_passed.json").write_text(json.dumps({"passed": ok, "utc": C.now(), "c1lib_sha256": C.sha(C.HERE / "c1lib.py"), "tests": res}, indent=1)); print("ALL PASSED" if ok else "FAILURES")
