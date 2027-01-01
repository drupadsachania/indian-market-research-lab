"""C1 = (R1 + feed-forward net + recurrent net) / 3, walk-forward. Nets and settings are the frozen 26 Dec ones.

Conventions. Day numbers index the panel's weekday sessions. A row dated t has its outcome on t+1.
A refit at session f may use rows with t+1 <= f, i.e. t <= f-1 (the same rule as R1 in imrl.roughness.model).
Nets: validation = the last 70 sessions of those rows (t = f-70 .. f-1); training = 64 <= t <= f-72, so that every
training outcome comes before the first validation session (the 26 Dec script leaves the same one-day gap).
"""
from __future__ import annotations

import ctypes
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"
import hashlib
import importlib.util
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import numpy as np

HERE = Path(__file__).resolve().parent
LEDGER = HERE.parent / "ledger.jsonl"
DB = "C:/Users/Drupad/AppData/Local/Temp/claude/s/195818588389/scratchpad/frozen.duckdb"
NN_FILE = HERE.parent / "c1_frozen_nn.py"
NN_SHA = "5433fba29b66fbd0ac4f13720d648dad22079abbc8b59f26373c3a1d4954695a"
SEEN = (date(2021, 11, 8), date(2026, 12, 11))
STEP_A = (date(2015, 11, 2), date(2021, 11, 4))
SEQ, VAL, FIRST_DAY, REFIT = 22, 70, 64, 63
MLP = dict(kind="mlp", hid=64, seeds=2, ep=10)
GRU = dict(kind="gru", hid=32, seeds=1, ep=5)
N_MLP, N_GRU, N_GRU_VAL = 250_000, 130_000, 30_000


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetCurrentProcess.restype = ctypes.c_void_p
_k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
assert _k32.SetPriorityClass(_k32.GetCurrentProcess(), 0x40), "could not set Idle priority"


def free_commit_gb() -> float:
    class M(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tc", "ac", "tv", "av", "ax")]
    m = M(); m.n = ctypes.sizeof(M); _k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ac / 2**30


def peak_gb() -> float:
    class P(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("pf", ctypes.c_ulong)] + [(k, ctypes.c_size_t) for k in ("pws", "ws", "a", "b", "c", "d", "page", "ppage")]
    p = P(); p.cb = ctypes.sizeof(P); f = _k32.K32GetProcessMemoryInfo; f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    f(_k32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.ppage / 2**30


def wait_for_memory(need: float = 1.5) -> None:
    """Leave room for the user's other programs: pause while the machine has little memory left."""
    while (g := free_commit_gb()) < need:
        print(f"  paused: only {g:.1f} GB free", flush=True); time.sleep(30)


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_fit():
    assert sha(NN_FILE) == NN_SHA, "frozen net code changed"
    spec = importlib.util.spec_from_file_location("c1_frozen_nn", NN_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fit


def append_ledger(rec: dict) -> None:
    with open(LEDGER, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ data
COLS = {"price_bars": "instrument_id, obs_date, source_id, high, low, close, turnover",
        "cm_bar_extras": "instrument_id, obs_date, source_id, symbol, series, isin",
        "returns_daily": "instrument_id, obs_date, source_id, base_close, ret_log, quality"}


def connect(window: tuple[date, date], corrupt_after: date | None = None, seed: int = 0):
    """Frozen copy, read-only, with the three base tables shadowed by temp copies limited in SQL to `window`
    (and to the stocks, two indices and columns the panel reads).

    `corrupt_after`: replace every price, volume and return after that session with noise (leakage tests)."""
    con = duckdb.connect(DB, read_only=True, config={"threads": 2, "memory_limit": "1GB"})
    con.execute(f"SET temp_directory = '{(HERE / '_duck_tmp').as_posix()}'")
    for t, cols in COLS.items():
        expr = cols
        if corrupt_after is not None:
            con.execute("SELECT setseed(?)", [0.1 + seed / 100])
            late = f"obs_date > DATE '{corrupt_after}'"
            if t == "price_bars":      # low first, then high from the same noisy low
                expr = f"""instrument_id, obs_date, source_id, CASE WHEN {late} THEN lo * (1.001 + 0.3*random()) ELSE high END AS high,
                    CASE WHEN {late} THEN lo ELSE low END AS low, CASE WHEN {late} THEN 50 + 500*random() ELSE close END AS close,
                    CASE WHEN {late} THEN exp(17 + 5*random()) ELSE turnover END AS turnover"""
            elif t == "returns_daily":
                expr = cols.replace("ret_log", f"CASE WHEN {late} THEN 0.4*(random()-0.5) ELSE ret_log END AS ret_log")
        src = f"(SELECT {cols}{', 50 + 500*random() AS lo' if corrupt_after is not None and t == 'price_bars' else ''} FROM frozen.main.{t})"
        con.execute(f"""CREATE TEMP TABLE {t} AS SELECT {expr} FROM {src} WHERE obs_date BETWEEN ? AND ?
                        AND (instrument_id LIKE 'NSE:EQ:%' OR instrument_id IN ('NSE_IDX:NIFTY_50', 'NSE_IDX:NIFTY_500'))""", list(window))
        lo, hi = con.execute(f"SELECT min(obs_date), max(obs_date) FROM temp.{t}").fetchone()
        assert window[0] <= lo and hi <= window[1]
    return con


KEEP = ("log_med60", "y_next", "tr_next", "r1_valid", "target_valid", "traded_next", "is_locked_next")


def build(window, path: Path, corrupt_after=None, seed=0) -> None:
    """Build the package's panel in date slices (its fetch is the memory peak), add the day x stock grids, save to disk."""
    from datetime import timedelta
    from imrl.roughness import features as F

    wait_for_memory(2.5)
    con = connect(window, corrupt_after, seed)
    parts = []; n_slices = 4; step = (window[1] - window[0]).days // n_slices + 1
    for q in range(n_slices):
        a = window[0] + timedelta(days=q * step); b = min(window[1], a + timedelta(days=step - 1))
        r = F.build_panel(con, start_date=a, end_date=b, max_data_date=window[1], include_calendar=False)
        ses = r["sessions"]
        if r["n"]:
            day = {d: i for i, d in enumerate(ses)}
            parts.append(dict(t=np.array([day[d] for d in r["session_date"]], np.int32),
                              t_out=np.array([-1 if d is None else day[d] for d in r["next_session"]], np.int32),
                              iid=np.array(r["instrument_id"]).astype("U24"), X=np.column_stack([r[c] for c in F.R1_COLS]), **{k: r[k] for k in KEEP}))
        del r
    p = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    del parts
    assert window[0] <= ses[0] and ses[-1] <= window[1] and (np.diff(p["t"]) >= 0).all()
    assert np.array_equal(p["r1_valid"], np.isfinite(p["X"]).all(1))
    names, p["j"] = np.unique(p.pop("iid"), return_inverse=True)
    p["j"] = p["j"].astype(np.int32); ids = {k: i for i, k in enumerate(names.tolist())}
    # CASE guards: DuckDB's GREATEST/LEAST skip NULLs, so an unguarded clip turns a missing value into -4 or -3.
    # Same definitions as inputs 1, 5-6 (before the split into fall and rise) and 7, on every session of the stock.
    w = "PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW"
    rows = con.execute(f"""WITH b AS (
          SELECT b.instrument_id, b.obs_date,
                 CASE WHEN b.low > 0 AND b.high > 0 THEN ln(ln(GREATEST(b.high / b.low, 1.002))) END AS l,
                 CASE WHEN b.turnover > 0 THEN ln(b.turnover) END AS v,
                 CASE WHEN r.quality = 'validated' AND abs(r.ret_log) < 0.6 THEN r.ret_log END AS r
          FROM _eq_bars b LEFT JOIN _eq_ret r USING (instrument_id, obs_date)),
        m AS (SELECT *, CASE WHEN count(l) OVER ({w}) >= 15 THEN avg(l) OVER ({w}) END AS l21,
                        CASE WHEN count(v) OVER ({w}) >= 15 THEN avg(v) OVER ({w}) END AS v21 FROM b)
        SELECT instrument_id, obs_date, l, CASE WHEN r IS NOT NULL AND l21 IS NOT NULL THEN LEAST(GREATEST(r / exp(l21), -4.0), 4.0) END AS z,
               CASE WHEN v IS NOT NULL AND v21 IS NOT NULL THEN LEAST(GREATEST(v - v21, -3.0), 3.0) END AS vs FROM m""").fetchnumpy()
    G = np.full((3, len(ses), len(ids)), np.nan)
    jj = np.array([ids.get(k, -1) for k in rows.pop("instrument_id")])
    sd = np.array(ses, dtype="datetime64[D]"); dd = rows.pop("obs_date").astype("datetime64[D]")
    tt = np.searchsorted(sd, dd); tt[(tt >= len(sd)) | (sd[np.minimum(tt, len(sd) - 1)] != dd)] = -1
    k = (jj >= 0) & (tt >= 0)
    for g, c in enumerate(("l", "z", "vs")):
        G[g, tt[k], jj[k]] = np.ma.filled(rows[c].astype(np.float64), np.nan)[k]
    mk = dict(con.execute("SELECT obs_date, mkt_L_1 FROM _mkt_feat").fetchall())
    con.close()
    mlr = np.array([np.nan if mk.get(d) is None else mk[d] for d in ses], dtype=np.float64)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, G=G, mlr=mlr, sessions=sd, names=names, **p); os.replace(tmp, path)
    print(f"built {path.name}: {len(p['t']):,} rows, {len(ses)} sessions, {len(ids)} stocks, peak {peak_gb():.2f} GB", flush=True)


def load(path: Path) -> dict:
    """Panel from disk, in the form the package's functions expect."""
    from imrl.roughness import features as F

    with np.load(path) as z:
        p = {k: z[k] for k in z.files}
    ses = p["sessions"].astype(object); p["sessions"] = ses.tolist(); p["n"] = len(p["t"])
    p["session_date"] = ses[p["t"]]; p["next_session"] = np.append(ses, None)[p["t_out"]]      # t_out = -1 gives None
    p["instrument_id"] = p.pop("names").astype(object)[p["j"]]
    for i, c in enumerate(F.R1_COLS):
        p[c] = p["X"][:, i]
    p["results_next"] = p["results_today"] = np.zeros(p["n"])
    return p


# ------------------------------------------------------------------ nets
def fit_nets(D: dict, tr: np.ndarray, va: np.ndarray, te: np.ndarray, mkt_last: int | None, threads: int = 2) -> dict:
    """One fit of both nets. tr, va, te are row numbers. D holds X, y, t, j, G, mlr.

    mkt_last: last session used to standardise the market series; None = whole sample, as in the 26 Dec script."""
    import torch

    torch.set_num_threads(threads)
    fit = frozen_fit()
    X, y, t, j, G, mlr = (D[k] for k in ("X", "y", "t", "j", "G", "mlr"))
    mu, sd = X[tr].mean(0), X[tr].std(0)
    ym, ys = y[tr].mean(), y[tr].std()
    N = lambda k: ((X[k] - mu) / sd).astype(np.float32)
    rg = np.random.default_rng(0)
    s = tr[rg.choice(len(tr), min(N_MLP, len(tr)), False)]
    t0 = time.time()
    mlp = ym + ys * fit(N(s), (y[s] - ym) / ys, N(va), (y[va] - ym) / ys, N(te), **MLP)
    t1 = time.time()
    m = mlr if mkt_last is None else mlr[: mkt_last + 1]
    mm = (mlr - np.nanmean(m)) / np.nanstd(m)

    def sq(k):
        out = np.empty((len(k), SEQ, 4), np.float32)
        for q, back in enumerate(range(SEQ - 1, -1, -1)):
            d = t[k] - back
            out[:, q, 0] = (G[0, d, j[k]] - ym) / ys
            out[:, q, 1], out[:, q, 2], out[:, q, 3] = G[1, d, j[k]], G[2, d, j[k]], mm[d]
        return np.nan_to_num(out, copy=False)

    s2 = s[:N_GRU]
    v2 = va[rg.choice(len(va), min(N_GRU_VAL, len(va)), False)]
    gru = ym + ys * fit(sq(s2), (y[s2] - ym) / ys, sq(v2), (y[v2] - ym) / ys, sq(te), **GRU)
    return dict(mlp=mlp, gru=gru, sec_mlp=t1 - t0, sec_gru=time.time() - t1, n_train=len(tr), n_val=len(va), n_pred=len(te),
                scale=dict(mu=mu, sd=sd, ym=ym, ys=ys, mm=float(np.nanmean(m)), ms=float(np.nanstd(m))))


def split(t: np.ndarray, t_out: np.ndarray, ok: np.ndarray, f: int, leak: int = 0):
    """Training and validation rows for a refit at session f. leak > 0 is the tests' positive control only."""
    known = ok & (t_out >= 0) & (t_out <= f + leak) & (t >= FIRST_DAY)
    tr = np.flatnonzero(known & (t <= f + leak - VAL - 2))
    va = np.flatnonzero(known & (t >= f + leak - VAL))
    return tr, va


def one_refit(p: dict, f: int, last: int, leak: int = 0) -> dict:
    """Refit both nets at session f and forecast every row with complete inputs from f to last."""
    t = p["t"]; t0 = time.time()
    tr, va = split(t, p["t_out"], p["target_valid"], f, leak)
    te = np.flatnonzero(p["r1_valid"] & (t >= f) & (t <= last))
    D = dict(X=p["X"], y=p["y_next"], t=t, j=p["j"], G=p["G"], mlr=p["mlr"])
    r = fit_nets(D, tr, va, te, int(t[tr].max()))
    return dict(f=f, last=last, te=te, sec=time.time() - t0, last_train_outcome=int(p["t_out"][tr].max()), last_val_outcome=int(p["t_out"][va].max()), **r)


def blocks_for(p: dict, score_start: date, score_end: date) -> list[tuple[int, int]]:
    """R1's own refit schedule (imrl.roughness.model.run_walkforward): every 63 sessions that have a scored row."""
    ses = np.array(p["sessions"], dtype=object); inw = np.append((ses >= score_start) & (ses <= score_end), False)
    u = np.unique(p["t"][p["target_valid"] & inw[p["t_out"]]])
    return [(int(u[b]), int(u[min(b + REFIT, len(u)) - 1])) for b in range(0, len(u), REFIT)]


def r1_walk(p, layer, a, b):
    from imrl.roughness import model as M
    return M.run_walkforward(p, layer, score_start=a, score_end=b, refit_every=REFIT, min_scored_for_pools=125)


def pools_for(p: dict, yhat: np.ndarray, blocks, min_scored: int = 125):
    """80% band and p_double for any forecast, refreshed on R1's schedule from errors already known at the refit."""
    from imrl.roughness import model as M

    n = p["n"]; p10 = np.full(n, np.nan); p90 = p10.copy(); pd = p10.copy(); z = np.zeros(n)
    done = 0
    first = blocks[0][0]
    for f, l in blocks:
        if done >= min_scored:
            e = p["target_valid"] & np.isfinite(yhat) & (p["t"] >= first) & (p["t_out"] >= 0) & (p["t_out"] <= f)
            pl = M.ErrorPools.fit(p["next_session"][e], yhat[e], p["L_21"][e], p["y_next"][e] - yhat[e], z[e], z[e],
                                  as_of_date=p["sessions"][f])
            b = p["r1_valid"] & np.isfinite(yhat) & (p["t"] >= f) & (p["t"] <= l)
            p10[b], p90[b], pd[b], _ = pl.predict(yhat[b], p["L_21"][b], z[b], z[b])
        done += REFIT
    return p10, p90, pd


def score(p: dict, F: dict, mask: np.ndarray, blocks) -> dict:
    """F: forecasts by name (har, r1, mlp, gru, c1). Every comparison on the same rows."""
    from imrl.roughness import evaluate as E, score as S

    k = mask.copy()
    for v in F.values():
        k &= np.isfinite(v)
    assert k.sum() == mask.sum(), f"{mask.sum() - k.sum()} scored rows lack a forecast"
    y, d, nd = p["y_next"], p["session_date"], p["next_session"]
    c = lambda a, b: S.daily_mse_comparison(y[k], F[a][k], F[b][k], d[k], lags=10)
    q = lambda a, b: S.qlike_comparison(y[k], F[a][k], F[b][k], d[k], nd[k], lags=10)
    out = {"n_rows": int(k.sum()), "n_sessions": len(set(d[k])),
           "c1_vs_r1": c("c1", "r1"), "mlp_vs_r1": c("mlp", "r1"), "gru_vs_r1": c("gru", "r1"), "r1_vs_har": c("r1", "har"),
           "c1_vs_har": c("c1", "har"), "qlike_c1_vs_r1": q("c1", "r1"), "qlike_mlp_vs_r1": q("mlp", "r1"),
           "qlike_gru_vs_r1": q("gru", "r1"), "qlike_r1_vs_har": q("r1", "har")}
    for a in ("c1", "mlp", "gru"):
        g = E.g6_slice_check(p, F[a], F["r1"], k)
        out[f"slices_{a}_vs_r1"] = g
    for a in ("r1", "c1"):
        lo, hi, pd = pools_for(p, F[a], blocks)
        out[f"calibration_{a}"] = S.calibration_metrics(y[k], F[a][k], p["L_21"][k], lo[k], hi[k], pd[k])
    x = out["c1_vs_r1"]
    out["gate_G1c"] = {"need": "loss_cut >= 0.5% and t >= 3.0", "loss_cut_pct": 100 * x["loss_cut_pct"], "t": x["t_stat"],
                       "passed": bool(x["loss_cut_pct"] >= 0.005 and x["t_stat"] >= 3.0)}
    return out


def refit_file(tag: str, f: int) -> Path:
    return HERE / f"{tag}_refit_{f:04d}.npz"


def fit_stage(tag: str, score_start: date, score_end: date) -> None:
    """One refit after another; each saved at once, so a stop part-way loses nothing. Prints no loss."""
    p = load(HERE / f"_{tag}_panel.npz"); blocks = blocks_for(p, score_start, score_end); me = sha(__file__)
    print(f"{tag}: {len(blocks)} refits", flush=True)
    for f, last in blocks:
        path = refit_file(tag, f)
        if path.exists():
            with np.load(path) as z:
                assert str(z["code"]) == me and int(z["last"]) == last, f"{path.name} comes from other code"
            print(f"  {path.name} already saved", flush=True); continue
        wait_for_memory(); r = one_refit(p, f, last)
        info = {k: v for k, v in r.items() if k not in ("te", "mlp", "gru")}; info["refit_session"] = str(p["sessions"][f])
        info["scale"] = {k: np.asarray(v).tolist() for k, v in info["scale"].items()}
        tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, te=r["te"], mlp=r["mlp"], gru=r["gru"], last=last, code=me, info=json.dumps(info)); os.replace(tmp, path)
        print(f"  refit {info['refit_session']} train {r['n_train']:,} val {r['n_val']:,} forecast {r['n_pred']:,} {r['sec_mlp']:.0f}s + {r['sec_gru']:.0f}s, peak {peak_gb():.2f} GB", flush=True)
    print(f"{tag}: every refit saved, no loss computed", flush=True)


def score_stage(tag: str, score_start: date, score_end: date, before_loss=None) -> dict:
    """Assemble the saved forecasts, check them, and only then compute the loss."""
    p = load(HERE / f"_{tag}_panel.npz"); blocks = blocks_for(p, score_start, score_end); me = sha(__file__)
    r1, r0 = (r1_walk(p, l, score_start, score_end) for l in ("R1", "R0"))
    mask = r1["score_mask"] & r0["score_mask"]; ses = len(set(p["t"][mask]))
    noret = int((~np.isfinite(p["G"][1][p["t"][mask], p["j"][mask]])).sum())
    mlp = np.full(p["n"], np.nan); gru = mlp.copy(); info = []
    for f, last in blocks:
        with np.load(refit_file(tag, f)) as z:
            assert str(z["code"]) == me and int(z["last"]) == last
            mlp[z["te"]], gru[z["te"]] = z["mlp"], z["gru"]; info.append(json.loads(str(z["info"])))
    F = dict(har=r0["y_hat"], r1=r1["y_hat"], mlp=mlp, gru=gru, c1=(r1["y_hat"] + mlp + gru) / 3)
    for v in F.values():
        assert np.isfinite(v[mask]).all()
    for r in info:
        assert r["last_train_outcome"] < r["last_val_outcome"] <= r["f"]
    np.savez_compressed(HERE / f"{tag}_forecasts.npz", session=p["session_date"][mask].astype("datetime64[D]"),
                        instrument=p["instrument_id"][mask].astype(str), y=p["y_next"][mask], **{k: v[mask] for k, v in F.items()})
    print(f"{tag}: sessions {p['sessions'][0]}..{p['sessions'][-1]} | scored rows {mask.sum():,} on {ses} sessions | {len(blocks)} refits | "
          f"rows with no validated return {noret} | all forecasts present, no loss computed yet", flush=True)
    if before_loss:
        before_loss(ses)
    out = score(p, F, mask, blocks)
    sec = [r["sec"] for r in info]
    out.update(tag=tag, n_refits=len(blocks), rows_no_validated_return=noret, sec_per_refit=dict(mean=float(np.mean(sec)), max=max(sec)),
               refits=info, c1lib_sha256=me, frozen_nn_sha256=NN_SHA)
    (HERE / f"{tag}_result.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def show(o: dict) -> None:
    f = lambda d: f"{100*d['loss_cut_pct']:+.2f}% (t {d['t_stat']:+.2f})"
    print(f"GATE G1c: {o['gate_G1c']}")
    for k in ("c1_vs_r1", "mlp_vs_r1", "gru_vs_r1", "r1_vs_har", "c1_vs_har"):
        print(f"  {k:12s} {f(o[k])}  daily loss {o[k]['mse_cand_daily']:.5f} vs {o[k]['mse_base_daily']:.5f}  R2 {o[k]['r2_cand_equal_row']:.4f} vs {o[k]['r2_base_equal_row']:.4f}")
    for k in ("qlike_c1_vs_r1", "qlike_mlp_vs_r1", "qlike_gru_vs_r1", "qlike_r1_vs_har"):
        print(f"  {k} {o[k]['qlike_diff']:+.5f} (t {o[k]['qlike_t_stat']:+.2f})")
    for a in ("c1", "mlp", "gru"):
        s = o[f"slices_{a}_vs_r1"]
        print(f"  {a} by year", {y: f(v) + f" n={v['n_sessions']}" for y, v in s["by_year"].items()}, "| turnover", {y: f(v) for y, v in s["by_turnover_tertile"].items()}, s["passes"])
    for a in ("r1", "c1"):
        print(f"  calibration {a}", {k: round(v, 4) for k, v in o[f"calibration_{a}"].items()})
    print(f"  rows {o['n_rows']:,} sessions {o['n_sessions']} refits {o['n_refits']} sec/refit {o['sec_per_refit']}")
