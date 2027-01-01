"""H30 (research/2027-01-01_year_end/PROTOCOL.md): data, inputs, models and backtest.

Rows are weekday sessions, columns NSE:EQ instruments (one per ISIN). t = signal close, t+1 = trade close.
The sealed holdout (anything after DEV_CUTOFF) is refused by load_panel()."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

if os.name == "nt":                                    # the owner's machine is short of memory: always run at Idle priority
    import ctypes
    _k = ctypes.windll.kernel32
    _k.GetCurrentProcess.restype = ctypes.c_void_p
    _k.SetPriorityClass(ctypes.c_void_p(_k.GetCurrentProcess()), 0x40)

import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
W = STUDY.parents[1]
sys.path.insert(0, str(W / "python"))

from imrl.alpha import costs as cm                     # noqa: E402
from imrl.patterns.stats import ols                    # noqa: E402

DB = "C:/Users/Drupad/AppData/Local/Temp/claude/s/195818588389/scratchpad/frozen.duckdb"
LEDGER = STUDY / "ledger.jsonl"
CACHE = HERE / "cache"

DEV_CUTOFF = date(2021, 12, 31)                        # the one cutoff of the development stage
HOLDOUT_END = date(2026, 12, 24)
HOLDOUT_START = date(2022, 1, 1)
# Special sessions absent from the stock tables (none before 2022). The published previous close of the next session is
# the absent session's close, so returns_daily alone would lose that day.
ABSENT_SESSIONS = (date(2023, 11, 12), date(2024, 1, 20), date(2024, 3, 2), date(2024, 5, 18), date(2025, 2, 1), date(2026, 2, 1))

LAG = 1                                                # trade at the close of t+1
H_TGT = 22                                             # outcome runs from close t+1 to close t+22
STEP = 5                                               # training rows: every 5th session
SEEDS = 5
PENALTIES = (1, 10, 100, 1000, 10000)                  # x rows/1000
MAX_TREES, LR, DEPTH, BINS, MIN_LEAF, L2 = 300, 0.05, 3, 64, 200, 10.0

INPUTS = ["mom_12_1", "mom_6_1", "ret_21", "ret_5", "high_252", "vol_21", "vol_60", "vol_252", "beta_250", "resvol_250",
          "maxret_21", "log_turnover_60", "turnover_shock", "trades_shock", "trade_size", "amihud_60", "overnight_21",
          "intraday_21", "range_trend", "skew_60"]


# ------------------------------------------------------------------ sealed-holdout guard and loading

class HoldoutSealed(RuntimeError):
    pass


def check_open(end: date, open_holdout: bool, variant: str | None, ledger: Path = LEDGER) -> None:
    """Any end date after DEV_CUTOFF needs open_holdout=True AND a ledger line
    {"event": "holdout_open", "hypothesis": "H30", "variant": "<A|B|C>"} for that variant."""
    if end <= DEV_CUTOFF:
        return
    if not open_holdout:
        raise HoldoutSealed(f"data after {DEV_CUTOFF} is sealed (asked for {end})")
    lines = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines() if x.strip()] if ledger.exists() else []
    hits = [x for x in lines if x.get("event") == "holdout_open" and x.get("hypothesis") == "H30"]
    if len(hits) != 1 or variant not in ("A", "B", "C") or hits[0].get("variant") != variant:
        raise HoldoutSealed(f"ledger needs exactly one holdout_open entry for H30 naming variant {variant}; found {hits}")


def protocol_hash_ok() -> bool:
    got = hashlib.sha256((STUDY / "PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return any(json.loads(x).get("sha256_lf") == got for x in LEDGER.read_text(encoding="utf-8").splitlines() if x.strip())


@dataclass
class Panel:
    dates: np.ndarray              # (T,) datetime64[D], weekday sessions
    ids: np.ndarray                # (N,)
    r: np.ndarray                  # chained log return, NaN = none (flagged = 0)
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray                  # raw close, NaN = no bar
    v: np.ndarray                  # traded value, rupees
    n: np.ndarray                  # number of trades
    bench: np.ndarray              # Nifty 500 chained log return
    flag: np.ndarray               # bool: a flagged return was set to 0
    nores: np.ndarray              # bool: bar but no return row although the name had an earlier bar
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.C = np.cumsum(np.nan_to_num(self.r).astype(float), 0)      # adjusted log price, carried forward

    FIELDS = ("dates", "ids", "r", "o", "h", "l", "c", "v", "n", "bench", "flag", "nores")

    def truncated(self, t: int) -> "Panel":
        return Panel(*[getattr(self, f) if f == "ids" else getattr(self, f)[:t + 1].copy() for f in self.FIELDS])


def load_panel(end: date = DEV_CUTOFF, open_holdout: bool = False, variant: str | None = None, use_cache: bool = True) -> Panel:
    check_open(end, open_holdout, variant)
    f = CACHE / f"panel_{end}.npz"
    if use_cache and f.exists():
        z = np.load(f, allow_pickle=False)
        p = Panel(*[z[k] for k in Panel.FIELDS], meta=json.loads(str(z["meta"])))
    else:
        p = _query_panel(end)
        CACHE.mkdir(exist_ok=True)
        np.savez(f, **{k: getattr(p, k) for k in Panel.FIELDS}, meta=json.dumps(p.meta))
    if p.dates.max() > np.datetime64(end):
        raise HoldoutSealed("panel holds dates after the cutoff")
    return p


def _query_panel(end: date) -> Panel:
    import duckdb
    CACHE.mkdir(exist_ok=True)
    con = duckdb.connect(DB, read_only=True, config={"threads": 2, "memory_limit": "1GB", "temp_directory": str(CACHE / "duck_tmp")})
    con.execute("""
        CREATE TEMP TABLE j AS
        WITH p AS (SELECT instrument_id, obs_date, source_id, open, high, low, close, turnover FROM price_bars
                   WHERE obs_date <= $cut AND instrument_id LIKE 'NSE:EQ:INE%'),
             x AS (SELECT instrument_id, obs_date, source_id, trades FROM cm_bar_extras
                   WHERE obs_date <= $cut AND series = 'EQ'),
             r AS (SELECT instrument_id, obs_date, source_id, ret_log, quality, ca_factor, prev_close_adjusted FROM returns_daily
                   WHERE obs_date <= $cut AND instrument_id LIKE 'NSE:EQ:INE%'),
             m AS (SELECT p.instrument_id, p.obs_date, p.open, p.high, p.low, p.close, p.turnover, x.trades::DOUBLE AS trades,
                          r.ret_log, (r.quality IS NOT NULL AND r.quality != 'validated')::INT AS flagged,
                          (r.ca_factor IS NOT NULL OR coalesce(r.prev_close_adjusted, false))::INT AS ca
                   FROM p JOIN x USING (instrument_id, obs_date, source_id) LEFT JOIN r USING (instrument_id, obs_date)
                   QUALIFY row_number() OVER (PARTITION BY p.instrument_id, p.obs_date
                           ORDER BY p.source_id = 'nse_cm_bhavcopy' DESC, r.source_id = p.source_id DESC NULLS LAST) = 1)
        SELECT (dense_rank() OVER (ORDER BY instrument_id) - 1)::INT AS ii, (dense_rank() OVER (ORDER BY obs_date) - 1)::INT AS di, *
        FROM m""", {"cut": end})
    days = np.array([x[0] for x in con.execute("SELECT DISTINCT obs_date FROM j ORDER BY 1").fetchall()], "datetime64[D]")
    ids = np.array([x[0] for x in con.execute("SELECT DISTINCT instrument_id FROM j ORDER BY 1").fetchall()])
    b = con.execute("""SELECT obs_date AS d, ret_log FROM returns_daily WHERE obs_date <= $cut
                       AND instrument_id = 'NSE_IDX:NIFTY_500' AND quality = 'validated'""", {"cut": end}).fetchnumpy()
    T, N = len(days), len(ids)

    def grid(k):                                                           # one column at a time, to stay small in memory
        a = con.execute(f"SELECT ii, di, {k} AS x FROM j").fetchnumpy()
        m = np.full((T, N), np.nan)
        m[np.asarray(a["di"]), np.asarray(a["ii"])] = np.ma.filled(np.ma.asarray(a["x"], float), np.nan)
        return m

    G = {k: grid(k) for k in ("open", "high", "low", "close", "turnover", "trades", "ret_log")}
    flag, ca = grid("flagged") == 1, grid("ca") == 1
    con.close()
    bar = np.isfinite(G["close"])
    ret = np.where(flag, 0.0, G["ret_log"])
    gap = bridge_absent(ret, G["close"], ca | flag, days, [x for x in ABSENT_SESSIONS if x <= end])
    seen = np.cumsum(bar, 0) > 1
    nores = bar & seen & np.isnan(ret)
    br = np.full(T, np.nan)
    pos = np.searchsorted(days, np.asarray(b["d"]).astype("datetime64[D]"))   # an index date without stock bars joins the next one
    for i, x in zip(pos, np.ma.filled(np.ma.asarray(b["ret_log"], float), np.nan)):
        if i < T and np.isfinite(x):
            br[i] = x if np.isnan(br[i]) else br[i] + x
    wk = ((days.astype(int) + 3) % 7) < 5                                  # 1970-01-01 was a Thursday (Monday = 0)
    r2, b2, fl2, nr2 = weekday_chain(ret, br, flag, nores, wk)
    low = [str(days[t]) for t in range(1, T) if np.isfinite(ret[t]).sum() < 0.5 * bar[t].sum()]
    meta = {"end": str(end), "weekend_sessions": [str(x) for x in days[~wk]], "flagged": int(flag.sum()),
            "bars_without_return": int(nores.sum()), "sessions_with_under_half_returns": low, "absent_sessions": gap}
    g = lambda k: G[k][wk]
    return Panel(days[wk], ids, r2, g("open"), g("high"), g("low"), g("close"), g("turnover"), g("trades"), b2, fl2, nr2, meta)


def bridge_absent(ret, close, skip, days, absent) -> dict:
    """In place: on the first session after each absent one, use the close-to-close log return from the last session before it.
    Left as in returns_daily (and counted): corporate-action or flagged rows, and gaps above 25% between the two
    (an ex-date inside the gap). Names without a bar on both sides are untouched."""
    out = {}
    for d in absent:
        t = int(np.searchsorted(days, np.datetime64(d)))
        if t == 0 or t >= len(days) or days[t] == np.datetime64(d):
            continue
        cc = np.log(close[t] / close[t - 1])
        both = np.isfinite(cc)
        ok = both & ~skip[t] & ~(np.abs(cc - ret[t]) > 0.25)
        ret[t, ok] = cc[ok]
        out[str(d)] = [int(ok.sum()), int((both & ~ok).sum())]             # bridged, left alone
    return out


def weekday_chain(ret, bench, flag, nores, wk):
    """Drop weekend rows, adding their returns to the next weekday session so that none is lost."""
    grp = np.searchsorted(np.flatnonzero(wk), np.arange(len(wk)))          # weekday row that absorbs each row
    keep = grp < wk.sum()
    K = int(wk.sum())

    def add(x):
        x2 = x.reshape(len(wk), -1)
        s, n = np.zeros((K, x2.shape[1])), np.zeros((K, x2.shape[1]), int)
        np.add.at(s, grp[keep], np.nan_to_num(x2[keep]))
        np.add.at(n, grp[keep], np.isfinite(x2[keep]))
        return np.where(n > 0, s, np.nan).reshape((K,) + x.shape[1:])

    def either(x):
        s = np.zeros((K, x.shape[1]), int)
        np.add.at(s, grp[keep], x[keep])
        return s > 0
    return add(ret), add(bench), either(flag), either(nores)


# ------------------------------------------------------------------ universe and inputs (rows <= t only)

def _win(x, t, a, b=0):
    """Rows (t-a, t-b]."""
    return x[max(0, t - a + 1):max(0, t - b + 1)]


def universe(p: Panel, t: int) -> np.ndarray:
    """Column indices: EQ bar and close >= Rs 20 at t, >= 50 of 60 sessions present, median turnover >= Rs 5 crore."""
    v = _win(p.v, t, 60)
    here = np.flatnonzero(p.c[t] >= 20)
    v = v[:, here]
    here, v = here[np.isfinite(v).sum(0) >= 50], v[:, np.isfinite(v).sum(0) >= 50]
    return here[np.nanmedian(v, 0) >= 5e7] if here.size else here


def _stat(w, need, fn):
    n = np.isfinite(w).sum(0)
    ok = n >= need
    out = np.full(w.shape[1], np.nan)
    if ok.any():
        out[ok] = fn(w[:, ok])
    return out


def raw_inputs(p: Panel, t: int, u: np.ndarray) -> np.ndarray:
    """(len(u), 20) unranked inputs; NaN = missing. Coverage follows alpha/signals.py: 90% of a window's sessions,
    50 of 60, 200 of 250."""
    f = {}
    r252 = _win(p.r, t, 252)[:, u]
    r60, r21 = _win(p.r, t, 60)[:, u], _win(p.r, t, 21)[:, u]
    ssum = lambda a, b: _stat(_win(p.r, t, a, b)[:, u], 0.9 * (a - b), lambda w: np.nansum(w, 0))
    sd = lambda w: np.nanstd(w, 0, ddof=1)
    f["mom_12_1"], f["mom_6_1"], f["ret_21"], f["ret_5"] = ssum(252, 21), ssum(126, 21), ssum(21, 0), ssum(5, 0)

    def high(w):
        path = np.cumsum(np.nan_to_num(w), 0)
        return path[-1] - np.maximum(path.max(0), 0.0)
    f["high_252"] = _stat(r252, 0.9 * 252, high)
    f["vol_21"], f["vol_60"], f["vol_252"] = _stat(r21, 0.9 * 21, sd), _stat(r60, 50, sd), _stat(r252, 0.9 * 252, sd)
    y = _win(p.r, t, 250)[:, u]
    x = _win(p.bench, t, 250)[:, None]
    ok = np.isfinite(y) & np.isfinite(x)
    n = ok.sum(0)
    with np.errstate(all="ignore"):
        xm = np.where(ok, x, 0.0).sum(0) / n
        ym = np.where(ok, y, 0.0).sum(0) / n
        dx, dy = np.where(ok, x - xm, 0.0), np.where(ok, y - ym, 0.0)
        beta = (dx * dy).sum(0) / (dx * dx).sum(0)
        res = np.sqrt(((dy - beta * dx) ** 2).sum(0) / (n - 2))
    f["beta_250"], f["resvol_250"] = np.where(n >= 200, beta, np.nan), np.where(n >= 200, res, np.nan)
    f["maxret_21"] = _stat(r21, 0.9 * 21, lambda w: np.nanmax(w, 0))
    v60 = _win(p.v, t, 60)[:, u]
    f["log_turnover_60"] = np.log(_stat(v60, 50, lambda w: np.nanmedian(w, 0)))

    def shock(m):
        a = _stat(_win(m, t, 5)[:, u], 4, lambda w: np.nanmean(w, 0))
        b = _stat(_win(m, t, 65, 5)[:, u], 50, lambda w: np.nanmean(w, 0))
        return np.log(a / b)
    f["turnover_shock"], f["trades_shock"] = shock(p.v), shock(p.n)
    with np.errstate(all="ignore"):
        ts = v60 / _win(p.n, t, 60)[:, u]
        ts[~np.isfinite(ts)] = np.nan
        f["trade_size"] = np.log(ts[-1] / _stat(ts, 50, lambda w: np.nanmean(w, 0)))
        am = np.abs(r60) / v60
        am[~np.isfinite(am)] = np.nan
    f["amihud_60"] = _stat(am, 50, lambda w: np.nanmean(w, 0))
    o21, c21, r_21 = _win(p.o, t, 21)[:, u], _win(p.c, t, 21)[:, u], r21
    f["overnight_21"] = _stat(np.log(o21) - (np.log(c21) - r_21), 0.9 * 21, lambda w: np.nansum(w, 0))
    f["intraday_21"] = _stat(np.log(c21) - np.log(o21), 0.9 * 21, lambda w: np.nansum(w, 0))
    rg = np.log(_win(p.h, t, 252)[:, u]) - np.log(_win(p.l, t, 252)[:, u])
    mean = lambda w: np.nanmean(w, 0)
    f["range_trend"] = _stat(rg[-21:], 0.9 * 21, mean) - _stat(rg, 0.9 * 252, mean)

    def skew(w):
        z = w - np.nanmean(w, 0)
        with np.errstate(all="ignore"):
            return np.nanmean(z ** 3, 0) / np.nanmean(z ** 2, 0) ** 1.5
    f["skew_60"] = _stat(r60, 50, skew)
    X = np.column_stack([f[k] for k in INPUTS])
    X[~np.isfinite(X)] = np.nan
    return X


def rank01(x: np.ndarray) -> np.ndarray:
    """Ranks (ties averaged) scaled to [-0.5, 0.5]; missing = 0."""
    out = np.zeros(len(x))
    ok = np.isfinite(x)
    if ok.sum() > 1:
        out[ok] = (sps.rankdata(x[ok]) - 1) / (ok.sum() - 1) - 0.5
    return out


def inputs(p: Panel, t: int, u: np.ndarray | None = None):
    u = universe(p, t) if u is None else u
    R = raw_inputs(p, t, u)
    return u, np.column_stack([rank01(R[:, j]) for j in range(R.shape[1])]) if len(u) else np.zeros((0, len(INPUTS)))


def target(p: Panel, t: int, u: np.ndarray) -> np.ndarray:
    return rank01(p.C[t + H_TGT, u] - p.C[t + LAG, u])


# ------------------------------------------------------------------ dataset and refit schedule

@dataclass
class Data:
    X: np.ndarray
    y: np.ndarray
    s: np.ndarray                  # session index of each training row
    form: list                     # formation sessions
    FX: dict                       # formation -> (columns, inputs)
    refits: list                   # refit sessions


def month_ends(dates: np.ndarray) -> list[int]:
    m = dates.astype("datetime64[M]")
    return [int(i) for i in np.flatnonzero(m[1:] != m[:-1])] + [len(dates) - 1]


def refit_sessions(dates: np.ndarray, first_row: int) -> list[int]:
    """First session of each January and July with at least 12 months between the first and the last usable row date."""
    m = dates.astype("datetime64[M]")
    out = []
    for i in range(1, len(dates)):
        if m[i] != m[i - 1] and int(m[i].astype(int) % 12) in (0, 6):
            last = i - H_TGT - 1                       # newest s with s + 22 < i
            last -= last % STEP
            if last >= first_row and dates[last] >= dates[first_row] + np.timedelta64(365, "D"):
                out.append(i)
    return out


def build_data(p: Panel, form_from: date | None = None) -> Data:
    """form_from: first allowed trade date (holdout stage). A formation needs the next formation's trade session to exist."""
    T = len(p.dates)
    Xs, ys, ss = [], [], []
    for s in range(0, T - H_TGT, STEP):
        u, X = inputs(p, s)
        if len(u) >= 25:
            Xs.append(X); ys.append(target(p, s, u)); ss.append(np.full(len(u), s))
    s = np.concatenate(ss)
    refits = refit_sessions(p.dates, int(s[0]))
    me = [f for f in month_ends(p.dates) if f + LAG < T]
    form = [f for f, g in zip(me[:-1], me[1:]) if f >= refits[0] and (form_from is None or p.dates[f + LAG] >= np.datetime64(form_from))]
    nxt = dict(zip(me[:-1], me[1:]))
    form = [(f, nxt[f]) for f in form]
    used = sorted({max(r for r in refits if r <= f) for f, _ in form})
    return Data(np.concatenate(Xs).astype(np.float32), np.concatenate(ys), s, form, {f: inputs(p, f) for f, _ in form}, used)


def split(s: np.ndarray, refit: int):
    """Row masks: all usable rows; inner fit rows; validation rows (last 20% of dates, 22-session gap before them)."""
    use = s + H_TGT < refit
    ds = np.unique(s[use])
    v0 = ds[len(ds) - max(1, int(round(0.2 * len(ds))))]
    return use, use & (s + H_TGT < v0), use & (s >= v0)


# ------------------------------------------------------------------ models

def ridge_fit(X, y, lam):
    X = np.asarray(X, float)
    mx, my = X.mean(0), y.mean()
    Z = X - mx
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(X.shape[1]), Z.T @ (y - my))
    return w, my - mx @ w


def fit_ridge(X, y, tr, va, use):
    mse = []
    for k in PENALTIES:
        w, b = ridge_fit(X[tr], y[tr], k * tr.sum() / 1000)
        mse.append(float(np.mean((X[va] @ w + b - y[va]) ** 2)))
    k = PENALTIES[int(np.argmin(mse))]
    w, b = ridge_fit(X[use], y[use], k * use.sum() / 1000)
    return w, b, {"penalty": k, "val_mse": mse, "val_mse_zero": float(np.mean(y[va] ** 2))}


def codes(X) -> np.ndarray:
    """64 equal-width bins on [-0.5, 0.5]: the inputs are ranks, so these are quantile bins and nothing is estimated."""
    return np.clip(np.floor((np.asarray(X, float) + 0.5) * BINS), 0, BINS - 1).astype(np.int64)


def grow_tree(B, g, rows, feats):
    """One depth-3 tree on squared loss. B: (F, n) bin codes. Returns feature, bin (go left if code <= bin) and leaf
    values in heap order, plus the gain of each split. A node that cannot be split sends every row left."""
    nn = 2 ** DEPTH - 1
    feat, thr, gain = np.zeros(nn, np.int64), np.full(nn, BINS, np.int64), np.zeros(nn)
    gs, node = g[rows], np.zeros(len(rows), np.int64)
    Bs = [B[f][rows] for f in feats]
    for d in range(DEPTH):
        K, base = 2 ** d, 2 ** d - 1
        off = node * BINS
        HG, HN = np.empty((len(feats), K, BINS)), np.empty((len(feats), K, BINS))
        for j, b in enumerate(Bs):
            k = off + b
            HG[j] = np.bincount(k, gs, K * BINS).reshape(K, BINS)
            HN[j] = np.bincount(k, minlength=K * BINS).reshape(K, BINS)
        GL, NL = HG.cumsum(2), HN.cumsum(2)
        G, N = GL[:, :, -1:], NL[:, :, -1:]
        GR, NR = G - GL, N - NL
        sc = GL ** 2 / (NL + L2) + GR ** 2 / (NR + L2) - G ** 2 / (N + L2)
        sc[(NL < MIN_LEAF) | (NR < MIN_LEAF)] = -np.inf
        best = sc.transpose(1, 0, 2).reshape(K, -1)
        a = best.argmax(1)
        jf = np.zeros(K, np.int64)
        for q in range(K):
            if best[q, a[q]] > 0:
                jf[q] = a[q] // BINS
                feat[base + q], thr[base + q], gain[base + q] = feats[jf[q]], a[q] % BINS, best[q, a[q]]
        code = np.stack(Bs)[jf[node], np.arange(len(rows))]
        node = 2 * node + (code > thr[base + node])
    L = 2 ** DEPTH
    leaf = -np.bincount(node, gs, L) / (np.bincount(node, minlength=L) + L2)
    return feat, thr, leaf, gain


def tree_predict(B, tree):
    feat, thr, leaf, _ = tree
    n = np.arange(B.shape[1])
    node = np.zeros(B.shape[1], np.int64)
    for d in range(DEPTH):
        h = 2 ** d - 1 + node
        node = 2 * node + (B[feat[h], n] > thr[h])
    return leaf[node]


def boost(X, y, n_trees, rng, Xval=None):
    """Least-squares boosting. Returns (base, trees, staged validation predictions or None)."""
    B = codes(X).T.copy()
    BV = codes(Xval).T.copy() if Xval is not None else None
    n, F = len(y), X.shape[1]
    base = float(y.mean())
    pred = np.full(n, base)
    staged = np.empty((n_trees, len(Xval)), np.float32) if BV is not None else None
    pv = np.full(len(Xval), base) if BV is not None else None
    trees = []
    for m in range(n_trees):
        rows = np.sort(rng.permutation(n)[:n // 2])
        feats = np.sort(rng.permutation(F)[:F // 2])
        tr = grow_tree(B, pred - y, rows, feats)
        tr = (tr[0], tr[1], tr[2] * LR, tr[3])
        trees.append(tr)
        pred += tree_predict(B, tr)
        if BV is not None:
            pv += tree_predict(BV, tr)
            staged[m] = pv
    return base, trees, staged


def boost_predict(model, X):
    base, trees = model[0], model[1]
    B = codes(X).T
    return base + sum(tree_predict(B, t) for t in trees)


def fit_trees(X, y, tr, va, use, key):
    """Tree count: lowest validation MSE of the 5-seed average; then 5 seeds refitted on every usable row."""
    acc = 0.0
    for sd in range(SEEDS):
        acc = acc + boost(X[tr], y[tr], MAX_TREES, np.random.default_rng([key, sd, 0]), X[va])[2].astype(float)
    mse = ((acc / SEEDS - y[va][None]) ** 2).mean(1)
    k = int(np.argmin(mse)) + 1
    models = [boost(X[use], y[use], k, np.random.default_rng([key, sd, 1]))[:2] for sd in range(SEEDS)]
    imp = np.zeros(X.shape[1])
    for _, trees in models:
        for t in trees:
            np.add.at(imp, t[0], t[3])
    return models, {"n_trees": k, "val_mse": float(mse[k - 1]), "val_mse_zero": float(np.mean(y[va] ** 2)),
                    "val_mse_300": float(mse[-1]), "importance": (imp / max(imp.sum(), 1e-12)).tolist()}


def fit_refit(D: Data, refit: int, which=("A", "B"), y=None) -> dict:
    """Fit at one refit session and score every formation that uses it."""
    y = D.y if y is None else y
    use, tr, va = split(D.s, refit)
    later = [r for r in D.refits if r > refit]
    fs = [f for f, _ in D.form if f >= refit and (not later or f < later[0])]
    out = {"refit": refit, "rows": int(use.sum()), "max_row": int(D.s[use].max()), "scores": {k: {} for k in which}}
    if "A" in which:
        w, b, info = fit_ridge(D.X, y, tr, va, use)
        out["A"] = {**info, "weights": w.tolist()}
        for f in fs:
            out["scores"]["A"][f] = D.FX[f][1] @ w + b
    if "B" in which:
        ms, info = fit_trees(D.X, y, tr, va, use, refit)
        out["B"] = info
        for f in fs:
            out["scores"]["B"][f] = np.mean([boost_predict(m, D.FX[f][1]) for m in ms], 0)
    return out


def comparison_scores(D: Data) -> dict:
    """12-1 momentum, low 252-session volatility, closeness to the 52-week high: equal-weighted rank average."""
    j = {k: i for i, k in enumerate(INPUTS)}
    return {f: (X[:, j["mom_12_1"]] - X[:, j["vol_252"]] + X[:, j["high_252"]]) / 3 for f, (_, X) in D.FX.items()}


def blend(a: dict, b: dict) -> dict:
    return {f: (rank01(a[f]) + rank01(b[f])) / 2 for f in a}


# ------------------------------------------------------------------ portfolio

def cost_cfg() -> dict:
    import yaml
    return yaml.safe_load((W / "config" / "alpha.yaml").read_text(encoding="utf-8"))["costs"]


def side_rates(c: dict, vol, adv):
    """Buy and sell cost per rupee traded, per name."""
    i = cm.impact(c, vol, adv) + c["half_spread"]
    return cm.fees(c, "buy") + i, cm.fees(c, "sell") + i


def trade_cost(w_old: dict, w_new: dict, buy: dict, sell: dict):
    """(cost, one-way turnover) of moving from drifted weights w_old to w_new."""
    cost = to = 0.0
    for j in w_old.keys() | w_new.keys():
        d = w_new.get(j, 0.0) - w_old.get(j, 0.0)
        cost += d * buy[j] if d > 0 else -d * sell[j]
        to += abs(d) / 2
    return cost, to


def holdings(p: Panel, t: int, picks: np.ndarray, prev: set) -> np.ndarray:
    """Names held from the close of t+1: picks that trade that day and are not locked; a locked pick already held stays."""
    k = t + LAG
    traded = np.isfinite(p.c[k, picks])
    with np.errstate(invalid="ignore"):
        locked = p.h[k, picks] <= 1.0005 * p.l[k, picks]
    held = np.array([j in prev for j in picks], bool)
    return picks[traded & (~locked | held)]


def top_quintile(score: np.ndarray) -> np.ndarray:
    """Same rule as alpha/engine.quantile_labels: equal counts by rank, ties by order, label 5."""
    n = len(score)
    return (sps.rankdata(score, method="ordinal") - 1) * 5 // n + 1 == 5


def backtest(p: Panel, form: list, cols: dict, scores: dict, c: dict, drop_below: float | None = None) -> dict:
    """form: [(t, next t)]. Equal weights at the close of t+1, drifting to the close of next t+1. Costs are charged on
    traded weight including drift; the first purchase and the final sale are both charged. The universe pays nothing.
    drop_below: leave out name-months with a one-day simple return below this (sensitivity only)."""
    rec = {k: [] for k in ("gross", "uni", "cost", "ic", "to", "to_nodrift", "n", "n_uni", "skipped", "early_exit", "susp", "flag", "nores")}
    day_p, day_u, day_cost, held_log = [], [], [], []
    w_old, prev_p, prev_u, lastrate = {}, set(), set(), {}
    vol60 = lambda t, j: np.nanstd(_win(p.r, t, 60)[:, j], 0, ddof=1)
    adv60 = lambda t, j: np.nanmedian(_win(p.v, t, 60)[:, j], 0)
    for q, (t, t2) in enumerate(form):
        u, sc = cols[t], scores[t]
        a, b = t + LAG, t2 + LAG
        picks = u[top_quintile(sc)]
        hp, hu = holdings(p, t, picks, prev_p), holdings(p, t, u, prev_u)
        day = np.expm1(np.nan_to_num(p.r[a + 1:b + 1]))
        bad = day.min(0) < (-0.25 if drop_below is None else drop_below)
        rec["susp"].append(int(bad[hp].sum()))
        if drop_below is not None:
            hp, hu = hp[~bad[hp]], hu[~bad[hu]]
        rel = p.C[a:b + 1] - p.C[a]                                     # log value path of each name from the trade close
        gp, gu = np.expm1(rel[-1, hp]), np.expm1(rel[-1, hu])
        # cost rates at the signal date; a name without a fresh window keeps the last known rate
        need = np.array(sorted(set(hp.tolist()) | set(w_old)), int)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            br, sr = side_rates(c, vol60(t, need), adv60(t, need))
        for j, x, y in zip(need.tolist(), br, sr):
            if np.isfinite(x):
                lastrate[j] = (float(x), float(y))
        buy, sell = {j: lastrate[j][0] for j in need.tolist()}, {j: lastrate[j][1] for j in need.tolist()}
        w = {int(j): 1 / len(hp) for j in hp}
        cost, to = trade_cost(w_old, w, buy, sell)
        rec["to_nodrift"].append(cm.one_way_turnover(prev_p, set(w)))
        G = float(gp.mean())
        w_old = {int(j): (1 + g) / len(hp) / (1 + G) for j, g in zip(hp, gp)}
        last = 0.0
        if q == len(form) - 1:
            last = sum(v * lastrate[j][1] for j, v in w_old.items())     # final sale
        pos = {int(j): i for i, j in enumerate(u)}
        rec["gross"].append(G); rec["uni"].append(float(gu.mean())); rec["cost"].append(cost + last); rec["to"].append(to)
        rec["ic"].append(float(sps.spearmanr(sc[[pos[int(j)] for j in hu]], gu).statistic))
        rec["n"].append(len(hp)); rec["n_uni"].append(len(hu)); rec["skipped"].append(len(picks) - len(hp))
        rec["early_exit"].append(int((~np.isfinite(p.c[b, hp])).sum()))
        rec["flag"].append(int(p.flag[a + 1:b + 1, hp].sum())); rec["nores"].append(int(p.nores[a + 1:b + 1, hp].sum()))
        vp, vu = np.exp(rel[:, hp]).mean(1), np.exp(rel[:, hu]).mean(1)
        dp = vp[1:] / vp[:-1] - 1
        dp[0] = (1 + dp[0]) * (1 - cost) - 1
        dp[-1] = (1 + dp[-1]) * (1 - last) - 1
        day_p.append(dp); day_u.append(vu[1:] / vu[:-1] - 1)
        held_log.append(hp)
        prev_p, prev_u = set(w), set(hu.tolist())
    out = {k: np.array(v, float) for k, v in rec.items()}
    out["net_ex"], out["gross_ex"] = out["gross"] - out["cost"] - out["uni"], out["gross"] - out["uni"]
    out["day_p"], out["day_u"], out["held"] = np.concatenate(day_p), np.concatenate(day_u), held_log
    out["trade_date"] = [str(p.dates[t + LAG]) for t, _ in form]
    return out


# ------------------------------------------------------------------ statistics

def nw(x, lags=3):
    """(mean, standard error, t): Bartlett weights, n/(n-1) correction, as in imrl.patterns.stats.ols."""
    x = np.asarray(x, float)
    r = ols(x, np.ones((len(x), 1)), lags=lags)
    return float(r.beta[0]), float(r.se[0]), float(r.t[0])


def drawdown(day):
    v = np.concatenate([[1.0], np.cumprod(1 + np.asarray(day))])
    return float((v / np.maximum.accumulate(v) - 1).min())


def summary(b: dict) -> dict:
    x = b["net_ex"]
    m, se, t = nw(x)
    n = len(x)
    mg, _, tg = nw(b["gross_ex"])
    mi, _, ti = nw(b["ic"])
    k = np.delete(x, int(np.argmax(x)))
    yr = np.array([int(d[:4]) for d in b["trade_date"]])
    ann = lambda v: float(np.prod(1 + v) ** (12 / len(v)) - 1)
    return {"months": n, "gross_excess": mg, "gross_t": tg, "net_excess": m, "se": se, "t": t,
            "p_one_sided": float(sps.t.sf(t, n - 1)), "hit": float(np.mean(x > 0)), "ann_net_excess": 12 * m,
            "ic": mi, "ic_t": ti, "turnover": float(b["to"][1:].mean()), "turnover_registry_no_drift": float(b["to_nodrift"][1:].mean()),
            "cost": float(b["cost"].mean()), "names": float(b["n"].mean()), "universe_names": float(b["n_uni"].mean()),
            "ann_net_return": ann(b["gross"] - b["cost"]), "ann_universe_return": ann(b["uni"]),
            "vol_p": float(b["day_p"].std(ddof=1) * 252 ** .5), "vol_u": float(b["day_u"].std(ddof=1) * 252 ** .5),
            "vol_p_monthly": float((b["gross"] - b["cost"]).std(ddof=1) * 12 ** .5), "vol_u_monthly": float(b["uni"].std(ddof=1) * 12 ** .5),
            "mdd_p": drawdown(b["day_p"]), "mdd_u": drawdown(b["day_u"]),
            "by_year": {str(y): {"months": int((yr == y).sum()), "net_excess_sum": float(x[yr == y].sum()), "ic": float(b["ic"][yr == y].mean())}
                        for y in np.unique(yr)},
            "without_best_month": dict(zip(("net_excess", "se", "t"), nw(k))), "best_month": [b["trade_date"][int(np.argmax(x))], float(x.max())],
            "detectable_ann_80pct_power": 12 * se * (2.0 + 0.8416), "detectable_ann_50pct_power": 12 * se * 2.0,
            "counts": {"bought_skipped": int(b["skipped"].sum()), "held_names_gone_by_next_trade": int(b["early_exit"].sum()),
                       "moves_below_-25pct": int(b["susp"].sum()), "flagged_returns_held": int(b["flag"].sum()),
                       "bars_without_return_held": int(b["nores"].sum())}}
