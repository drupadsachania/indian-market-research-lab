"""H31: does sizing positions by forecast range steady a stock portfolio?  (PROTOCOL.md of 1 Jan 2027, locked.)

    python h31.py                                   development stage, outcomes to 31 Dec 2021
    python h31.py --stage holdout --open-holdout    STUDY OWNER ONLY, once, after the development gates pass

Timing: signal from data up to the close of session t; trade at the close of t+1; held, drifting, to the next trade 5 sessions
later. Portfolios differ only in the score given to each name:
    FC  1 / exp(R1 forecast of the log range)      EW  1      TR  1 / exp(L_21), the trailing 21-session mean log range
Everything else (names, dates, cap, cost function) is shared.

Readings fixed in this file before the first run, where the protocol leaves room:
  * Names: universe names with all 13 R1 inputs, for all three portfolios, so the comparison is on identical names.
  * "60-session" and ">= 50 sessions present" are counted on the market's calendar, in series EQ.
  * First signal 8 Feb 2018, first trade 9 Feb 2018. The entry cost is charged; no exit cost is charged at the end.
  * Impact: rate at the larger of the old and new position (Rs 5 lakh x weight / equal weight), charged on the traded weight.
  * Gate 2 must hold for both the compounded and the arithmetic annual return.
  * A held security is followed by ISIN into the trade-to-trade series (BE, BZ), so a later fall is counted, and sold at the
    next trade. Nothing is bought there. Variant `follow_series=False` exits at the last EQ close instead (reported, not gated).
  * A held name without a bar is carried flat. If it trades again, it takes that return and can be sold from then on. If it never
    trades again in the loaded data, it is sold at its last close, with costs, at the next trade date.
  * A locked name is not bought or added to; selling or cutting it is allowed (the protocol restricts only buying)."""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import sys
import time
import warnings
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import yaml

from imrl.alpha import costs
from imrl.roughness import features as F
from imrl.roughness import model as M

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY.parents[1]
DB = Path("C:/Users/Drupad/AppData/Local/Temp/claude/s/195818588389/scratchpad/frozen.duckdb")
LEDGER = STUDY / "ledger.jsonl"

DEV_CUTOFF = date(2021, 12, 31)          # the one development cutoff: every query is bounded by it
DEV_FIRST_SIGNAL = date(2018, 2, 8)      # first R1 fit of roughness v1.1; its first outcome is 9 Feb 2018
HOLDOUT_START = date(2022, 1, 1)
HOLDOUT_CUTOFF = date(2026, 12, 24)
HOLD, REFIT, CAP, LOCK = 5, 63, 3.0, 1.0005
BLOCK, DRAWS, SEED, ANN = 21, 2000, 31, 252
NAMES = ("FC", "EW", "TR")


class HoldoutSealed(RuntimeError):
    pass


# ---------------------------------------------------------------- guard and loaders
def holdout_opened(ledger: Path) -> bool:
    if not Path(ledger).exists():
        return False
    rows = [json.loads(x) for x in Path(ledger).read_text(encoding="utf-8").splitlines() if x.strip()]
    return any(r.get("event") == "open_holdout" and r.get("hypothesis") == "H31" for r in rows)


def check_cutoff(cutoff: date, open_holdout: bool, ledger: Path) -> None:
    if cutoff is None:
        raise HoldoutSealed("a cutoff date is required")
    if cutoff > DEV_CUTOFF:
        if not open_holdout:
            raise HoldoutSealed(f"{cutoff} is after {DEV_CUTOFF}: the H31 holdout is sealed")
        if not holdout_opened(ledger):
            raise HoldoutSealed("open_holdout=True needs an 'open_holdout' entry for H31 in the ledger first")


def load_panel(con, cutoff: date = DEV_CUTOFF, *, open_holdout: bool = False, ledger: Path = LEDGER) -> dict:
    check_cutoff(cutoff, open_holdout, ledger)
    return F.build_panel(con, max_data_date=cutoff, include_calendar=False)


def load_bars(con, sessions: list[date], isins: list[str], first: date, cutoff: date = DEV_CUTOFF, *,
              open_holdout: bool = False, ledger: Path = LEDGER) -> dict:
    """Session x ISIN matrices. Returns of any date that is not a session (weekend specials) are chained into the next one."""
    check_cutoff(cutoff, open_holdout, ledger)
    con.execute("CREATE OR REPLACE TEMP TABLE _h31_ids AS SELECT unnest(?::VARCHAR[]) AS isin, "
                "generate_subscripts(?::VARCHAR[], 1) - 1 AS k", [isins, isins])
    a = con.execute("""
        WITH x AS (
            SELECT e.instrument_id, e.obs_date, e.series, i.k FROM cm_bar_extras e JOIN _h31_ids i USING (isin)
            WHERE e.obs_date BETWEEN ? AND ? AND e.series IN ('EQ', 'BE', 'BZ')
            QUALIFY row_number() OVER (PARTITION BY i.k, e.obs_date
                                       ORDER BY e.series <> 'EQ', e.series, e.source_id <> 'nse_cm_bhavcopy') = 1),
        p AS (
            SELECT instrument_id, obs_date, high, low, close, turnover FROM price_bars
            WHERE obs_date BETWEEN ? AND ?
            QUALIFY row_number() OVER (PARTITION BY instrument_id, obs_date ORDER BY source_id <> 'nse_cm_bhavcopy') = 1),
        r AS (
            SELECT instrument_id, obs_date, ret_simple, quality FROM returns_daily
            WHERE obs_date BETWEEN ? AND ?
            QUALIFY row_number() OVER (PARTITION BY instrument_id, obs_date ORDER BY source_id <> 'nse_cm_bhavcopy') = 1)
        SELECT x.k, x.obs_date, x.series = 'EQ' AS eq, p.high, p.low, p.close, p.turnover, r.ret_simple,
               coalesce(r.quality, 'missing') AS quality
        FROM x JOIN p USING (instrument_id, obs_date) LEFT JOIN r USING (instrument_id, obs_date)
        ORDER BY x.obs_date""", [first, cutoff] * 3).fetchnumpy()
    dates = [d for d in sessions if first <= d <= cutoff]
    num = lambda c: np.ma.filled(np.ma.asarray(a[c], float), np.nan)
    k, d = np.asarray(a["k"]).astype(int), np.asarray(a["obs_date"]).astype("datetime64[D]")
    sd = np.array(dates, "datetime64[D]")
    if len(d) and d.max() > np.datetime64(cutoff):
        raise HoldoutSealed("a row after the cutoff was loaded")
    s = np.searchsorted(sd, d)                                   # first session on or after the bar's date
    keep = s < len(sd)
    k, d, s = k[keep], d[keep], s[keep]
    on = sd[s] == d
    shape = (len(sd), len(isins))
    ret, qual = num("ret_simple")[keep], np.asarray(a["quality"]).astype(str)[keep]
    good = (qual == "validated") & np.isfinite(ret)
    growth = np.ones(shape)
    np.multiply.at(growth, (s[good], k[good]), 1 + ret[good])
    bad = np.zeros(shape, int)                                   # 1 flagged, 2 no return row
    bad[s[~good], k[~good]] = np.where(qual[~good] == "flagged", 1, 2)
    out = {"dates": dates, "isins": isins, "r": growth - 1, "bad": bad, "has_r": np.zeros(shape, bool),
           "n_chained": int((~on).sum()), "n_after_last": int((~keep).sum())}
    out["has_r"][s[good], k[good]] = True
    for c in ("high", "low", "close", "turnover"):
        m = np.full(shape, np.nan)
        m[s[on], k[on]] = num(c)[keep][on]
        out[c] = m
    eq = np.zeros(shape, bool)
    eq[s[on], k[on]] = np.ma.filled(a["eq"], False).astype(bool)[keep][on]
    out["eq"] = eq
    return out


# ---------------------------------------------------------------- R1 forecast
def r1_forecasts(panel: dict, first_signal: date, refit_every: int = REFIT) -> tuple[np.ndarray, list]:
    """Forecast for every row with complete inputs from `first_signal` on. At a refit session t, the fit uses rows whose outcome
    session is t or earlier. Unlike the package's walk-forward, no row is dropped because of what happened on t+1."""
    sess = [d for d in panel["sessions"] if d >= first_signal]
    so = np.array([d.toordinal() for d in panel["session_date"]])
    no = np.array([0 if d is None else d.toordinal() for d in panel["next_session"]])
    yhat, betas = np.full(panel["n"], np.nan), []
    for b in range(0, len(sess), refit_every):
        blk = sess[b:b + refit_every]
        tr = panel["target_valid"] & (no > 0) & (no <= blk[0].toordinal())
        beta = M.fit_ols(F_design(panel, tr), panel["y_next"][tr])
        m = panel["r1_valid"] & (so >= blk[0].toordinal()) & (so <= blk[-1].toordinal())
        if m.any():
            yhat[m] = M.predict_ols(F_design(panel, m), beta)
        betas.append((blk[0], int(tr.sum()), beta))
    return yhat, betas


def F_design(panel, mask):
    return M.design_matrix(panel, F.R1_COLS, mask)


# ---------------------------------------------------------------- weights and costs
def fill(score: np.ndarray, budget: float, ub: np.ndarray) -> np.ndarray:
    """w_i = min(ub_i, lam x score_i) with sum w = budget: proportional weights, the excess over each bound shared out again."""
    score, ub = np.asarray(score, float), np.asarray(ub, float)
    w, free = np.zeros(len(score)), ub > 0
    if budget <= 0:
        return w
    while free.any():
        left = budget - w[~free].sum()
        t = left * score[free] / score[free].sum()
        over = t > ub[free] * (1 + 1e-12)
        if not over.any():
            w[free] = t
            break
        idx = np.flatnonzero(free)[over]
        w[idx] = ub[idx]
        free[idx] = False
    return w


def trade_cost(c: dict, old: np.ndarray, new: np.ndarray, ew: float, vol: np.ndarray, adv: np.ndarray) -> tuple[float, float]:
    """(total cost, impact part) as a fraction of the portfolio. `ew` is the equal weight of this rebalance."""
    dw = new - old
    size = np.maximum(old, new) / ew                             # position relative to the equal weight (Rs 5 lakh)
    imp = costs.impact(c, vol, adv) * np.sqrt(size)
    rate = np.where(dw > 0, costs.fees(c, "buy"), costs.fees(c, "sell")) + c["half_spread"]
    traded = np.abs(dw)
    on = traded > 0
    return float((traded[on] * (rate + imp)[on]).sum()), float((traded[on] * imp[on]).sum())


# ---------------------------------------------------------------- simulator
def schedule(n_sessions: int, first: int, hold: int = HOLD) -> list[int]:
    """Signal indices every `hold` sessions whose trade session exists."""
    return [t for t in range(first, n_sessions - 1, hold)]


def make_inputs(panel: dict, yhat: np.ndarray, bars: dict, signals: list[int]) -> list[dict]:
    """For each signal session: the eligible columns, their two scores and cost inputs, all from data up to that close."""
    col = {x: j for j, x in enumerate(bars["isins"])}
    so = np.array([d.toordinal() for d in panel["session_date"]])
    out = []
    lr = np.where(bars["has_r"], np.log1p(np.maximum(bars["r"], -0.999)), np.nan)
    vol, adv = np.full(len(col), np.nan), np.full(len(col), np.nan)
    for t in signals:
        d = bars["dates"][t]
        rows = np.flatnonzero(so == d.toordinal())
        lo = t - 59
        if lo < 0:
            raise ValueError("60 sessions of bars are needed before the first signal")
        win_to = np.where(bars["eq"][lo:t + 1], bars["turnover"][lo:t + 1], np.nan)
        present = np.isfinite(win_to).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_eq = np.nanmedian(win_to, 0)
            v = np.nanstd(lr[lo:t + 1], 0, ddof=1)
            m = np.nanmedian(bars["turnover"][lo:t + 1], 0)
        ok = np.isfinite(lr[lo:t + 1]).sum(0) >= 10              # last known values are kept for a name that has stopped
        vol, adv = np.where(ok & np.isfinite(v), v, vol), np.where(ok & np.isfinite(m), m, adv)
        c = np.array([col[panel["instrument_id"][i].split(":")[2]] for i in rows], int)
        uni = (present[c] >= 50) & (med_eq[c] >= 5e7) & (bars["close"][t, c] >= 20) & bars["eq"][t, c]
        use = uni & np.isfinite(yhat[rows])
        out.append({"t": t, "cols": c[use], "FC": np.exp(-yhat[rows][use]), "TR": np.exp(-panel["L_21"][rows][use]),
                    "EW": np.ones(int(use.sum())), "vol": vol, "adv": adv,
                    "n_panel": len(rows), "n_universe": int(uni.sum()), "n_no_forecast": int((uni & ~use).sum())})
    return out


def eq_only(bars: dict) -> dict:
    """Series EQ alone: a spell in BE or BZ is carried flat and its return taken at the next EQ close; none comes after the last."""
    eq, r, pend = bars["eq"], np.zeros_like(bars["r"]), np.ones(bars["r"].shape[1])
    for s in range(len(r)):
        pend = pend * (1 + bars["r"][s])
        r[s] = np.where(eq[s], pend - 1, 0.0)
        pend = np.where(eq[s], 1.0, pend)
    return {**bars, "r": r, "bad": np.where(eq, bars["bad"], 0), "close": np.where(eq, bars["close"], np.nan)}


def simulate(bars: dict, inputs: list[dict], score: str, cfg: dict, *, follow_series: bool = True, scores=None) -> dict:
    """Daily-marked portfolio. Returns run from the first trade session to the last session."""
    if not follow_series:
        bars = eq_only(bars)
    T, K = bars["r"].shape
    bar = np.isfinite(bars["close"])
    last_bar = np.where(bar.any(0), T - 1 - np.argmax(bar[::-1], 0), -1)
    at = {x["t"] + 1: (j, x) for j, x in enumerate(inputs)}
    start = inputs[0]["t"] + 1
    w, cash = np.zeros(K), 1.0
    gross, net, cst, rec = np.zeros(T - start), np.zeros(T - start), np.zeros(T - start), []
    n_bad, w_bad = {1: 0, 2: 0}, 0.0
    for s in range(start, T):
        r = bars["r"][s]
        held = w > 0
        R = float(w @ r)
        b = bars["bad"][s][held]
        for q in (1, 2):
            n_bad[q] += int((b == q).sum())
        w_bad = max(w_bad, float(w[held][b > 0].max(initial=0.0)))
        w = w * (1 + r) / (1 + R)
        cash = cash / (1 + R)
        cost = 0.0
        if s in at and len(at[s][1]["cols"]):
            j, x = at[s]
            c = x["cols"]
            sc = np.asarray(x[score] if scores is None else scores[j], float)
            old = w.copy()
            stuck = (old > 0) & ~bar[s] & (last_bar > s)         # no bar today but trades again later: carried
            new = np.where(stuck, old, 0.0)
            tr = bar[s, c]
            locked = bars["high"][s, c] <= LOCK * bars["low"][s, c]
            no_buy = tr & (locked | ~bars["eq"][s, c])
            possible = tr & (~no_buy | (old[c] > 0))
            budget, n = 1.0 - new.sum(), int(possible.sum())
            ew = budget / n
            ub = np.where(possible, CAP * ew, 0.0)
            ub = np.where(no_buy, np.minimum(ub, old[c]), ub)
            got = fill(sc, budget, ub)
            new[c] = np.where(stuck[c], old[c], got)
            cost, imp = trade_cost(cfg, old, new, ew, x["vol"], x["adv"])
            if not np.isfinite(cost):
                raise ValueError(f"missing cost input on {bars['dates'][s]}")
            sells = (old > new + 1e-15) & bar[s]
            lk = bars["high"][s] <= LOCK * bars["low"][s]
            rec.append({"s": s, "n": n, "turn": 0.5 * np.abs(new - old).sum() if j else float(new.sum()), "cost": cost, "impact": imp,
                        "capped": int((got >= CAP * ew * (1 - 1e-9)).sum()), "no_trade": int((~tr).sum()), "locked": int((tr & locked).sum()),
                        "not_eq": int((tr & ~bars["eq"][s, c]).sum()), "stuck": int(stuck.sum()), "stuck_w": float(old[stuck].sum()),
                        "dead": int(((old > 0) & (last_bar < s)).sum()), "dead_w": float(old[last_bar < s].sum()),
                        "sold_locked_w": float((old - new)[sells & lk].sum()), "w": new[c].copy(), "cols": c, "sum": float(new.sum())})
            w, cash = new, 1.0 - new.sum()
        i = s - start
        gross[i], cst[i], net[i] = R, cost, (1 + R) * (1 - cost) - 1
    return {"dates": bars["dates"][start:], "gross": gross, "net": net, "cost": cst, "rebal": rec, "flagged_held": n_bad[1],
            "no_return_row_held": n_bad[2], "largest_weight_without_return": w_bad}


# ---------------------------------------------------------------- statistics
def vol(x):
    return float(np.std(x, ddof=1) * np.sqrt(ANN))


def drawdown(x, dates) -> dict:
    v = np.concatenate([[1.0], np.cumprod(1 + np.asarray(x))])
    pk = np.maximum.accumulate(v)
    dd = v / pk - 1
    lo = int(np.argmin(dd))
    hi = int(np.argmax(v[:lo + 1])) if lo else 0
    back = np.flatnonzero(v[lo:] >= v[hi])
    day = lambda i: str(dates[max(i - 1, 0)])
    return {"max_drawdown": float(dd[lo]), "peak": day(hi), "trough": day(lo),
            "recovered": day(lo + int(back[0])) if len(back) else None}


def months(x, dates) -> dict:
    out = {}
    for r, d in zip(x, dates):
        out[(d.year, d.month)] = (1 + out.get((d.year, d.month), 0.0)) * (1 + r) - 1
    return out


def describe(sim: dict) -> dict:
    x, n = sim["net"], len(sim["net"])
    wm = min(months(x, sim["dates"]).items(), key=lambda z: z[1])
    later = sim["rebal"][1:]
    return {"sessions": n, "net_cagr": float(np.prod(1 + x) ** (ANN / n) - 1), "net_arith": float(x.mean() * ANN),
            "gross_cagr": float(np.prod(1 + sim["gross"]) ** (ANN / n) - 1), "vol": vol(x), "ratio_rf0": float(x.mean() * ANN / vol(x)),
            **drawdown(x, sim["dates"]), "worst_month": f"{wm[0][0]}-{wm[0][1]:02d}", "worst_month_ret": wm[1],
            "rebalances": len(sim["rebal"]), "turnover_per_rebalance": float(np.mean([r["turn"] for r in later])),
            "turnover_per_year": float(np.sum([r["turn"] for r in later]) * ANN / n),
            "cost_per_year": float(np.sum([r["cost"] for r in later]) * ANN / n), "impact_per_year": float(np.sum([r["impact"] for r in later]) * ANN / n),
            "entry_cost": sim["rebal"][0]["cost"], "names_mean": float(np.mean([r["n"] for r in sim["rebal"]])),
            "names_min": min(r["n"] for r in sim["rebal"]), "capped_mean": float(np.mean([r["capped"] for r in sim["rebal"]]))}


def block_index(n: int, block: int = BLOCK, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """Overlapping moving blocks, as in imrl.patterns.stats.block_bootstrap."""
    rng, nb = np.random.default_rng(seed), int(np.ceil(n / block))
    st = rng.integers(0, n - block + 1, (draws, nb))
    return (st[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]


def gates(sims: dict) -> dict:
    f, e, t = (sims[k]["net"] for k in NAMES)
    ix = block_index(len(f))
    sf, se, st = (np.std(x[ix], axis=1, ddof=1) for x in (f, e, t))
    fe, ft = vol(f) / vol(e), vol(f) / vol(t)
    d = {k: describe(sims[k]) for k in ("FC", "EW")}
    gap_c, gap_a = (d["FC"][m] - d["EW"][m] for m in ("net_cagr", "net_arith"))
    b1, p3 = float(np.quantile(sf / se, 0.95)), float((1 + (sf >= st).sum()) / (1 + len(sf)))
    g = {"gate1": {"ratio_to_EW": fe, "upper95": b1, "pass": bool(fe <= 0.90 and b1 < 1)},
         "gate2": {"gap_compounded": gap_c, "gap_arithmetic": gap_a, "pass": bool(min(gap_c, gap_a) >= -0.01)},
         "gate3": {"ratio_to_TR": ft, "p_one_sided": p3, "upper95": float(np.quantile(sf / st, 0.95)), "pass": bool(ft < 1 and p3 < 0.05)}}
    g["all_pass"] = all(g[k]["pass"] for k in ("gate1", "gate2", "gate3"))
    g["finding"] = ("gates passed" if g["all_pass"] else
                    "use the simple trailing range" if g["gate1"]["pass"] and g["gate2"]["pass"] else "not supported")
    return g


def beta_row(x, m) -> dict:
    """Against the equal-weight portfolio m; cash earns nothing."""
    X = np.column_stack([np.ones(len(m)), m])
    (a, b), *_ = np.linalg.lstsq(X, x, rcond=None)
    k = vol(x) / vol(m)
    return {"beta": float(b), "corr": float(np.corrcoef(x, m)[0, 1]), "vol_ratio": k, "residual_vol": vol(x - X @ [a, b]),
            "alpha_per_year": float(a * ANN), "arith_return": float(x.mean() * ANN), "EW_and_cash_at_same_vol_return": float(k * m.mean() * ANN)}


def rank(x):
    from scipy.stats import rankdata
    return rankdata(x)


def differences(sims: dict, inputs: list[dict], bars: dict) -> dict:
    """How the forecast and the trailing range differ, and where the forecast portfolio's weight sits."""
    o = {k: [] for k in ("corr_weights", "rank_corr_weights", "active_FC_TR", "active_FC_EW", "active_TR_EW", "FC_wt_roughest_third",
                         "FC_wt_calmest_third", "TR_wt_roughest_third", "TR_wt_calmest_third", "ic_FC_hold", "ic_TR_hold", "FC_max_over_ew", "TR_max_over_ew")}
    for j, x in enumerate(inputs):
        f, e, t = (sims[k]["rebal"][j]["w"] for k in NAMES)
        n, s = len(f), x["t"] + 1
        o["corr_weights"].append(np.corrcoef(f, t)[0, 1])
        o["rank_corr_weights"].append(np.corrcoef(rank(f), rank(t))[0, 1])
        for k, (a, b) in {"active_FC_TR": (f, t), "active_FC_EW": (f, e), "active_TR_EW": (t, e)}.items():
            o[k].append(0.5 * np.abs(a - b).sum())
        third = np.ceil(rank(-x["TR"]) * 3 / n)                  # 1 = calmest by trailing range
        for k, a in (("FC", f), ("TR", t)):
            o[f"{k}_wt_roughest_third"].append(a[third == 3].sum())
            o[f"{k}_wt_calmest_third"].append(a[third == 1].sum())
            o[f"{k}_max_over_ew"].append(a.max() * n)
        h = np.abs(bars["r"][s + 1:s + 1 + HOLD, x["cols"]])
        if len(h) == HOLD:                                       # rank agreement with mean absolute return while held
            for k in ("FC", "TR"):
                o[f"ic_{k}_hold"].append(np.corrcoef(rank(-x[k]), rank(h.mean(0)))[0, 1])
    return {k: float(np.nanmean(v)) for k, v in o.items()}


def periods(sims: dict, holdout: bool) -> dict:
    ds = np.array(sims["EW"]["dates"])
    cuts = {str(y): (date(y, 1, 1), date(y, 12, 31)) for y in range(ds[0].year, ds[-1].year + 1)}
    if not holdout:
        cuts["Feb-May 2020"] = (date(2020, 2, 1), date(2020, 5, 31))
    out = {}
    for k, (a, b) in cuts.items():
        m = (ds >= a) & (ds <= b)
        row = {"sessions": int(m.sum())}
        for p in NAMES:
            x = sims[p]["net"][m]
            row[p] = {"return": float(np.prod(1 + x) - 1), "vol": vol(x), "max_drawdown": drawdown(x, list(ds[m]))["max_drawdown"]}
        row["vol_FC_over_EW"], row["vol_FC_over_TR"] = row["FC"]["vol"] / row["EW"]["vol"], row["FC"]["vol"] / row["TR"]["vol"]
        out[k] = row
    return out


# ---------------------------------------------------------------- pipeline
def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run(stage: str, *, db: Path = DB, ledger: Path = LEDGER, open_holdout: bool = False, permutations: int = 20, log=print) -> tuple[dict, dict]:
    """The same pipeline for both stages; only the cutoff and the first signal differ."""
    t0, hold = time.time(), stage == "holdout"
    cutoff = HOLDOUT_CUTOFF if hold else DEV_CUTOFF
    check_cutoff(cutoff, open_holdout, ledger)
    cfg = yaml.safe_load((REPO / "config" / "alpha.yaml").read_text(encoding="utf-8"))["costs"]
    con = duckdb.connect(str(db), read_only=True, config={"threads": 3, "memory_limit": "4GB"})
    kw = {"open_holdout": open_holdout, "ledger": ledger}
    panel = load_panel(con, cutoff, **kw)
    log(f"panel {panel['n']:,} rows, {time.time() - t0:.0f}s")
    yhat, betas = r1_forecasts(panel, DEV_FIRST_SIGNAL)           # one refit grid, anchored on 8 Feb 2018, for both stages
    sess = panel["sessions"]
    first = bisect.bisect_left(sess, HOLDOUT_START) - 1 if hold else sess.index(DEV_FIRST_SIGNAL)
    b0 = sess[first - 70]
    isins = sorted({i.split(":")[2] for i, d in zip(panel["instrument_id"], panel["session_date"]) if d >= sess[first]})
    bars = load_bars(con, sess, isins, b0, cutoff, **kw)
    con.close()
    f0 = bars["dates"].index(sess[first])
    inputs = make_inputs(panel, yhat, bars, schedule(len(bars["dates"]), f0))
    sims = {k: simulate(bars, inputs, k, cfg) for k in NAMES}
    log(f"simulated, {time.time() - t0:.0f}s")
    g = gates(sims)
    alt = {k: simulate(bars, inputs, k, cfg, follow_series=False) for k in NAMES}
    rng = np.random.default_rng(SEED)
    perm = []
    for _ in range(permutations):                                # placebo: forecasts shuffled across names within a date
        p = simulate(bars, inputs, "FC", cfg, scores=[rng.permutation(x["FC"]) for x in inputs])
        perm.append(vol(p["net"]) / vol(sims["EW"]["net"]))
    ew = sims["EW"]["net"]
    R = lambda key, k: [r[key] for r in sims[k]["rebal"]]
    big = [(str(bars["dates"][s]), bars["isins"][j], round(float(bars["r"][s, j]), 3))
           for x in inputs for s in range(x["t"] + 2, min(x["t"] + 2 + HOLD, len(bars["dates"]))) for j in x["cols"][np.abs(bars["r"][s, x["cols"]]) > 0.30]]
    res = {"stage": stage, "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code_sha256": sha(__file__),
           "cutoff": str(cutoff), "first_signal": str(bars["dates"][f0]), "first_trade": str(sims["EW"]["dates"][0]), "last_session": str(sims["EW"]["dates"][-1]),
           "last_trade": str(bars["dates"][inputs[-1]["t"] + 1]), "gates": g, "portfolios": {k: describe(sims[k]) for k in NAMES},
           "periods": periods(sims, hold), "beta_to_EW": {k: beta_row(sims[k]["net"], ew) for k in NAMES},
           "differences": differences(sims, inputs, bars),
           "permuted_forecast_vol_ratio_to_EW": {"n": permutations, "mean": float(np.mean(perm)), "min": min(perm), "max": max(perm)} if perm else None,
           "variant_exit_at_last_EQ_close": {"gates": gates(alt), "portfolios": {k: describe(alt[k]) for k in NAMES}},
           "counts": {"universe_mean": float(np.mean([x["n_universe"] for x in inputs])), "panel_rows_outside_calendar_universe": sum(x["n_panel"] - x["n_universe"] for x in inputs),
                      "universe_rows": sum(x["n_universe"] for x in inputs), "universe_rows_without_forecast": sum(x["n_no_forecast"] for x in inputs),
                      "sessions_without_names": sum(len(x["cols"]) == 0 for x in inputs),
                      **{k: int(np.sum(R(k, "EW"))) for k in ("no_trade", "locked", "not_eq", "stuck", "dead")},
                      "dead_weight_FC_EW_TR": [float(np.sum(R("dead_w", k))) for k in NAMES], "max_stuck_weight_FC_EW_TR": [max(R("stuck_w", k)) for k in NAMES],
                      "sold_while_locked_weight_FC_EW_TR": [float(np.sum(R("sold_locked_w", k))) for k in NAMES],
                      "held_flagged_returns_set_to_0": {k: sims[k]["flagged_held"] for k in NAMES}, "held_bars_without_return_row": {k: sims[k]["no_return_row_held"] for k in NAMES},
                      "largest_weight_without_return": max(sims[k]["largest_weight_without_return"] for k in NAMES),
                      "weekend_rows_chained": bars["n_chained"], "moves_over_30pct_in_held_names": len(big), "moves_over_30pct": big[:60]},
           "r1_refits": [[str(d), n] for d, n, _ in betas], "r1_last_beta": dict(zip(("const", *F.R1_COLS), map(float, betas[-1][2]))),
           "seconds": round(time.time() - t0, 1)}
    return res, {"sims": sims, "alt": alt, "panel": panel, "yhat": yhat, "bars": bars, "inputs": inputs}


def save(res: dict, sims: dict, out: Path) -> None:
    (out / f"{res['stage']}_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(out / f"{res['stage']}_daily.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["date"] + [f"{k}_{m}" for k in NAMES for m in ("gross", "cost", "net")])
        for i, d in enumerate(sims["EW"]["dates"]):
            wr.writerow([d] + [f"{sims[k][m][i]:.10g}" for k in NAMES for m in ("gross", "cost", "net")])


def open_holdout_entry(ledger: Path, out: Path) -> None:
    """Checks the development gates and the code, then writes the ledger entry, before any holdout price is read."""
    dev = out / "development_results.json"
    if not dev.exists() or not json.loads(dev.read_text(encoding="utf-8"))["gates"]["all_pass"]:
        raise HoldoutSealed("the development gates have not passed: the holdout stays closed")
    if json.loads(dev.read_text(encoding="utf-8"))["code_sha256"] != sha(__file__):
        raise HoldoutSealed("h31.py has changed since the development run")
    if holdout_opened(ledger):
        raise HoldoutSealed("the H31 holdout has already been opened once")
    with open(ledger, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"event": "open_holdout", "hypothesis": "H31", "code_sha256": sha(__file__),
                             "opened_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["development", "holdout"], default="development")
    ap.add_argument("--open-holdout", action="store_true", help="study owner only: writes the ledger entry, then opens the holdout once")
    a = ap.parse_args(argv)
    lock = json.loads((STUDY / "ledger.jsonl").read_text(encoding="utf-8").splitlines()[0])
    if sha(STUDY / "PROTOCOL.md") != lock["sha256_lf"]:
        raise SystemExit("PROTOCOL.md differs from its locked hash")
    if a.stage == "holdout":
        if not a.open_holdout:
            raise HoldoutSealed("the holdout stage needs --open-holdout")
        open_holdout_entry(LEDGER, HERE)
    res, extra = run(a.stage, open_holdout=a.open_holdout and a.stage == "holdout")
    save(res, extra["sims"], HERE)
    print(json.dumps({k: v for k, v in res.items() if k not in ("r1_refits",)}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
