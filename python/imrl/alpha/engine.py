"""Walk-forward evaluation of cross-sectional signals, net of trading costs (alpha-v1).

For each (signal, universe, horizon h):
  1. Signal dates every h sessions. At signal date t the universe is filtered with data up to t
     (plus: the instrument trades at t+1, the entry session). Positions are taken at the close of
     t+1 and held h sessions, so the outcome is the log-return sum over sessions (t+1, t+1+h].
  2. Per period: Spearman rank IC between signal and outcome; equal-weight quintile returns in excess
     of the equal-weight universe; for the top and bottom quintile, one-way turnover vs the previous
     period and the round-trip cost of that turnover (costs.py).
  3. In-sample = periods whose outcome is known on or before the split date; out-of-sample = periods
     whose signal date is after it. Nothing estimated out-of-sample feeds back in-sample.
  4. The long leg (top or bottom quintile) is chosen by the SIGN of the in-sample mean IC, then
     applied unchanged out-of-sample. Long-only, because shorting cash equities overnight is not
     available to most investors in India.
  5. Verdict, using the Phase 4 rules: BH q across every test in the run (in-sample mean IC),
     out-of-sample same sign with one-sided p < alpha. Separately, the economic result: out-of-sample
     mean NET excess of the long leg (after costs), and the Deflated Sharpe Ratio over all N tests.

Means use Newey-West standard errors (non-overlapping periods, plug-in lags)."""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import date

import duckdb
import numpy as np
from scipy import stats as sps

from imrl.alpha import costs, sharpe, signals
from imrl.alpha.panel import Panel
from imrl.config import load_yaml, utc_now
from imrl.patterns import stats

METHOD_VERSION = "alpha-v2"   # v2: stock returns are total returns (dividends from the NSE PR archive)


@dataclass
class Config:
    raw: dict
    alpha: float
    quantiles: int
    lag: int
    horizons: dict
    min_periods: dict
    universes: dict
    signals: dict
    costs: dict
    board: dict
    sha256: str

    @classmethod
    def load(cls, settings) -> "Config":
        path = settings.config_dir / "alpha.yaml"
        raw = load_yaml(path)
        return cls(raw, raw["alpha"], raw["quantiles"], raw["implementation_lag"], raw["horizons"], raw["min_periods"],
                   raw["universes"], raw["signals"], raw["costs"], raw["board"],
                   hashlib.sha256(path.read_bytes()).hexdigest())


@dataclass
class Period:
    t: int
    signal_date: date
    entry_date: date
    exit_date: date
    n: int
    ic: float
    q_excess: list[float]           # equal-weight quintile return minus universe return, Q1..Qk
    universe_ret: float
    bench_ret: float
    top: set = field(default_factory=set)
    bottom: set = field(default_factory=set)
    turnover: dict = field(default_factory=dict)   # leg -> one-way turnover
    cost: dict = field(default_factory=dict)       # leg -> cost of this rebalance (fraction)


def eligible(p: Panel, t: int, ucfg: dict) -> np.ndarray:
    """Universe membership at signal date t, strictly from data up to and including t."""
    ok = ~np.isnan(p.close[t]) & p.eq[t]
    if p.kind == "stocks":
        lo = max(0, t - 59)
        traded = (~np.isnan(p.close[lo:t + 1])).sum(0)
        ok &= traded >= ucfg["min_traded_sessions_60"]
        ok &= p.close[t] >= ucfg["min_price_inr"]
        ok &= signals.median_turnover(p, t) >= ucfg["min_median_turnover_inr"]
    return ok


def quantile_labels(x: np.ndarray, k: int) -> np.ndarray:
    """1..k by rank (ties broken by order), equal counts up to rounding."""
    ranks = sps.rankdata(x, method="ordinal")
    return np.minimum((ranks - 1) * k // len(x) + 1, k).astype(int)


def evaluate(p: Panel, name: str, h: int, cfg: Config, round_trip_fn) -> list[Period]:
    ucfg = cfg.universes[p.kind]
    T = len(p.dates)
    k = cfg.quantiles
    out: list[Period] = []
    prev_top, prev_bottom = set(), set()
    min_n = 5 * k if p.kind == "stocks" else 2 * k
    t = 252                                            # longest lookback (12-month momentum, 52-week high)
    while t + cfg.lag + h < T:
        s = signals.compute(name, p, t)
        ok = eligible(p, t, ucfg) & np.isfinite(s)
        idx = np.flatnonzero(ok)
        if len(idx) >= min_n:
            win = p.r[t + cfg.lag + 1:t + cfg.lag + 1 + h, idx]
            tradable = ~np.isnan(p.close[t + cfg.lag, idx])
            g = np.where(tradable, np.expm1(np.nansum(win, 0)), 0.0)
            sig = s[idx]
            ic = float(sps.spearmanr(sig, g).statistic)
            lab = quantile_labels(sig, k)
            u = float(g.mean())
            qx = [float(g[lab == q].mean() - u) for q in range(1, k + 1)]
            top = {p.ids[i] for i in idx[lab == k]}
            bottom = {p.ids[i] for i in idx[lab == 1]}
            bwin = p.bench[t + cfg.lag + 1:t + cfg.lag + 1 + h]
            bench = float(np.expm1(np.nansum(bwin))) if np.isfinite(bwin).any() else float("nan")
            per = Period(t, p.dates[t], p.dates[t + cfg.lag], p.dates[t + cfg.lag + h], len(idx), ic, qx, u, bench,
                         top, bottom)
            rt = round_trip_fn(p, t, idx)                   # (len(idx),) round-trip cost per name
            for leg, members, prev in (("top", lab == k, prev_top), ("bottom", lab == 1, prev_bottom)):
                ids_leg = {p.ids[i] for i in idx[members]}
                to = costs.one_way_turnover(prev, ids_leg)
                per.turnover[leg] = to
                per.cost[leg] = to * float(np.nanmean(rt[members]))
            prev_top, prev_bottom = top, bottom
            out.append(per)
        t += h
    return out


def stock_round_trip(c: dict):
    def fn(p: Panel, t: int, idx: np.ndarray) -> np.ndarray:
        vol = signals.daily_vol(p, t)[idx]
        adv = signals.median_turnover(p, t)[idx]
        return np.asarray(costs.round_trip(c, vol, adv), float)
    return fn


def index_round_trip(c: dict):
    return lambda p, t, idx: np.full(len(idx), c["index_round_trip"])


@dataclass
class Summary:
    sample: str
    start: date | None
    end: date | None
    n: int
    mean_universe: float
    mean_ic: float
    ic_t: float
    ic_p: float
    ic_hit: float
    leg: str
    gross: float
    net: float
    net_se: float
    net_t: float
    net_p: float
    net_ci: tuple
    net_hit: float
    vs_bench: float
    turnover: float
    cost: float
    ann_net: float
    ann_ir: float
    q_excess: list
    se_method: str
    net_series: list = field(default_factory=list)
    net_pred_ci: tuple = (float("nan"), float("nan"))


def _mean_test(y):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if len(y) < 3:
        return float("nan"), float("nan"), float("nan"), float("nan"), ""
    r = stats.ols(y, np.ones((len(y), 1)))
    return float(r.beta[0]), float(r.se[0]), float(r.t[0]), float(r.p[0]), r.method


def summarise(per: list[Period], sample: str, leg: str, ppy: float) -> Summary:
    if not per:
        return Summary(sample, None, None, 0, *([float("nan")] * 4), leg, *([float("nan")] * 5), (float("nan"),) * 2,
                       float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), [], "")
    q_idx = -1 if leg == "top" else 0
    gross = np.array([x.q_excess[q_idx] for x in per])
    cost = np.array([x.cost[leg] for x in per])
    net = gross - cost
    ics = np.array([x.ic for x in per])
    mic, _, ict, icp, _ = _mean_test(ics)
    m, se, tt, pp, meth = _mean_test(net)
    legret = np.array([x.universe_ret + x.q_excess[q_idx] for x in per]) - cost
    bench = np.array([x.bench_ret for x in per])
    k = len(per[0].q_excess)
    sd = float(np.nanstd(net, ddof=1)) if len(net) > 1 else float("nan")
    pred_ci = sharpe.predictive_interval(net)
    return Summary(sample, per[0].signal_date, per[-1].exit_date, len(per), float(np.mean([x.universe_ret for x in per])),
                   mic, ict, icp, float(np.mean(ics > 0)), leg, float(gross.mean()), m, se, tt, pp,
                   (m - 1.96 * se, m + 1.96 * se), float(np.mean(net > 0)), float(np.nanmean(legret - bench)),
                   float(np.mean([x.turnover[leg] for x in per])), float(cost.mean()), m * ppy,
                   (m / sd * np.sqrt(ppy)) if sd and sd > 0 else float("nan"),
                   [float(np.mean([x.q_excess[q] for x in per])) for q in range(k)], meth, list(map(float, net)), pred_ci)


def split_samples(per: list[Period], split: date) -> dict[str, list[Period]]:
    return {"in_sample": [x for x in per if x.exit_date <= split],
            "out_of_sample": [x for x in per if x.signal_date > split],
            "full": per}


def oos_p(ins: Summary, oos: Summary) -> float:
    """One-sided out-of-sample p for H1: the IC keeps its in-sample sign."""
    if not (np.isfinite(oos.ic_t) and np.isfinite(ins.mean_ic)) or ins.mean_ic == 0:
        return float("nan")
    return float(sps.t.sf(oos.ic_t * np.sign(ins.mean_ic), oos.n - 1))


def verdict(ins: Summary, oos: Summary, q: float, cfg: Config, min_n: int,
            q_oos: float = float("nan")) -> tuple[str, str, str]:
    """Phase 4 rules, plus `candidate_oos` (post-hoc tier, added 2026-11-14 after the first run; see
    docs/research_log.md): in-sample not significant, but the same sign out of sample with BH q < alpha
    across ALL out-of-sample tests, and positive net excess out of sample. Tracked forward only."""
    if ins.n < min_n or oos.n < min_n:
        return "insufficient_data", f"{ins.n} in-sample / {oos.n} out-of-sample periods (minimum {min_n})", "n/a"
    sign = np.sign(ins.mean_ic)
    p_oos = oos_p(ins, oos)
    net_p = float(sps.t.sf(oos.net_t, oos.n - 1)) if np.isfinite(oos.net_t) else float("nan")
    econ = ("net_positive_significant" if oos.net > 0 and net_p < cfg.alpha else
            "net_positive_not_significant" if oos.net > 0 else "net_negative")
    if not (q < cfg.alpha):
        if np.sign(oos.mean_ic) == sign and q_oos < cfg.alpha and oos.net > 0:
            return ("candidate_oos", f"in-sample IC {ins.mean_ic:+.3f} not significant (q {q:.3f}, {ins.n} periods); "
                    f"out-of-sample IC {oos.mean_ic:+.3f}, one-sided p {p_oos:.4f}, BH q across tests {q_oos:.3f}", econ)
        return "not_significant", f"in-sample mean IC {ins.mean_ic:+.3f}, BH q = {q:.3f}", econ
    if np.sign(oos.mean_ic) != sign:
        return "failed_oos", f"in-sample IC {ins.mean_ic:+.3f} (q {q:.3f}); out-of-sample IC {oos.mean_ic:+.3f}, opposite sign", econ
    if p_oos < cfg.alpha:
        return "validated_oos", f"in-sample IC {ins.mean_ic:+.3f} (q {q:.3f}); out-of-sample IC {oos.mean_ic:+.3f}, one-sided p {p_oos:.3f}", econ
    return "weakened_oos", f"in-sample IC {ins.mean_ic:+.3f} (q {q:.3f}); out-of-sample IC {oos.mean_ic:+.3f}, one-sided p {p_oos:.3f}", econ


def _clean(v):
    """NaN -> NULL for storage (lists keep NaN as NULL elements too)."""
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def register(con, cfg: Config) -> None:
    now = utc_now()
    for sid, s in cfg.signals.items():
        for u in s["universes"]:
            spec = {"id": sid, "universe": u, "definition": s["definition"], "sign": s["sign"]}
            digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
            row = con.execute("SELECT spec_sha256 FROM alpha_signals WHERE signal_id = ? AND universe = ?", [sid, u]).fetchone()
            if row and row[0] != digest:
                raise ValueError(f"signal {sid}/{u} definition changed since registration: give it a new id")
            if not row:
                con.execute("INSERT INTO alpha_signals VALUES (?,?,?,?,?,?,?)",
                            [sid, u, s["definition"], s["sign"], s["source"], digest, now])


def run(con: duckdb.DuckDBPyConnection, cfg: Config, panels: dict[str, Panel]) -> tuple[str, dict]:
    """Evaluate every registered (signal, universe, horizon). Returns the run id and the per-test
    periods (kept in memory for the board)."""
    register(con, cfg)
    tests = []
    for sid, s in cfg.signals.items():
        for u in s["universes"]:
            for hname, h in cfg.horizons.items():
                tests.append((sid, u, hname, h))
    results, periods = {}, {}
    for sid, u, hname, h in tests:
        p = panels[u]
        rt = index_round_trip(cfg.costs) if u == "sectors" else stock_round_trip(cfg.costs)
        per = evaluate(p, sid, h, cfg, rt)
        split = cfg.universes[u]["split_date"]
        samples = split_samples(per, split)
        ins_top = summarise(samples["in_sample"], "in_sample", "top", 252 / h)
        leg = "top" if not np.isfinite(ins_top.mean_ic) or ins_top.mean_ic >= 0 else "bottom"
        summ = {k: summarise(v, k, leg, 252 / h) for k, v in samples.items()}
        results[(sid, u, hname)] = summ
        periods[(sid, u, hname)] = per
    # Multiple testing across every test in the run.
    keys = list(results)
    qv = stats.bh_qvalues([results[k]["in_sample"].ic_p for k in keys])
    q_oos = stats.bh_qvalues([oos_p(results[k]["in_sample"], results[k]["out_of_sample"]) for k in keys])
    # Sharpe ratios are compared on an annual scale (weekly and monthly tests mixed), then converted
    # back to each test's per-period scale for the Deflated Sharpe Ratio.
    ppy = {k: 252 / cfg.horizons[k[2]] for k in keys}
    sr_ann = np.array([sharpe.sharpe(results[k]["full"].net_series) * np.sqrt(ppy[k]) for k in keys])
    var_sr = float(np.nanvar(sr_ann, ddof=1)) if np.isfinite(sr_ann).sum() > 1 else float("nan")
    n_trials = len(keys)
    # Effective number of independent trials N_eff via monthly-aligned net return correlations.
    monthly = {}
    for k in keys:
        leg = results[k]["full"].leg
        q_idx = -1 if leg == "top" else 0
        m_map = {}
        for per in periods[k]:
            ym = (per.exit_date.year, per.exit_date.month)
            m_map[ym] = m_map.get(ym, 0.0) + (per.q_excess[q_idx] - per.cost[leg])
        monthly[k] = m_map
    all_months = sorted({ym for m in monthly.values() for ym in m})
    corr = np.eye(n_trials)
    if len(all_months) >= 3 and n_trials > 1:
        mat = np.array([[monthly[k].get(ym, np.nan) for ym in all_months] for k in keys], float)
        for i in range(n_trials):
            for j in range(i + 1, n_trials):
                ok = np.isfinite(mat[i]) & np.isfinite(mat[j])
                if ok.sum() >= 3 and np.std(mat[i, ok]) > 0 and np.std(mat[j, ok]) > 0:
                    c_ij = float(np.corrcoef(mat[i, ok], mat[j, ok])[0, 1])
                    corr[i, j] = corr[j, i] = c_ij
                else:
                    corr[i, j] = corr[j, i] = 0.0
    n_eff = sharpe.effective_trials(corr)
    emax_ann = sharpe.expected_max_sr(var_sr, n_eff)

    run_id = uuid.uuid4().hex
    as_of = max(p.dates[-1] for p in panels.values())
    con.execute("INSERT INTO alpha_runs VALUES (?,?,?,?,?,?)", [run_id, utc_now(), as_of, cfg.sha256, METHOD_VERSION, n_trials])
    verdicts = {}
    for k, q, qo in zip(keys, qv, q_oos):
        sid, u, hname = k
        summ = results[k]
        status, why, econ = verdict(summ["in_sample"], summ["out_of_sample"], float(q), cfg, cfg.min_periods[hname], float(qo))
        verdicts[k] = (status, econ)
        d = sharpe.psr(summ["full"].net_series, emax_ann / np.sqrt(ppy[k]))
        ps = sharpe.psr(summ["full"].net_series, 0.0)
        con.execute("INSERT INTO alpha_verdicts VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [run_id, sid, u, hname, status, econ, why, _clean(ps), _clean(d), summ["full"].leg])
        for name, s in summ.items():
            vals = [run_id, sid, u, hname, name, s.start, s.end, s.n, s.mean_universe, s.mean_ic, s.ic_t, s.ic_p,
                    float(q) if name == "in_sample" else float(qo) if name == "out_of_sample" else None, s.ic_hit, s.leg, s.gross, s.net, s.net_se, s.net_t,
                    s.net_p, s.net_ci[0], s.net_ci[1], s.net_hit, s.vs_bench, s.turnover, s.cost, s.ann_net, s.ann_ir,
                    s.q_excess, s.se_method]
            con.execute(f"INSERT INTO alpha_results VALUES ({','.join('?' * len(vals))})", [_clean(v) for v in vals])
        con.executemany("INSERT INTO alpha_periods VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        [[run_id, sid, u, hname, x.signal_date, x.entry_date, x.exit_date, x.n, _clean(x.ic),
                          _clean(x.q_excess), _clean(x.universe_ret), _clean(x.bench_ret), _clean(x.cost[summ['full'].leg])]
                         for x in periods[k]])
    return run_id, {"periods": periods, "results": results, "verdicts": verdicts, "n_eff": n_eff}
