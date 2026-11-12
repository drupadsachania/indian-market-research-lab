"""Pattern engine: registers hypotheses, splits each sample in-sample / out-of-sample at a fixed date,
estimates the effect with robust standard errors, adjusts for multiple testing within each family,
and records a verdict. Patterns are descriptive history, never treated as investment opportunities.

Every hypothesis states the seven things the research rules require: description (title and
definition), sample size and period (stored per sample), statistical evidence (effect, robust
SE, p, BH q, bootstrap interval, consistency by calendar year), limitations, alternative
explanations, and out-of-sample status (the verdict).

Verdict rules (alpha from config/patterns.yaml):
  insufficient_data  either group has fewer than min_effective_obs independent observations, in-sample
                     or out-of-sample
  not_significant    in-sample BH q >= alpha
  validated_oos      in-sample q < alpha, and out-of-sample effect has the same sign with one-sided p < alpha
  weakened_oos       in-sample q < alpha, out-of-sample same sign but p >= alpha
  failed_oos         in-sample q < alpha, out-of-sample sign reversed
  data_unavailable   the series the hypothesis needs is not loaded (registered so the gap stays visible)"""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import dataclass, field
from datetime import date

import duckdb
import numpy as np

from imrl.config import load_yaml, utc_now
from imrl.patterns import stats

METHOD_VERSION = "patterns-v1"


@dataclass
class Hypothesis:
    id: str
    family: str
    title: str
    definition: str
    effect_label: str
    alternatives: list[str]
    limitations: list[str]
    short_history: bool = False       # uses short_split_date
    data_status: str = "available"
    needs: str = ""                   # for data_unavailable: what would make it testable

    def spec_hash(self) -> str:
        spec = {k: getattr(self, k) for k in ("id", "family", "title", "definition", "effect_label", "short_history")}
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


@dataclass
class Sample:
    """One observation per row. y = outcome; d = condition (0/1 dummy, or a continuous regressor);
    controls = extra regressors. t_obs = date the condition is observed; t_known = date the outcome is
    fully known (t_obs for same-period outcomes, the h-th next session for forward returns)."""
    t_obs: list[date]
    t_known: list[date]
    y: np.ndarray
    d: np.ndarray
    controls: np.ndarray | None = None
    horizon: int = 1                  # sessions per outcome (sets HAC lags and the effective-n divisor)
    binary: bool = True
    clusters: list | None = None
    unit: str = "log return"
    mean_only: bool = False           # test mean(y) = 0: the design is just a constant


@dataclass
class Settings:
    split: date
    short_split: date
    alpha: float = 0.05
    horizon: int = 21
    min_eff: int = 10
    reps: int = 2000
    seed: int = 0

    @classmethod
    def load(cls, settings) -> "Settings":
        c = load_yaml(settings.config_dir / "patterns.yaml")
        return cls(c["split_date"], c["short_split_date"], c["alpha"], c["horizon_sessions"], c["min_effective_obs"],
                   c["bootstrap"]["reps"], c["bootstrap"]["seed"])


@dataclass
class Estimate:
    sample: str
    start: date | None
    end: date | None
    n: int
    n_cond: int | None
    n_eff: float | None
    effect: float | None = None
    se: float | None = None
    t: float | None = None
    p: float | None = None
    q: float | None = None
    ci: tuple = (None, None)
    boot: tuple = (None, None)
    mean_cond: float | None = None
    mean_other: float | None = None
    method: str = ""
    ok: bool = True                   # enough data
    df: int = 0


def _design(s: Sample, idx: np.ndarray) -> np.ndarray:
    if s.mean_only:
        return np.ones((len(idx), 1))
    cols = [np.ones(len(idx)), s.d[idx]]
    if s.controls is not None:
        c = s.controls[idx]
        cols += [c] if c.ndim == 1 else list(c.T)
    return np.column_stack(cols)


def estimate(s: Sample, idx: np.ndarray, label: str, cfg: Settings, bootstrap: bool = False,
             min_eff: float | None = None) -> Estimate:
    """min_eff overrides cfg.min_eff (used only for the descriptive by-year estimates)."""
    need = cfg.min_eff if min_eff is None else min_eff
    idx = np.asarray(idx, int)
    n = len(idx)
    dates = [s.t_obs[i] for i in idx]
    e = Estimate(label, min(dates) if n else None, max(dates) if n else None, n, None, None)
    h = max(1, s.horizon)
    if s.binary:
        n1 = int(s.d[idx].sum()) if n else 0
        e.n_cond = n1
        e.n_eff = min(n1, n - n1) / h if s.clusters is None else None
        if s.clusters is not None:
            cl = np.asarray(s.clusters, dtype=object)[idx] if n else np.array([])
            g1 = len(set(cl[s.d[idx] == 1])) if n else 0
            g0 = len(set(cl[s.d[idx] == 0])) if n else 0
            e.n_eff = float(min(g1, g0))
        enough = e.n_eff >= need
    else:
        e.n_eff = n / h
        enough = e.n_eff >= 3 * need
    if n < 5 or not enough:
        e.ok = False
        return e
    X, y = _design(s, idx), s.y[idx]
    cl = None if s.clusters is None else np.asarray(s.clusters, dtype=object)[idx]
    if cl is not None:
        cl = np.unique(cl, return_inverse=True)[1]
    r = stats.ols(y, X, lags=None if h == 1 and cl is None else h, clusters=cl)
    c = 0 if s.mean_only else 1
    e.effect, e.se, e.t, e.p, e.method = float(r.beta[c]), float(r.se[c]), float(r.t[c]), float(r.p[c]), r.method
    tc = float(stats.sps.t.ppf(1 - cfg.alpha / 2, r.df))
    e.ci = (e.effect - tc * e.se, e.effect + tc * e.se)
    e.df = r.df
    if s.binary:
        m = s.d[idx] == 1
        e.mean_cond, e.mean_other = float(y[m].mean()), float(y[~m].mean())
    if bootstrap:
        e.boot = stats.block_bootstrap(y, X, c, block=max(h, stats.default_lags(n) + 1), reps=cfg.reps,
                                       seed=cfg.seed, clusters=cl)
    return e


def evaluate(h: Hypothesis, s: Sample, cfg: Settings) -> list[Estimate]:
    split = cfg.short_split if h.short_history else cfg.split
    t_obs, t_known = np.array(s.t_obs), np.array(s.t_known)
    is_idx = np.flatnonzero(t_known <= split)          # outcome fully known by the split: no leakage
    oos_idx = np.flatnonzero(t_obs > split)            # condition observed after the split
    out = [estimate(s, is_idx, "in_sample", cfg, bootstrap=True),
           estimate(s, oos_idx, "out_of_sample", cfg),
           estimate(s, np.arange(len(s.y)), "full", cfg, bootstrap=True)]
    oos = out[1]
    if out[0].ok and oos.ok and oos.t is not None:
        oos.p = stats.one_sided_p(oos.t, oos.df, out[0].effect)
    years = sorted({d.year for d in s.t_obs})
    for yr in years:
        yi = np.flatnonzero(np.array([d.year == yr for d in s.t_obs]))
        e = estimate(s, yi, f"year:{yr}", cfg, min_eff=2)   # descriptive consistency check only
        if e.ok:
            out.append(e)
    return out


def verdict(est: list[Estimate], cfg: Settings) -> tuple[str, str]:
    ins, oos = est[0], est[1]
    if not ins.ok or not oos.ok:
        which = "in-sample" if not ins.ok else "out-of-sample"
        e = ins if not ins.ok else oos
        return "insufficient_data", (f"{which}: {e.n} observations, {e.n_eff or 0:.1f} independent in the smaller "
                                     f"group (need {cfg.min_eff})")
    if ins.q is None or math.isnan(ins.q) or ins.q >= cfg.alpha:
        return "not_significant", f"in-sample q = {ins.q:.3f} (BH within family) >= {cfg.alpha}"
    if np.sign(oos.effect) != np.sign(ins.effect):
        return "failed_oos", "significant in-sample, but the out-of-sample effect has the opposite sign"
    if oos.p < cfg.alpha:
        return "validated_oos", f"in-sample q = {ins.q:.3f}; out-of-sample same sign, one-sided p = {oos.p:.3f}"
    return "weakened_oos", f"in-sample q = {ins.q:.3f}; out-of-sample same sign but one-sided p = {oos.p:.3f}"


def register(con: duckdb.DuckDBPyConnection, hyps: list[Hypothesis]) -> None:
    """Insert new hypotheses; refuse silently changed definitions (a changed spec needs a new id)."""
    for h in hyps:
        row = con.execute("SELECT spec_sha256 FROM pattern_hypotheses WHERE hypothesis_id = ?", [h.id]).fetchall()
        if row and row[0][0] != h.spec_hash():
            raise ValueError(f"hypothesis {h.id} definition changed since registration; give it a new id")
        if not row:
            con.execute("INSERT INTO pattern_hypotheses VALUES (?,?,?,?,?,?,?,?,?,?)",
                        [h.id, h.family, h.title, h.definition, h.effect_label, "\n".join(h.alternatives),
                         "\n".join(h.limitations), h.data_status, h.spec_hash(), utc_now().replace(tzinfo=None)])


def run(con: duckdb.DuckDBPyConnection, cfg: Settings, items: list[tuple[Hypothesis, Sample | None]],
        data_as_of: date | None) -> str:
    register(con, [h for h, _ in items])
    run_id = uuid.uuid4().hex
    results: dict[str, list[Estimate]] = {}
    for h, s in items:
        if s is not None and h.data_status == "available":
            results[h.id] = evaluate(h, s, cfg)
    for fam in {h.family for h, _ in items}:                    # BH within each family, in-sample
        ids = [h.id for h, _ in items if h.family == fam and h.id in results and results[h.id][0].ok]
        qs = stats.bh_qvalues([results[i][0].p for i in ids])
        for i, q in zip(ids, qs):
            results[i][0].q = float(q)
    con.execute("INSERT INTO pattern_runs VALUES (?,?,?,?,?,?,?)",
                [run_id, utc_now().replace(tzinfo=None), data_as_of, cfg.split, cfg.short_split, METHOD_VERSION,
                 len(items)])
    rows, verdicts = [], []
    for h, _ in items:
        if h.id not in results:
            verdicts.append([run_id, h.id, "data_unavailable", h.needs or "required series not loaded"])
            continue
        for e in results[h.id]:
            rows.append([run_id, h.id, e.sample, e.start, e.end, e.n, e.n_cond, e.n_eff, e.effect, e.se, e.t, e.p,
                         e.q, e.ci[0], e.ci[1], e.boot[0], e.boot[1], e.mean_cond, e.mean_other, e.method])
        verdicts.append([run_id, h.id, *verdict(results[h.id], cfg)])
    con.executemany(f"INSERT INTO pattern_results VALUES ({','.join('?' * 20)})", rows)
    con.executemany("INSERT INTO pattern_verdicts VALUES (?,?,?,?)", verdicts)
    return run_id
