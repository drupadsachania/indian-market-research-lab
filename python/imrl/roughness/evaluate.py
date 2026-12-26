"""Full §5 & §6.4 validation runner for Roughness Forecaster v1 (Spec v1.1)."""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from imrl.config import Settings, load_yaml, utc_now
from imrl.roughness import features as F
from imrl.roughness import ledger
from imrl.roughness import model as M
from imrl.roughness import score as S


def _date_iso(d: Any) -> str | None:
    return d.isoformat() if isinstance(d, date) else (str(d) if d is not None else None)


def placebo_effect(
    residuals: np.ndarray,
    dates: np.ndarray,
    flag_mask: np.ndarray,
    unflagged_mask: np.ndarray,
    *,
    min_rows: int = 5,
    lags: int = 10,
    max_abs_pct: float = 0.03,
) -> dict[str, Any]:
    """Daily excess residual (flagged minus same-session unflagged mean), pooled to >= min_rows."""
    valid = np.isfinite(residuals)
    fm = flag_mask & valid
    um = unflagged_mask & valid
    if not np.any(fm) or not np.any(um):
        return {
            "n_rows": 0,
            "n_groups": 0,
            "mean_log_diff": 0.0,
            "se": 0.0,
            "t_stat": 0.0,
            "extra_range_pct": 0.0,
            "ci_low_pct": 0.0,
            "ci_high_pct": 0.0,
            "passes_g0": False,
        }

    unflagged_by_d: dict[Any, list[int]] = {}
    flagged_by_d: dict[Any, list[int]] = {}
    for i in np.flatnonzero(um):
        unflagged_by_d.setdefault(dates[i], []).append(int(i))
    for i in np.flatnonzero(fm):
        if dates[i] in unflagged_by_d:
            flagged_by_d.setdefault(dates[i], []).append(int(i))

    if not flagged_by_d:
        return {
            "n_rows": 0,
            "n_groups": 0,
            "mean_log_diff": 0.0,
            "se": 0.0,
            "t_stat": 0.0,
            "extra_range_pct": 0.0,
            "ci_low_pct": 0.0,
            "ci_high_pct": 0.0,
            "passes_g0": False,
        }

    groups: list[list[float]] = []
    buf: list[float] = []
    total_rows = 0
    for d in sorted(flagged_by_d.keys()):
        u_mean = float(np.mean(residuals[unflagged_by_d[d]]))
        excess = [float(residuals[idx]) - u_mean for idx in flagged_by_d[d]]
        total_rows += len(excess)
        buf.extend(excess)
        if len(buf) >= min_rows:
            groups.append(buf)
            buf = []
    if buf:
        if groups:
            groups[-1].extend(buf)
        else:
            groups.append(buf)

    grp_means = np.array([float(np.mean(g)) for g in groups], dtype=np.float64)
    mu, se, t_stat = S.newey_west_tstat(grp_means, lags=lags)
    extra_pct = math.exp(mu) - 1.0
    ci_low = math.exp(mu - 1.96 * se) - 1.0
    ci_high = math.exp(mu + 1.96 * se) - 1.0
    passes = (abs(ci_low) <= max_abs_pct) and (abs(ci_high) <= max_abs_pct) and len(groups) >= 2
    return {
        "n_rows": total_rows,
        "n_groups": len(groups),
        "mean_log_diff": float(mu),
        "se": float(se),
        "t_stat": float(t_stat),
        "extra_range_pct": float(extra_pct),
        "ci_low_pct": float(ci_low),
        "ci_high_pct": float(ci_high),
        "passes_g0": bool(passes),
    }


def build_shifted_results_placebo(panel: dict[str, Any], shift_sessions: int = 30) -> np.ndarray:
    """Shift known-calendar `results_next` flags earlier by `shift_sessions` trading sessions (§6.4 G0)."""
    n = int(panel["n"])
    sessions: list[date] = panel["sessions"]
    sess_idx = {d: i for i, d in enumerate(sessions)}
    s_dates = panel["session_date"]
    iids = panel["instrument_id"]
    rn = panel["results_next"]
    known = panel["calendar_state"] == "known"

    shifted_keys: set[tuple[date, str]] = set()
    for i in np.flatnonzero((rn > 0.5) & known):
        idx = sess_idx.get(s_dates[i])
        if idx is not None and idx >= shift_sessions:
            shifted_keys.add((sessions[idx - shift_sessions], str(iids[i])))

    out = np.zeros(n, dtype=bool)
    for i in range(n):
        if (s_dates[i], str(iids[i])) in shifted_keys:
            out[i] = True
    return out


def run_g0_placebos(
    panel: dict[str, Any],
    base_y_hat: np.ndarray,
    score_mask: np.ndarray,
    *,
    shift_sessions: int = 30,
    max_abs_pct: float = 0.03,
    lags: int = 10,
) -> dict[str, Any]:
    """Run both §6.4 G0 placebos: (a) routine filings, (b) results_next shifted -30 sessions."""
    res = panel["y_next"] - base_y_hat
    known = panel["calendar_state"] == "known"
    any_r2 = (
        (panel["results_next"] > 0.5)
        | (panel["results_today"] > 0.5)
        | (panel["results_prev"] > 0.5)
        | (panel["other_next"] > 0.5)
        | (panel["other_today"] > 0.5)
    )
    any_r3 = (
        (panel["outcome"] > 0.5)
        | (panel["deal"] > 0.5)
        | (panel["capital"] > 0.5)
        | (panel["people_legal"] > 0.5)
        | (panel["query"] > 0.5)
    )

    mask_a = score_mask & known & panel["an_loaded"] & np.isfinite(base_y_hat)
    flag_a = mask_a & (panel["routine"] > 0.5) & (~any_r2) & (~any_r3)
    unflagged_a = mask_a & (panel["routine"] <= 0.5) & (~any_r2) & (~any_r3)
    res_a = placebo_effect(res, panel["session_date"], flag_a, unflagged_a, lags=lags, max_abs_pct=max_abs_pct)

    mask_b = score_mask & known & np.isfinite(base_y_hat)
    shifted = build_shifted_results_placebo(panel, shift_sessions=shift_sessions)
    flag_b = mask_b & shifted & (~any_r2)
    unflagged_b = mask_b & (~shifted) & (~any_r2)
    res_b = placebo_effect(res, panel["session_date"], flag_b, unflagged_b, lags=lags, max_abs_pct=max_abs_pct)

    return {
        "routine": res_a,
        "shifted_30": res_b,
        "passes": bool(res_a["passes_g0"] and res_b["passes_g0"]),
    }


def g4e_event_calibration(
    panel: dict[str, Any],
    wf: dict[str, Any],
    score_mask: np.ndarray,
    *,
    ratio_min: float = 0.80,
    ratio_max: float = 1.25,
) -> dict[str, Any]:
    """Gate G4e: observed/predicted p_double in [0.80, 1.25] on results_next and results_today."""
    ln2 = math.log(2.0)
    finite_pool = (
        score_mask
        & np.isfinite(panel["y_next"])
        & np.isfinite(panel["L_21"])
        & np.isfinite(wf["p_double"])
    )
    is_dbl = (panel["y_next"] - panel["L_21"]) >= ln2

    def _slice(m: np.ndarray) -> dict[str, Any]:
        cnt = int(np.sum(m))
        if cnt == 0:
            return {"n": 0, "obs_double": 0.0, "pred_double": 0.0, "ratio": 0.0, "passes": False}
        obs = float(np.mean(is_dbl[m]))
        pred = float(np.mean(wf["p_double"][m]))
        ratio = (obs / pred) if pred > 1e-12 else 0.0
        return {
            "n": cnt,
            "obs_double": obs,
            "pred_double": pred,
            "ratio": ratio,
            "passes": bool(ratio_min <= ratio <= ratio_max),
        }

    rn = _slice(finite_pool & (panel["results_next"] > 0.5))
    rt = _slice(finite_pool & (panel["results_today"] > 0.5))
    rt_only = _slice(finite_pool & (panel["results_today"] > 0.5) & (panel["results_next"] <= 0.5))
    return {
        "results_next": rn,
        "results_today": rt,
        "results_today_only": rt_only,
        "passes": bool(rn["passes"] and rt["passes"]),
    }


def g6_slice_check(
    panel: dict[str, Any],
    y_cand: np.ndarray,
    y_base: np.ndarray,
    eval_mask: np.ndarray,
    *,
    max_worse: float = 0.01,
    lags: int = 10,
) -> dict[str, Any]:
    """Gate G6: no calendar year and no turnover tertile > 1.0% worse than layer below."""
    m = eval_mask & np.isfinite(panel["y_next"]) & np.isfinite(y_cand) & np.isfinite(y_base)
    n_dates = panel["next_session"]
    s_dates = panel["session_date"]
    log_med60 = panel["log_med60"]

    # By calendar year (of outcome session t+1)
    years = sorted({nd.year for nd in n_dates[m] if nd is not None})
    by_year: dict[str, Any] = {}
    for yr in years:
        ym = m & np.array([nd is not None and nd.year == yr for nd in n_dates], dtype=bool)
        by_year[str(yr)] = S.daily_mse_comparison(
            panel["y_next"][ym], y_cand[ym], y_base[ym], s_dates[ym], lags=lags
        )

    # By cross-sectional turnover tertile per session_date
    tertile_idx = np.full(int(panel["n"]), -1, dtype=np.int8)
    by_s: dict[Any, list[int]] = {}
    for i in np.flatnonzero(m):
        by_s.setdefault(s_dates[i], []).append(int(i))
    for idxs in by_s.values():
        arr = np.array(idxs, dtype=np.int64)
        vals = log_med60[arr]
        q1, q2 = np.quantile(vals, [1.0 / 3.0, 2.0 / 3.0])
        t_vals = np.where(vals <= q1, 0, np.where(vals <= q2, 1, 2))
        tertile_idx[arr] = t_vals

    by_tertile: dict[str, Any] = {}
    for t_id, label in ((0, "low"), (1, "mid"), (2, "high")):
        tm = m & (tertile_idx == t_id)
        by_tertile[label] = S.daily_mse_comparison(
            panel["y_next"][tm], y_cand[tm], y_base[tm], s_dates[tm], lags=lags
        )

    year_ok = all(v["loss_cut_pct"] >= -max_worse for v in by_year.values() if v["n_sessions"] > 0)
    tert_ok = all(v["loss_cut_pct"] >= -max_worse for v in by_tertile.values() if v["n_sessions"] > 0)
    return {
        "by_year": by_year,
        "by_turnover_tertile": by_tertile,
        "passes": bool(year_ok and tert_ok),
    }


def diagnostics_bundle(
    panel: dict[str, Any],
    wf_cand: dict[str, Any],
    wf_base: dict[str, Any],
    score_mask: np.ndarray,
    locked_score_mask: np.ndarray,
    *,
    event_mask: np.ndarray | None = None,
    lags: int = 10,
) -> dict[str, Any]:
    """§5 diagnostics: True Range, locked-row shares, locked-inclusive G4/G5, close-up share."""
    tr = panel["tr_next"]
    yc = wf_cand["y_hat"]
    yb = wf_base["y_hat"]
    s_dates = panel["session_date"]
    ln2 = math.log(2.0)

    tr_m = score_mask & np.isfinite(tr) & np.isfinite(yc) & np.isfinite(yb)
    tr_overall = S.daily_mse_comparison(tr[tr_m], yc[tr_m], yb[tr_m], s_dates[tr_m], lags=lags)
    tr_event = None
    if event_mask is not None:
        tr_ev_m = tr_m & event_mask
        tr_event = S.pooled_event_mse_comparison(tr[tr_ev_m], yc[tr_ev_m], yb[tr_ev_m], s_dates[tr_ev_m], np.ones(int(np.sum(tr_ev_m)), dtype=bool), lags=lags)

    # Locked row shares (event vs other)
    all_ev = (panel["results_next"] > 0.5) | (panel["results_today"] > 0.5) | (panel["results_prev"] > 0.5)
    elig_total = score_mask | locked_score_mask
    n_ev_tot = int(np.sum(elig_total & all_ev))
    n_ev_lock = int(np.sum(locked_score_mask & all_ev))
    n_oth_tot = int(np.sum(elig_total & (~all_ev)))
    n_oth_lock = int(np.sum(locked_score_mask & (~all_ev)))

    # G4 & G5 counting locked rows as double-range when true range >= 2x normal
    pool_ok = np.isfinite(yc) & np.isfinite(panel["L_21"]) & np.isfinite(wf_cand["p_double"])
    norm_m = score_mask & pool_ok & np.isfinite(panel["y_next"])
    lock_m = locked_score_mask & pool_ok & np.isfinite(tr)
    comb_m = norm_m | lock_m
    cal_with_locked: dict[str, Any] = {"n": 0}
    if np.any(comb_m):
        is_dbl_comb = np.zeros(int(panel["n"]), dtype=bool)
        is_dbl_comb[norm_m] = (panel["y_next"][norm_m] - panel["L_21"][norm_m]) >= ln2
        is_dbl_comb[lock_m] = (tr[lock_m] - panel["L_21"][lock_m]) >= ln2
        pdbl = wf_cand["p_double"][comb_m]
        idbl = is_dbl_comb[comb_m]
        q90 = float(np.quantile(pdbl, 0.90))
        top10 = pdbl >= q90
        obs_top = float(np.mean(idbl[top10])) if np.any(top10) else 0.0
        pred_top = float(np.mean(pdbl[top10])) if np.any(top10) else 0.0
        obs_all = float(np.mean(idbl))
        cal_with_locked = {
            "n": int(np.sum(comb_m)),
            "n_locked_included": int(np.sum(lock_m)),
            "top10_obs_double": obs_top,
            "top10_pred_double": pred_top,
            "top10_p_double_ratio": (obs_top / pred_top) if pred_top > 1e-12 else 0.0,
            "overall_obs_double": obs_all,
            "g5_lift": (obs_top / obs_all) if obs_all > 1e-12 else 0.0,
        }

    # Close-up share in top 10th of p_double vs overall
    cu_m = score_mask & np.isfinite(wf_cand["p_double"]) & panel["has_close_up"]
    close_up_info: dict[str, Any] = {"n": 0}
    if np.any(cu_m):
        pd_cu = wf_cand["p_double"][cu_m]
        cu_vals = panel["close_up_next"][cu_m]
        q90_cu = float(np.quantile(pd_cu, 0.90))
        t10_cu = pd_cu >= q90_cu
        close_up_info = {
            "n": int(np.sum(cu_m)),
            "top10_close_up_share": float(np.mean(cu_vals[t10_cu])) if np.any(t10_cu) else 0.0,
            "overall_close_up_share": float(np.mean(cu_vals)),
        }

    return {
        "true_range_overall": tr_overall,
        "true_range_event": tr_event,
        "locked_rows": {
            "event_locked": n_ev_lock,
            "event_total": n_ev_tot,
            "event_locked_share": (n_ev_lock / n_ev_tot) if n_ev_tot else 0.0,
            "other_locked": n_oth_lock,
            "other_total": n_oth_tot,
            "other_locked_share": (n_oth_lock / n_oth_tot) if n_oth_tot else 0.0,
        },
        "cal_with_locked": cal_with_locked,
        "close_up_top10": close_up_info,
    }


def individual_flag_effects(
    panel: dict[str, Any],
    base_y_hat: np.ndarray,
    eval_mask: np.ndarray,
    flag_names: tuple[str, ...],
    unflagged_mask: np.ndarray,
    wf_cand: dict[str, Any],
    *,
    lags: int = 10,
) -> dict[str, Any]:
    """Empirical excess residual effect (with 95% CI) and mean OLS beta for each flag."""
    res = panel["y_next"] - base_y_hat
    cols = wf_cand["cols"]
    betas_hist = wf_cand.get("betas_history") or []
    out: dict[str, Any] = {}
    for fname in flag_names:
        fm = eval_mask & (panel[fname] > 0.5)
        eff = placebo_effect(res, panel["session_date"], fm, eval_mask & unflagged_mask, lags=lags)
        mean_beta = None
        if fname in cols and betas_hist:
            j = cols.index(fname) + 1
            mean_beta = float(np.mean([float(b[j]) for _, b in betas_hist]))
        out[fname] = {
            "n_rows": eff["n_rows"],
            "n_groups": eff["n_groups"],
            "extra_range_pct": eff["extra_range_pct"],
            "ci_low_pct": eff["ci_low_pct"],
            "ci_high_pct": eff["ci_high_pct"],
            "t_stat": eff["t_stat"],
            "mean_ols_beta": mean_beta,
        }
    return out


def _g4_pass(cal: dict[str, Any], gates_cfg: dict[str, Any]) -> bool:
    if cal.get("n", 0) == 0:
        return False
    g4 = gates_cfg["G4"]
    return bool(
        g4["slope_min"] <= cal["slope"] <= g4["slope_max"]
        and g4["band_cov_min"] <= cal["band_coverage"] <= g4["band_cov_max"]
        and g4["p_double_ratio_min"] <= cal["top10_p_double_ratio"] <= g4["p_double_ratio_max"]
    )


def _g5_pass(cal: dict[str, Any], gates_cfg: dict[str, Any]) -> bool:
    return bool(cal.get("n", 0) > 0 and cal["g5_lift"] >= gates_cfg["G5"]["min_lift"])


def _check_r1_gates(
    panel: dict[str, Any],
    wf_r1: dict[str, Any],
    wf_r0: dict[str, Any],
    wf_nomkt: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    gates_cfg = cfg["gates"]
    lags = int(cfg["walkforward"]["newey_west_lags"])
    sm = wf_r1["score_mask"] & wf_r0["score_mask"]
    yt = panel["y_next"][sm]
    y1 = wf_r1["y_hat"][sm]
    y0 = wf_r0["y_hat"][sm]
    ynm = wf_nomkt["y_hat"][sm]
    sd = panel["session_date"][sm]
    nd = panel["next_session"][sm]

    mse_cmp = S.daily_mse_comparison(yt, y1, y0, sd, lags=lags)
    ql = S.qlike_comparison(yt, y1, y0, sd, nd, lags=lags)
    nomkt_cmp = S.daily_mse_comparison(yt, ynm, y0, sd, lags=lags)
    cal = S.calibration_metrics(
        panel["y_next"][sm], wf_r1["y_hat"][sm], panel["L_21"][sm], wf_r1["p10"][sm], wf_r1["p90"][sm], wf_r1["p_double"][sm]
    )
    g6 = g6_slice_check(panel, wf_r1["y_hat"], wf_r0["y_hat"], sm, max_worse=gates_cfg["G6"]["max_worse"], lags=lags)
    diag = diagnostics_bundle(panel, wf_r1, wf_r0, sm, wf_r1["locked_score_mask"], lags=lags)

    g1_ok = bool(
        mse_cmp["loss_cut_pct"] >= gates_cfg["G1"]["min_loss_cut"]
        and mse_cmp["t_stat"] >= gates_cfg["G1"]["min_t"]
        and ql["qlike_diff"] > 0.0
    )
    g4_ok = _g4_pass(cal, gates_cfg)
    g5_ok = _g5_pass(cal, gates_cfg)
    return {
        "n_scored_rows": mse_cmp["n_rows"],
        "n_scored_sessions": mse_cmp["n_sessions"],
        "mse_comparison": mse_cmp,
        "qlike": ql,
        "r1_nomkt_vs_r0": nomkt_cmp,
        "calibration": cal,
        "g6_slices": g6,
        "diagnostics": diag,
        "gates": {
            "G1": g1_ok,
            "G4": g4_ok,
            "G5": g5_ok,
            "G6": g6["passes"],
        },
        "all_passed": bool(g1_ok and g4_ok and g5_ok and g6["passes"]),
    }


def _evaluate_r2_on_panel(
    panel: dict[str, Any],
    wf_r2: dict[str, Any],
    wf_base: dict[str, Any],
    cfg: dict[str, Any],
    *,
    run_placebos: bool = True,
) -> dict[str, Any]:
    gates_cfg = cfg["gates"]
    lags = int(cfg["walkforward"]["newey_west_lags"])
    sm = wf_r2["score_mask"] & wf_base["score_mask"]
    ev_m = (panel["results_next"] > 0.5) | (panel["results_today"] > 0.5) | (panel["results_prev"] > 0.5)
    ev_sm = sm & ev_m
    oth_sm = sm & (~ev_m)

    ev_cmp = S.pooled_event_mse_comparison(
        panel["y_next"], wf_r2["y_hat"], wf_base["y_hat"], panel["session_date"], ev_sm, lags=lags
    )
    ql_ev = S.qlike_comparison(
        panel["y_next"], wf_r2["y_hat"], wf_base["y_hat"], panel["session_date"], panel["next_session"], eval_mask=ev_sm, lags=lags
    )
    oth_cmp = S.daily_mse_comparison(
        panel["y_next"][oth_sm], wf_r2["y_hat"][oth_sm], wf_base["y_hat"][oth_sm], panel["session_date"][oth_sm], lags=lags
    )

    # First half vs second half of scored known-calendar sessions
    ev_sessions = sorted({d for d in panel["session_date"][sm] if d is not None})
    mid_d = ev_sessions[len(ev_sessions) // 2] if ev_sessions else date.today()
    h1_m = ev_sm & np.array([d < mid_d for d in panel["session_date"]], dtype=bool)
    h2_m = ev_sm & np.array([d >= mid_d for d in panel["session_date"]], dtype=bool)
    h1_cmp = S.pooled_event_mse_comparison(panel["y_next"], wf_r2["y_hat"], wf_base["y_hat"], panel["session_date"], h1_m, lags=lags)
    h2_cmp = S.pooled_event_mse_comparison(panel["y_next"], wf_r2["y_hat"], wf_base["y_hat"], panel["session_date"], h2_m, lags=lags)

    cal = S.calibration_metrics(
        panel["y_next"][sm], wf_r2["y_hat"][sm], panel["L_21"][sm], wf_r2["p10"][sm], wf_r2["p90"][sm], wf_r2["p_double"][sm]
    )
    g4e = g4e_event_calibration(
        panel, wf_r2, sm, ratio_min=gates_cfg["G4e"]["p_double_ratio_min"], ratio_max=gates_cfg["G4e"]["p_double_ratio_max"]
    )
    g6 = g6_slice_check(panel, wf_r2["y_hat"], wf_base["y_hat"], sm, max_worse=gates_cfg["G6"]["max_worse"], lags=lags)
    diag = diagnostics_bundle(panel, wf_r2, wf_base, sm, wf_r2["locked_score_mask"], event_mask=ev_m, lags=lags)
    flags_eff = individual_flag_effects(
        panel, wf_base["y_hat"], sm, F.R2_BASE_COLS, ~ev_m, wf_r2, lags=lags
    )
    g0 = (
        run_g0_placebos(
            panel,
            wf_base["y_hat"],
            sm,
            shift_sessions=int(gates_cfg["G0"]["placebo_shift_sessions"]),
            max_abs_pct=float(gates_cfg["G0"]["placebo_max_abs_pct"]),
            lags=lags,
        )
        if run_placebos
        else None
    )

    g2_ok = bool(
        ev_cmp["loss_cut_pct"] >= gates_cfg["G2"]["min_event_loss_cut"]
        and ev_cmp["t_stat"] >= gates_cfg["G2"]["min_t"]
        and ql_ev["qlike_diff"] > 0.0
        and h1_cmp["loss_cut_pct"] > 0.0
        and h2_cmp["loss_cut_pct"] > 0.0
        and oth_cmp["loss_cut_pct"] >= -gates_cfg["G2"]["other_max_worse"]
    )
    g4_ok = _g4_pass(cal, gates_cfg)
    g5_ok = _g5_pass(cal, gates_cfg)
    g0_ok = True if g0 is None else bool(g0["passes"])
    return {
        "n_scored_sessions": len(ev_sessions),
        "n_results_next": int(np.sum(sm & (panel["results_next"] > 0.5))),
        "n_results_today": int(np.sum(sm & (panel["results_today"] > 0.5))),
        "event_mse": ev_cmp,
        "qlike_event": ql_ev,
        "other_mse": oth_cmp,
        "half_1_event": h1_cmp,
        "half_2_event": h2_cmp,
        "calibration": cal,
        "g4e": g4e,
        "g6_slices": g6,
        "g0_placebos": g0,
        "diagnostics": diag,
        "flag_effects": flags_eff,
        "gates": {
            "G0": g0_ok,
            "G2": g2_ok,
            "G4": g4_ok,
            "G4e": g4e["passes"],
            "G5": g5_ok,
            "G6": g6["passes"],
        },
        "all_passed": bool(g0_ok and g2_ok and g4_ok and g4e["passes"] and g5_ok and g6["passes"]),
    }


def _evaluate_r3_on_panel(
    panel: dict[str, Any],
    wf_r3: dict[str, Any],
    wf_r2: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    gates_cfg = cfg["gates"]
    lags = int(cfg["walkforward"]["newey_west_lags"])
    sm = wf_r3["score_mask"] & wf_r2["score_mask"]
    r3_m = (
        (panel["outcome"] > 0.5)
        | (panel["deal"] > 0.5)
        | (panel["capital"] > 0.5)
        | (panel["people_legal"] > 0.5)
        | (panel["query"] > 0.5)
    )
    r3_sm = sm & r3_m
    oth_sm = sm & (~r3_m)

    flag_cmp = S.pooled_event_mse_comparison(
        panel["y_next"], wf_r3["y_hat"], wf_r2["y_hat"], panel["session_date"], r3_sm, lags=lags
    )
    ql_flag = S.qlike_comparison(
        panel["y_next"], wf_r3["y_hat"], wf_r2["y_hat"], panel["session_date"], panel["next_session"], eval_mask=r3_sm, lags=lags
    )
    oth_cmp = S.daily_mse_comparison(
        panel["y_next"][oth_sm], wf_r3["y_hat"][oth_sm], wf_r2["y_hat"][oth_sm], panel["session_date"][oth_sm], lags=lags
    )

    # 2022-2023 vs 2024-2026 separate report (§6.4)
    n_dates = panel["next_session"]
    m_2223 = np.array([nd is not None and nd.year <= 2023 for nd in n_dates], dtype=bool)
    m_2426 = np.array([nd is not None and nd.year >= 2024 for nd in n_dates], dtype=bool)
    split_22_23 = {
        "flagged": S.pooled_event_mse_comparison(panel["y_next"], wf_r3["y_hat"], wf_r2["y_hat"], panel["session_date"], r3_sm & m_2223, lags=lags),
        "other": S.daily_mse_comparison(panel["y_next"][oth_sm & m_2223], wf_r3["y_hat"][oth_sm & m_2223], wf_r2["y_hat"][oth_sm & m_2223], panel["session_date"][oth_sm & m_2223], lags=lags),
    }
    split_24_26 = {
        "flagged": S.pooled_event_mse_comparison(panel["y_next"], wf_r3["y_hat"], wf_r2["y_hat"], panel["session_date"], r3_sm & m_2426, lags=lags),
        "other": S.daily_mse_comparison(panel["y_next"][oth_sm & m_2426], wf_r3["y_hat"][oth_sm & m_2426], wf_r2["y_hat"][oth_sm & m_2426], panel["session_date"][oth_sm & m_2426], lags=lags),
    }

    cal = S.calibration_metrics(
        panel["y_next"][sm], wf_r3["y_hat"][sm], panel["L_21"][sm], wf_r3["p10"][sm], wf_r3["p90"][sm], wf_r3["p_double"][sm]
    )
    g6 = g6_slice_check(panel, wf_r3["y_hat"], wf_r2["y_hat"], sm, max_worse=gates_cfg["G6"]["max_worse"], lags=lags)
    diag = diagnostics_bundle(panel, wf_r3, wf_r2, sm, wf_r3["locked_score_mask"], event_mask=r3_m, lags=lags)
    flags_eff = individual_flag_effects(
        panel, wf_r2["y_hat"], sm, F.R3_FLAG_COLS, ~r3_m, wf_r3, lags=lags
    )

    g3_ok = bool(
        flag_cmp["loss_cut_pct"] >= gates_cfg["G3"]["min_flag_loss_cut"]
        and flag_cmp["t_stat"] >= gates_cfg["G3"]["min_t"]
        and ql_flag["qlike_diff"] > 0.0
        and oth_cmp["loss_cut_pct"] >= -gates_cfg["G3"]["other_max_worse"]
    )
    g4_ok = _g4_pass(cal, gates_cfg)
    g5_ok = _g5_pass(cal, gates_cfg)
    return {
        "n_scored_sessions": len({d for d in panel["session_date"][sm] if d is not None}),
        "flagged_mse": flag_cmp,
        "qlike_flagged": ql_flag,
        "other_mse": oth_cmp,
        "split_2022_2023": split_22_23,
        "split_2024_2026": split_24_26,
        "calibration": cal,
        "g6_slices": g6,
        "diagnostics": diag,
        "flag_effects": flags_eff,
        "gates": {
            "G3": g3_ok,
            "G4": g4_ok,
            "G5": g5_ok,
            "G6": g6["passes"],
        },
        "all_passed": bool(g3_ok and g4_ok and g5_ok and g6["passes"]),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# Roughness Forecaster {report['spec_version']} — Sealed Validation Report")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{report['generated_at_utc']}`")
    lines.append(f"- **Spec SHA-256:** `{report['hashes']['spec_sha256']}`")
    lines.append(f"- **Config SHA-256:** `{report['hashes']['config_sha256']}`")
    lines.append(f"- **Promoted Layers:** `{', '.join(report['promoted_layers'])}`")
    lines.append("")

    # Gate matrix
    lines.append("## Gate Summary")
    lines.append("")
    lines.append("| Layer / Window | Result | Gates |")
    lines.append("|---|---|---|")
    sa = report["step_a"]["R1"]
    lines.append(f"| R1 (Step A, 2018-02-09..2021-11-04) | {'PASS' if sa['all_passed'] else 'FAIL'} | `{sa['gates']}` |")
    c1 = report["step_a"]["C1"]
    lines.append(f"| C1 (Step A) | {c1['status']} | {c1['reason']} |")
    sc_r2 = report["step_c"]["R2"]
    lines.append(f"| R2 ({report['step_b']['chosen_variant']}, Step C) | {'PASS' if sc_r2['all_passed'] else 'FAIL'} | `{sc_r2['gates']}` |")
    sc_r3 = report["step_c"]["R3"]
    if sc_r3.get("status") == "NOT_OPENED":
        lines.append(f"| R3 (Step C) | NOT_OPENED | {sc_r3['reason']} |")
    else:
        lines.append(f"| R3 (Step C) | {'PASS' if sc_r3['all_passed'] else 'FAIL'} | `{sc_r3['gates']}` |")
    lines.append("")

    # Step A details
    lines.append("## Step A — Price Layer R1 (Sealed 2015-11-02 .. 2021-11-04)")
    lines.append("")
    m1 = sa["mse_comparison"]
    nm = sa["r1_nomkt_vs_r0"]
    c = sa["calibration"]
    lines.append(
        f"- **Scored:** {sa['n_scored_sessions']} sessions, {sa['n_scored_rows']:,} stock-days | "
        f"**Loss cut vs R0:** `{m1['loss_cut_pct']*100:+.2f}%` (t=`{m1['t_stat']:.2f}`, p=`{m1.get('p_value_one_sided', 1.0):.4g}`) | "
        f"**QLIKE diff:** `{sa['qlike']['qlike_diff']:+.5f}` (t=`{sa['qlike'].get('qlike_t_stat', 0.0):.2f}`)"
    )
    lines.append(f"- **R1 without market terms (inputs 1-8) vs R0:** `{nm['loss_cut_pct']*100:+.2f}%` (t=`{nm['t_stat']:.2f}`)")
    if c.get("n", 0) > 0:
        lines.append(
            f"- **Calibration:** slope=`{c['slope']:.3f}`, 80% cov=`{c['band_coverage']*100:.1f}%`, "
            f"top-10th p_double ratio=`{c['top10_p_double_ratio']:.3f}`, G5 lift=`{c['g5_lift']:.2f}x`"
        )
    lines.append(f"- **₹1 Crore Universe Loss Cut:** `{report['step_a']['universe_1cr']['mse_comparison']['loss_cut_pct']*100:+.2f}%` (t=`{report['step_a']['universe_1cr']['mse_comparison']['t_stat']:.2f}`)")
    lines.append("")

    # Step B details
    sb = report["step_b"]
    lines.append("## Step B — R2 Variant Selection (Dev 2018-02-09 .. 2021-12-31)")
    lines.append("")
    lines.append(f"- **Chosen Variant:** `{sb['chosen_variant']}` ({sb['selection_reason']})")
    for vname, vres in sb["variants"].items():
        em = vres["event_mse"]
        lines.append(f"  - `{vname}`: event loss cut vs {sb['base_layer']} = `{em['loss_cut_pct']*100:+.2f}%` (t=`{em['t_stat']:.2f}`, n=`{em['n_rows']}`)")
    lines.append("")

    # Step C R2
    lines.append("## Step C — Holdout Results Calendar R2 (2022-01-01 .. 2026-11-10)")
    lines.append("")
    ev = sc_r2["event_mse"]
    oth = sc_r2["other_mse"]
    lines.append(
        f"- **Scored:** {sc_r2['n_scored_sessions']} known-calendar sessions (`results_next={sc_r2['n_results_next']:,}`, `results_today={sc_r2['n_results_today']:,}`)"
    )
    lines.append(
        f"- **Event MSE cut vs {report['step_b']['base_layer']}:** `{ev['loss_cut_pct']*100:+.2f}%` (t=`{ev['t_stat']:.2f}`, p=`{ev.get('p_value_one_sided', 1.0):.4g}`) | "
        f"**Halves:** H1=`{sc_r2['half_1_event']['loss_cut_pct']*100:+.2f}%`, H2=`{sc_r2['half_2_event']['loss_cut_pct']*100:+.2f}%`"
    )
    lines.append(f"- **Non-event MSE cut:** `{oth['loss_cut_pct']*100:+.3f}%` | **QLIKE event diff:** `{sc_r2['qlike_event']['qlike_diff']:+.5f}`")
    g0 = sc_r2["g0_placebos"]
    lines.append(
        f"- **G0 Placebos:** routine=`{g0['routine']['extra_range_pct']*100:+.2f}%` (95% CI `[{g0['routine']['ci_low_pct']*100:+.2f}%, {g0['routine']['ci_high_pct']*100:+.2f}%]`), "
        f"shifted-30=`{g0['shifted_30']['extra_range_pct']*100:+.2f}%` (95% CI `[{g0['shifted_30']['ci_low_pct']*100:+.2f}%, {g0['shifted_30']['ci_high_pct']*100:+.2f}%]`)"
    )
    c2 = sc_r2["calibration"]
    g4e = sc_r2["g4e"]
    if c2.get("n", 0) > 0:
        lines.append(
            f"- **G4 / G4e / G5:** slope=`{c2['slope']:.3f}`, cov=`{c2['band_coverage']*100:.1f}%`, "
            f"top10 ratio=`{c2['top10_p_double_ratio']:.3f}`, G5 lift=`{c2['g5_lift']:.2f}x`, "
            f"`results_next` ratio=`{g4e['results_next']['ratio']:.3f}`, `results_today` ratio=`{g4e['results_today']['ratio']:.3f}`"
        )
    lines.append("")

    # Step C R3
    if sc_r3.get("status") != "NOT_OPENED":
        lines.append("## Step C — Holdout Evening PR Filings R3 (2022-01-01 .. 2026-11-10)")
        lines.append("")
        fm = sc_r3["flagged_mse"]
        om = sc_r3["other_mse"]
        lines.append(
            f"- **Scored:** {sc_r3['n_scored_sessions']} sessions | **R3-flagged MSE cut vs R2:** `{fm['loss_cut_pct']*100:+.2f}%` (t=`{fm['t_stat']:.2f}`, n=`{fm['n_rows']:,}`) | "
            f"**Other rows:** `{om['loss_cut_pct']*100:+.3f}%` | **QLIKE:** `{sc_r3['qlike_flagged']['qlike_diff']:+.5f}`"
        )
        lines.append(
            f"- **2022-2023 vs 2024-2026 Split (flagged):** 2022-23=`{sc_r3['split_2022_2023']['flagged']['loss_cut_pct']*100:+.2f}%` (t=`{sc_r3['split_2022_2023']['flagged']['t_stat']:.2f}`), "
            f"2024-26=`{sc_r3['split_2024_2026']['flagged']['loss_cut_pct']*100:+.2f}%` (t=`{sc_r3['split_2024_2026']['flagged']['t_stat']:.2f}`)"
        )
        lines.append("")

    # G7 BH
    lines.append("## Gate G7 — Benjamini-Hochberg (q = 0.10)")
    lines.append("")
    for item in report["g7_bh"]["opened_tests"]:
        lines.append(f"- `{item['name']}`: p=`{item['p_value']:.4g}` -> BH pass (opened m={len(report['g7_bh']['opened_tests'])}): `{item['passed_opened']}`, BH pass (m=4): `{item['passed_m4']}`")
    lines.append("")

    return "\n".join(lines)


def run_spec_v1_1_validation(
    settings: Settings,
    con: duckdb.DuckDBPyConnection,
    *,
    ledger_path: Path | None = None,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Spec v1.1 §9.4 Lock + §9.5 Step A -> Step B -> Step C."""
    root = Path(settings.root)
    cfg = load_yaml(settings.config_dir / "roughness.yaml")
    lp = ledger_path or ledger.default_ledger_path(root)
    out_dir = report_dir or (root / "storage" / "roughness")
    out_dir.mkdir(parents=True, exist_ok=True)

    lock_rec = ledger.lock(root, lp)
    wf_cfg = cfg["walkforward"]
    refit_every = int(wf_cfg["refit_every_sessions"])
    min_pools = int(cfg["error_pools"]["min_scored_sessions"])
    lags = int(wf_cfg["newey_west_lags"])
    min_tv_5cr = float(cfg["universe"]["min_median_turnover_inr"])
    min_tv_1cr = float(cfg["universe"]["diagnostic_turnover_inr"])

    # ---------------- STEP A (Sealed R1, 2015-11-02 .. 2021-11-04) ----------------
    w_a = cfg["windows"]["step_a"]
    a_end = date.fromisoformat(w_a["score_end"])
    a_start = date.fromisoformat(w_a["score_start"])
    ledger.open_sealed(root, "step_a", "R1", lp)

    panel_a = F.build_panel(con, max_data_date=a_end, min_turnover=min_tv_5cr, include_calendar=False)
    wf_a_r0 = M.run_walkforward(panel_a, "R0", score_start=a_start, score_end=a_end, refit_every=refit_every, min_scored_for_pools=min_pools)
    wf_a_r1 = M.run_walkforward(panel_a, "R1", score_start=a_start, score_end=a_end, refit_every=refit_every, min_scored_for_pools=min_pools)
    wf_a_nm = M.run_walkforward(panel_a, "R1_nomkt", score_start=a_start, score_end=a_end, refit_every=refit_every, min_scored_for_pools=min_pools)
    step_a_r1 = _check_r1_gates(panel_a, wf_a_r1, wf_a_r0, wf_a_nm, cfg)

    panel_a_1cr = F.build_panel(con, max_data_date=a_end, min_turnover=min_tv_1cr, include_calendar=False)
    wf_a1_r0 = M.run_walkforward(panel_a_1cr, "R0", score_start=a_start, score_end=a_end, refit_every=refit_every, min_scored_for_pools=min_pools)
    wf_a1_r1 = M.run_walkforward(panel_a_1cr, "R1", score_start=a_start, score_end=a_end, refit_every=refit_every, min_scored_for_pools=min_pools)
    wf_a1_nm = M.run_walkforward(panel_a_1cr, "R1_nomkt", score_start=a_start, score_end=a_end, refit_every=refit_every, min_scored_for_pools=min_pools)
    step_a_1cr = _check_r1_gates(panel_a_1cr, wf_a1_r1, wf_a1_r0, wf_a1_nm, cfg)

    ledger.record_result(root, "step_a", "R1", step_a_r1, lp)
    base_layer = "R1" if step_a_r1["gates"]["G1"] else "R0"

    # ---------------- STEP B (Dev R2 variants, 2018-02-09 .. 2021-12-31) ----------------
    w_b = cfg["windows"]["step_b"]
    b_start = date.fromisoformat(w_b["score_start"])
    b_end = date.fromisoformat(w_b["score_end"])
    panel_b = F.build_panel(con, max_data_date=b_end, min_turnover=min_tv_5cr, include_calendar=True)
    wf_b_base = M.run_walkforward(panel_b, base_layer, score_start=b_start, score_end=b_end, refit_every=refit_every, min_scored_for_pools=min_pools)
    wf_b_vars = {
        v: M.run_walkforward(panel_b, "R2", score_start=b_start, score_end=b_end, refit_every=refit_every, r2_variant=v, base_layer=base_layer, min_scored_for_pools=min_pools)
        for v in ("V-a", "V-b", "V-c")
    }
    b_evals = {v: _evaluate_r2_on_panel(panel_b, wf_b_vars[v], wf_b_base, cfg, run_placebos=(v == "V-a")) for v in ("V-a", "V-b", "V-c")}

    sm_b = wf_b_vars["V-a"]["score_mask"]
    ev_b = sm_b & ((panel_b["results_next"] > 0.5) | (panel_b["results_today"] > 0.5) | (panel_b["results_prev"] > 0.5))
    chosen_variant = "V-a"
    best_gain = 0.0
    sel_reason = "default baseline variant V-a"
    for v in ("V-b", "V-c"):
        cmp_va = S.pooled_event_mse_comparison(
            panel_b["y_next"], wf_b_vars[v]["y_hat"], wf_b_vars["V-a"]["y_hat"], panel_b["session_date"], ev_b, lags=lags
        )
        if cmp_va["loss_cut_pct"] >= 0.01 and cmp_va["t_stat"] >= 2.0 and cmp_va["loss_cut_pct"] > best_gain:
            chosen_variant = v
            best_gain = cmp_va["loss_cut_pct"]
            sel_reason = f"{v} beat V-a on dev event rows by {cmp_va['loss_cut_pct']*100:.2f}% (t={cmp_va['t_stat']:.2f})"

    # ---------------- STEP C (Holdout R2 & conditional R3, 2022-01-01 .. 2026-11-10) ----------------
    w_c = cfg["windows"]["step_c"]
    c_start = date.fromisoformat(w_c["score_start"])
    c_end = date.fromisoformat(w_c["score_end"])
    ledger.open_sealed(root, "step_c", "R2", lp)

    panel_c = F.build_panel(con, max_data_date=c_end, min_turnover=min_tv_5cr, include_calendar=True)
    wf_c_base = M.run_walkforward(
        panel_c, base_layer, score_start=c_start, score_end=c_end, refit_every=refit_every, pool_warmup_start=b_start, min_scored_for_pools=min_pools
    )
    wf_c_r2 = M.run_walkforward(
        panel_c, "R2", score_start=c_start, score_end=c_end, refit_every=refit_every, r2_variant=chosen_variant, base_layer=base_layer, pool_warmup_start=b_start, min_scored_for_pools=min_pools
    )
    step_c_r2 = _evaluate_r2_on_panel(panel_c, wf_c_r2, wf_c_base, cfg, run_placebos=True)

    panel_c_1cr = F.build_panel(con, max_data_date=c_end, min_turnover=min_tv_1cr, include_calendar=True)
    wf_c1_base = M.run_walkforward(
        panel_c_1cr, base_layer, score_start=c_start, score_end=c_end, refit_every=refit_every, pool_warmup_start=b_start, min_scored_for_pools=min_pools
    )
    wf_c1_r2 = M.run_walkforward(
        panel_c_1cr, "R2", score_start=c_start, score_end=c_end, refit_every=refit_every, r2_variant=chosen_variant, base_layer=base_layer, pool_warmup_start=b_start, min_scored_for_pools=min_pools
    )
    step_c_r2_1cr = _evaluate_r2_on_panel(panel_c_1cr, wf_c1_r2, wf_c1_base, cfg, run_placebos=False)

    ledger.record_result(root, "step_c", "R2", step_c_r2, lp)

    step_c_r3: dict[str, Any]
    step_c_r3_1cr: dict[str, Any] | None = None
    if step_c_r2["all_passed"]:
        ledger.open_sealed(root, "step_c", "R3", lp)
        wf_c_r3 = M.run_walkforward(
            panel_c, "R3", score_start=c_start, score_end=c_end, refit_every=refit_every, r2_variant=chosen_variant, base_layer=base_layer, pool_warmup_start=b_start, min_scored_for_pools=min_pools
        )
        step_c_r3 = _evaluate_r3_on_panel(panel_c, wf_c_r3, wf_c_r2, cfg)

        wf_c1_r3 = M.run_walkforward(
            panel_c_1cr, "R3", score_start=c_start, score_end=c_end, refit_every=refit_every, r2_variant=chosen_variant, base_layer=base_layer, pool_warmup_start=b_start, min_scored_for_pools=min_pools
        )
        step_c_r3_1cr = _evaluate_r3_on_panel(panel_c_1cr, wf_c1_r3, wf_c1_r2, cfg)
        ledger.record_result(root, "step_c", "R3", step_c_r3, lp)
    else:
        step_c_r3 = {"status": "NOT_OPENED", "reason": "R2 failed Step C gates (or G0 failed); per §6.4 R3 is not opened."}

    # ---------------- Gate G7: Benjamini-Hochberg (q = 0.10) ----------------
    bh_tests: list[dict[str, Any]] = [
        {"name": "R1 (Step A)", "p_value": step_a_r1["mse_comparison"].get("p_value_one_sided", 1.0)},
        {"name": "R2 (Step C)", "p_value": step_c_r2["event_mse"].get("p_value_one_sided", 1.0)},
    ]
    if step_c_r3.get("status") != "NOT_OPENED":
        bh_tests.append({"name": "R3 (Step C)", "p_value": step_c_r3["flagged_mse"].get("p_value_one_sided", 1.0)})

    q_bh = float(cfg["gates"]["G7"]["bh_q"])
    p_list = [t["p_value"] for t in bh_tests]
    bh_opened = S.benjamini_hochberg(p_list, q=q_bh)
    bh_m4 = S.benjamini_hochberg(p_list + [1.0] * max(0, 4 - len(p_list)), q=q_bh)
    for i, item in enumerate(bh_tests):
        item["passed_opened"] = bh_opened[i]
        item["passed_m4"] = bh_m4[i]

    promoted = ["R0"]
    if step_a_r1["all_passed"] and bh_opened[0]:
        promoted.append("R1")
    if step_c_r2["all_passed"] and bh_opened[1]:
        promoted.append("R2")
    if step_c_r3.get("status") != "NOT_OPENED" and step_c_r3.get("all_passed") and len(bh_opened) > 2 and bh_opened[2]:
        promoted.append("R3")

    report = {
        "spec_version": cfg["spec_version"],
        "model_version": cfg["model_version"],
        "generated_at_utc": utc_now(),
        "hashes": {"spec_sha256": lock_rec["spec_sha256"], "config_sha256": lock_rec["config_sha256"]},
        "step_a": {
            "R1": step_a_r1,
            "universe_1cr": step_a_1cr,
            "C1": {
                "status": "NOT_RUN",
                "reason": "Frozen 26 Dec neural-net script not in repo and torch unavailable in WSL; opening preserved.",
            },
        },
        "step_b": {
            "base_layer": base_layer,
            "chosen_variant": chosen_variant,
            "selection_reason": sel_reason,
            "variants": b_evals,
        },
        "step_c": {
            "R2": step_c_r2,
            "R2_universe_1cr": step_c_r2_1cr,
            "R3": step_c_r3,
            "R3_universe_1cr": step_c_r3_1cr,
        },
        "g7_bh": {"q": q_bh, "opened_tests": bh_tests},
        "promoted_layers": promoted,
    }

    (out_dir / "v1_validation_report.json").write_text(
        json.dumps(report, indent=2, default=_date_iso), encoding="utf-8"
    )
    (out_dir / "v1_validation_report.md").write_text(
        render_markdown_report(report), encoding="utf-8"
    )
    return report
