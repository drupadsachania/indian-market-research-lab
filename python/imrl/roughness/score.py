"""Evaluation metrics, Newey-West tests, QLIKE, calibration, BH, and live forecast writer (Roughness v1.1 §4-§6)."""
from __future__ import annotations

import math
from datetime import date, datetime, time, timezone
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
from scipy.stats import norm

from imrl.config import Settings, load_yaml, utc_now
from imrl.roughness import calendar as cal
from imrl.roughness import features as F
from imrl.roughness import model as M


def newey_west_tstat(diffs: np.ndarray, lags: int = 10) -> tuple[float, float, float]:
    """Return (mean, newey_west_se, t_stat) with Bartlett kernel."""
    x = np.asarray(diffs, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (float(np.mean(x)) if n else 0.0), 0.0, 0.0
    mu = float(np.mean(x))
    xc = x - mu
    g0 = float(np.dot(xc, xc) / n)
    var_nw = g0
    max_lag = min(lags, n - 1)
    for k in range(1, max_lag + 1):
        w = 1.0 - k / (lags + 1.0)
        gk = float(np.dot(xc[k:], xc[:-k]) / n)
        var_nw += 2.0 * w * gk
    var_nw = max(var_nw, 1e-18)
    se = math.sqrt(var_nw / n)
    t_val = mu / se if se > 1e-15 else 0.0
    return mu, se, t_val


def daily_mse_comparison(
    y_true: np.ndarray,
    y_hat_cand: np.ndarray,
    y_hat_base: np.ndarray,
    dates: np.ndarray,
    *,
    lags: int = 10,
) -> dict[str, Any]:
    """Average MSE within each session, then across sessions (§5)."""
    m = np.isfinite(y_true) & np.isfinite(y_hat_cand) & np.isfinite(y_hat_base)
    if not np.any(m):
        return {"n_rows": 0, "n_sessions": 0, "loss_cut_pct": 0.0, "t_stat": 0.0, "p_value_one_sided": 1.0}

    yt, yc, yb, dt = y_true[m], y_hat_cand[m], y_hat_base[m], dates[m]
    e_cand = (yt - yc) ** 2
    e_base = (yt - yb) ** 2

    by_d: dict[Any, list[int]] = {}
    for i, d in enumerate(dt):
        by_d.setdefault(d, []).append(i)

    u_dates = sorted(by_d.keys())
    daily_cand = np.array([np.mean(e_cand[by_d[d]]) for d in u_dates], dtype=np.float64)
    daily_base = np.array([np.mean(e_base[by_d[d]]) for d in u_dates], dtype=np.float64)
    diffs = daily_base - daily_cand  # positive = cand is better (lower loss)
    mu_diff, _, t_stat = newey_west_tstat(diffs, lags=lags)
    mean_base = float(np.mean(daily_base))
    mean_cand = float(np.mean(daily_cand))
    loss_cut = (mean_base - mean_cand) / mean_base if mean_base > 0 else 0.0

    # Equal-row R2 (for M1 reproduction)
    tss_eq = float(np.sum((yt - np.mean(yt)) ** 2))
    r2_cand_eq = 1.0 - float(np.sum(e_cand)) / tss_eq if tss_eq > 0 else 0.0
    r2_base_eq = 1.0 - float(np.sum(e_base)) / tss_eq if tss_eq > 0 else 0.0

    return {
        "n_rows": int(len(yt)),
        "n_sessions": len(u_dates),
        "mse_cand_daily": mean_cand,
        "mse_base_daily": mean_base,
        "loss_cut_pct": float(loss_cut),
        "t_stat": float(t_stat),
        "p_value_one_sided": float(1.0 - norm.cdf(t_stat)),
        "r2_cand_equal_row": float(r2_cand_eq),
        "r2_base_equal_row": float(r2_base_eq),
    }


def pooled_event_mse_comparison(
    y_true: np.ndarray,
    y_hat_cand: np.ndarray,
    y_hat_base: np.ndarray,
    dates: np.ndarray,
    event_mask: np.ndarray,
    *,
    min_rows: int = 5,
    lags: int = 10,
) -> dict[str, Any]:
    """Event-row daily MSE pooling sessions with < 5 event rows with the next one (§5)."""
    m = event_mask & np.isfinite(y_true) & np.isfinite(y_hat_cand) & np.isfinite(y_hat_base)
    if not np.any(m):
        return {"n_rows": 0, "n_groups": 0, "loss_cut_pct": 0.0, "t_stat": 0.0, "p_value_one_sided": 1.0}
    yt, yc, yb, dt = y_true[m], y_hat_cand[m], y_hat_base[m], dates[m]
    e_cand = (yt - yc) ** 2
    e_base = (yt - yb) ** 2
    by_d: dict[Any, list[int]] = {}
    for i, d in enumerate(dt):
        by_d.setdefault(d, []).append(i)

    groups: list[list[int]] = []
    buf: list[int] = []
    for d in sorted(by_d.keys()):
        buf.extend(by_d[d])
        if len(buf) >= min_rows:
            groups.append(buf)
            buf = []
    if buf:
        if groups:
            groups[-1].extend(buf)
        else:
            groups.append(buf)

    gc = np.array([float(np.mean(e_cand[g])) for g in groups], dtype=np.float64)
    gb = np.array([float(np.mean(e_base[g])) for g in groups], dtype=np.float64)
    _, _, t_stat = newey_west_tstat(gb - gc, lags=lags)
    mb, mc = float(np.mean(gb)), float(np.mean(gc))
    return {
        "n_rows": int(len(yt)),
        "n_groups": len(gc),
        "loss_cut_pct": float((mb - mc) / mb) if mb > 0 else 0.0,
        "t_stat": float(t_stat),
        "p_value_one_sided": float(1.0 - norm.cdf(t_stat)),
    }


def qlike_comparison(
    y_true: np.ndarray,
    y_hat_cand: np.ndarray,
    y_hat_base: np.ndarray,
    dates: np.ndarray,
    n_dates: np.ndarray,
    *,
    eval_mask: np.ndarray | None = None,
    lags: int = 10,
) -> dict[str, Any]:
    """QLIKE on (ln(H/L))^2 / (4 ln 2) with strictly past-only log-bias correction (§5)."""
    m = np.isfinite(y_true) & np.isfinite(y_hat_cand) & np.isfinite(y_hat_base)
    if not np.any(m):
        return {"qlike_diff": 0.0, "qlike_t_stat": 0.0}
    yt, yc, yb, dt, ndt = y_true[m], y_hat_cand[m], y_hat_base[m], dates[m], n_dates[m]
    ev_sub = eval_mask[m] if eval_mask is not None else np.ones(len(yt), dtype=bool)
    c_den = 4.0 * math.log(2.0)
    rv = np.exp(2.0 * yt) / c_den

    # Compute causal expanding bias correction per session (using all outcomes strictly <= t)
    by_d: dict[Any, list[int]] = {}
    for i, d in enumerate(dt):
        if ev_sub[i]:
            by_d.setdefault(d, []).append(i)
    u_dates = sorted(by_d.keys())
    if not u_dates:
        return {"qlike_diff": 0.0, "qlike_t_stat": 0.0}

    # Map outcome dates for expanding mean of exp(2*(y - y_hat))
    out_by_d: dict[Any, list[int]] = {}
    for i, nd in enumerate(ndt):
        if nd is not None:
            out_by_d.setdefault(nd, []).append(i)

    sum_ec = count_e = 0.0
    sum_eb = 0.0
    out_ptr = 0
    out_dates_sorted = sorted(out_by_d.keys())
    daily_diffs = []
    for d in u_dates:
        while out_ptr < len(out_dates_sorted) and out_dates_sorted[out_ptr] <= d:
            idxs = out_by_d[out_dates_sorted[out_ptr]]
            sum_ec += float(np.sum(np.exp(2.0 * (yt[idxs] - yc[idxs]))))
            sum_eb += float(np.sum(np.exp(2.0 * (yt[idxs] - yb[idxs]))))
            count_e += len(idxs)
            out_ptr += 1
        bias_c = (sum_ec / count_e) if count_e >= 50 else 1.0
        bias_b = (sum_eb / count_e) if count_e >= 50 else 1.0
        idxs_d = by_d[d]
        vc = np.maximum((np.exp(2.0 * yc[idxs_d]) / c_den) * bias_c, 1e-12)
        vb = np.maximum((np.exp(2.0 * yb[idxs_d]) / c_den) * bias_b, 1e-12)
        r_d = np.maximum(rv[idxs_d], 1e-12)
        qc = (r_d / vc) - np.log(r_d / vc) - 1.0
        qb = (r_d / vb) - np.log(r_d / vb) - 1.0
        daily_diffs.append(float(np.mean(qb) - np.mean(qc)))

    mu, _, t_stat = newey_west_tstat(np.array(daily_diffs, dtype=np.float64), lags=lags)
    return {"qlike_diff": float(mu), "qlike_t_stat": float(t_stat)}


def calibration_metrics(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    l21: np.ndarray,
    p10: np.ndarray,
    p90: np.ndarray,
    p_double: np.ndarray,
) -> dict[str, Any]:
    """G4 & G5 calibration and lift metrics on rows with pool predictions."""
    m = np.isfinite(y_true) & np.isfinite(y_hat) & np.isfinite(l21) & np.isfinite(p10) & np.isfinite(p90) & np.isfinite(p_double)
    if not np.any(m):
        return {"n": 0}
    yt, yh, l_norm, b10, b90, pdbl = y_true[m], y_hat[m], l21[m], p10[m], p90[m], p_double[m]
    hl = np.exp(yt)
    is_dbl = (yt - l_norm) >= math.log(2.0)

    # Slope of actual y on forecast y_hat
    yh_c = yh - np.mean(yh)
    denom = float(np.dot(yh_c, yh_c))
    slope = float(np.dot(yh_c, yt - np.mean(yt)) / denom) if denom > 1e-12 else 0.0
    band_cov = float(np.mean((hl >= b10) & (hl <= b90)))

    q90 = float(np.quantile(pdbl, 0.90))
    top10 = pdbl >= q90
    obs_top = float(np.mean(is_dbl[top10])) if np.any(top10) else 0.0
    pred_top = float(np.mean(pdbl[top10])) if np.any(top10) else 0.0
    obs_all = float(np.mean(is_dbl))
    return {
        "n": int(len(yt)),
        "slope": slope,
        "band_coverage": band_cov,
        "top10_obs_double": obs_top,
        "top10_pred_double": pred_top,
        "top10_p_double_ratio": (obs_top / pred_top) if pred_top > 1e-12 else 0.0,
        "overall_obs_double": obs_all,
        "g5_lift": (obs_top / obs_all) if obs_all > 1e-12 else 0.0,
    }


def benjamini_hochberg(p_values: list[float], q: float = 0.10) -> list[bool]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    passed = [False] * m
    max_k = -1
    for rank, idx in enumerate(order, 1):
        if p_values[idx] <= (rank / m) * q:
            max_k = rank
    if max_k > 0:
        for rank in range(max_k):
            passed[order[rank]] = True
    return passed


PROMOTED_LAYERS: tuple[str, ...] = ("R0", "R1", "R2")
IST = ZoneInfo("Asia/Kolkata")
POOL_BLOCKS = 10   # refit blocks of out-of-sample errors kept for the live pools (630 sessions; event pools need 500)


class ForecastRefused(RuntimeError):
    """A live forecast that would be late, stale or empty. Nothing is written."""


def _fit_evening_layer(
    panel: dict[str, Any],
    layer: str,
    *,
    t_date: date,
    refit_every: int = 63,
    min_scored_for_pools: int = 125,
    r2_variant: str = "V-a",
) -> dict[str, Any]:
    """Causal walk-forward for error pools, then the evening forecast.

    Coefficients and pools are refreshed on fixed sessions (every `refit_every` from the first stored one), as in the
    sealed tests, and use only outcomes dated on or before the refresh."""
    sessions = panel["sessions"]
    i_t = sessions.index(t_date)
    i_fit = max((i_t // refit_every) * refit_every, min(63, i_t))
    fit_date = sessions[i_fit]
    wf_start = sessions[max(min(63, i_fit), i_fit - POOL_BLOCKS * refit_every)]
    wf = M.run_walkforward(
        panel,
        layer,
        score_start=wf_start,
        score_end=fit_date,
        refit_every=refit_every,
        r2_variant=r2_variant,
        min_scored_for_pools=min_scored_for_pools,
    )
    cur_m = (panel["session_date"] == t_date) & panel["r1_valid"]
    if not np.any(cur_m):
        return {"empty": True}

    cols = wf["cols"]
    n_ord = np.array([0 if d is None else d.toordinal() for d in panel["next_session"]], dtype=np.int32)
    fit_ord = fit_date.toordinal()
    fit_m = panel["target_valid"] & (n_ord > 0) & (n_ord <= fit_ord)
    if layer in ("R2", "R3"):
        fit_m &= panel["calendar_state"] == "known"
    if layer == "R3":
        fit_m &= panel["an_loaded"]

    if np.any(fit_m):
        X_tr = M.design_matrix(panel, cols, fit_m)
        beta = M.fit_ols(X_tr, panel["y_next"][fit_m])
        feat_means = np.mean(X_tr, axis=0)
    elif wf["beta"] is not None:
        beta = wf["beta"]
        feat_means = wf["feat_means"]
    else:
        return {"empty": True}

    X_cur = M.design_matrix(panel, cols, cur_m)
    y_hat_cur = M.predict_ols(X_cur, beta)

    err_m = wf["score_mask"] & np.isfinite(wf["y_hat"])
    if np.any(err_m):
        pools = M.ErrorPools.fit(
            panel["next_session"][err_m],
            wf["y_hat"][err_m],
            panel["L_21"][err_m],
            panel["y_next"][err_m] - wf["y_hat"][err_m],
            panel["results_next"][err_m],
            panel["results_today"][err_m],
            as_of_date=fit_date,
        )
        p10, p90, p_dbl, _ = pools.predict(
            y_hat_cur, panel["L_21"][cur_m], panel["results_next"][cur_m], panel["results_today"][cur_m]
        )
    else:
        n_cur = int(np.sum(cur_m))
        p10 = np.full(n_cur, np.nan, dtype=np.float64)
        p90 = np.full(n_cur, np.nan, dtype=np.float64)
        p_dbl = np.full(n_cur, np.nan, dtype=np.float64)

    drivers = [M.top_drivers(X_cur[i], beta, feat_means, cols, k=3) for i in range(len(X_cur))]
    return {
        "empty": False,
        "beta": beta,
        "fit_date": fit_date,
        "cur_m": cur_m,
        "y_hat_cur": y_hat_cur,
        "p10": p10,
        "p90": p90,
        "p_dbl": p_dbl,
        "drivers": drivers,
    }


def write_promoted_forecasts(
    settings: Settings,
    con: duckdb.DuckDBPyConnection,
    *,
    layers: tuple[str, ...] = PROMOTED_LAYERS,
    as_of_date: date | None = None,
    r2_variant: str = "V-a",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Append the evening forecasts for the session after `as_of_date` (default: the latest loaded session).

    Raises `ForecastRefused`, writing nothing, when the target session has already opened (09:15 IST) or is a short
    special one, when earlier sessions are missing from the database, when `as_of_date` is not a loaded session, or when no stock is eligible (for example, the bhavcopy is missing)."""
    cfg = load_yaml(settings.config_dir / "roughness.yaml")
    hol = load_yaml(settings.config_dir / "market_holidays.yaml")
    started = now or utc_now()
    loaded = cal.weekday_sessions(con)
    if not loaded:
        raise ForecastRefused("no sessions loaded")
    t_date = as_of_date or loaded[-1]
    if t_date not in loaded:
        raise ForecastRefused(f"{t_date} is not a loaded session")
    later = [d for d in loaded if d > t_date]
    target_session = later[0] if later else cal.next_trading_session(
        t_date, hol)
    opens = datetime.combine(target_session, time(9, 15), tzinfo=IST).astimezone(timezone.utc).replace(tzinfo=None)
    late = (f"session {target_session} opened at 09:15 IST, before this forecast from data to {t_date}; load the latest "
            "session first (or, after an unscheduled closure, add the date to config/market_holidays.yaml)")
    if started >= opens:
        raise ForecastRefused(late)
    if target_session in cal._special(hol):
        raise ForecastRefused(f"{target_session} is a short special session; the model forecasts full days only")
    gaps = cal.missing_sessions([d for d in loaded if d <= t_date], hol)
    if gaps:
        raise ForecastRefused("sessions missing from the database: " + ", ".join(map(str, gaps)) + "; fetch and load them first")
    model_ver = cfg["model_version"]
    refit_every = int(cfg["walkforward"]["refit_every_sessions"])
    min_pools = int(cfg["error_pools"]["min_scored_sessions"])
    panel = F.build_panel(
        con,
        max_data_date=t_date,
        min_turnover=float(cfg["universe"]["min_median_turnover_inr"]),
        include_calendar=True,
        next_session=target_session,
    )
    if panel["n"] == 0:
        raise ForecastRefused(f"no eligible stocks up to {t_date}")

    sessions = panel["sessions"]
    min_p = min(min_pools, max(10, (len(sessions) - 63) // 2))

    # Ensure R1 is computed if R2 is requested (for §2.4 calendar_state=='unknown' fallback)
    needed = list(layers)
    if "R2" in needed and "R1" not in needed:
        needed.insert(0, "R1")

    preds: dict[str, dict[str, Any]] = {}
    for lyr in needed:
        preds[lyr] = _fit_evening_layer(
            panel,
            lyr,
            t_date=t_date,
            refit_every=refit_every,
            min_scored_for_pools=min_p,
            r2_variant=r2_variant,
        )

    made_at = now or utc_now()          # stamped after the fits: a slow run must not look on time
    if made_at >= opens:
        raise ForecastRefused(late)
    rows_out: list[list[Any]] = []
    layer_counts: dict[str, int] = {}
    for lyr in layers:
        res = preds.get(lyr, {"empty": True})
        if res.get("empty"):
            layer_counts[lyr] = 0
            continue
        cur_m = res["cur_m"]
        iids = panel["instrument_id"][cur_m]
        l21s = panel["L_21"][cur_m]
        cstates = panel["calendar_state"][cur_m]
        r1_res = preds.get("R1") if lyr == "R2" else None
        cnt = 0
        for i in range(len(iids)):
            cstate = str(cstates[i])
            if lyr == "R2" and cstate == "unknown" and r1_res and not r1_res.get("empty"):
                yh = float(r1_res["y_hat_cur"][i])
                p10_v = r1_res["p10"][i]
                p90_v = r1_res["p90"][i]
                pdbl_v = r1_res["p_dbl"][i]
                drv = f"{r1_res['drivers'][i]}; [calendar unknown: fell back to price layer R1]"
            elif lyr == "R2" and cstate == "partial":
                yh = float(res["y_hat_cur"][i])
                p10_v = res["p10"][i]
                p90_v = res["p90"][i]
                pdbl_v = res["p_dbl"][i]
                drv = f"{res['drivers'][i]}; [some meetings may be missing]"
            else:
                yh = float(res["y_hat_cur"][i])
                p10_v = res["p10"][i]
                p90_v = res["p90"][i]
                pdbl_v = res["p_dbl"][i]
                drv = res["drivers"][i]

            rows_out.append([
                made_at,
                target_session,
                str(iids[i]),
                lyr,
                model_ver,
                math.exp(yh),
                math.exp(yh - float(l21s[i])),
                float(p10_v) if np.isfinite(p10_v) else None,
                float(p90_v) if np.isfinite(p90_v) else None,
                float(pdbl_v) if np.isfinite(pdbl_v) else None,
                drv,
                cstate,
            ])
            cnt += 1
        layer_counts[lyr] = cnt

    if not rows_out:
        raise ForecastRefused(f"no eligible stocks on {t_date}: is its bhavcopy loaded?")
    con.executemany("INSERT INTO roughness_forecasts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows_out)
    return {
        "session_date": str(target_session),
        "as_of_date": str(t_date),
        "layers": layer_counts,
        "total_rows": len(rows_out),
    }


def write_live_forecasts(
    settings: Settings,
    con: duckdb.DuckDBPyConnection,
    layer: str = "R1",
    *,
    as_of_date: date | None = None,
    r2_variant: str = "V-a",
    now: datetime | None = None,
) -> dict[str, Any]:
    """One layer of `write_promoted_forecasts`."""
    res = write_promoted_forecasts(settings, con, layers=(layer,), as_of_date=as_of_date, r2_variant=r2_variant, now=now)
    return {
        "rows_written": res["layers"].get(layer, 0),
        "session_date": res.get("session_date"),
        "layer": layer,
    }
