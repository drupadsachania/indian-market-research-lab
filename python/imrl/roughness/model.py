"""OLS layers (R0-R3), stratified error pools, drivers, and walk-forward engine (Roughness v1.1 §3-§4)."""
from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np

from imrl.roughness.features import (
    R0_COLS,
    R1_COLS,
    R1_NOMKT_COLS,
    R2_BASE_COLS,
    R2_VB_COLS,
    R2_VC_COLS,
    R3_FLAG_COLS,
)

DRIVER_NAMES: dict[str, str] = {
    "L_1": "yesterday's range",
    "L_5": "5-day range",
    "L_21": "21-day range",
    "L_63": "63-day range",
    "fall": "recent price fall",
    "rise": "recent price rise",
    "V_anom": "unusual volume today",
    "V_anom_lag1": "unusual volume yesterday",
    "mkt_L_1": "Nifty 500 range",
    "mkt_L_5": "Nifty 500 5-day range",
    "mkt_L_21": "Nifty 500 21-day range",
    "mkt_fall": "market fall",
    "mkt_rise": "market rise",
    "results_next": "results due tomorrow",
    "results_today": "results meeting today",
    "results_prev": "day after results",
    "other_next": "board meeting tomorrow",
    "other_today": "board meeting today",
    "outcome": "evening outcome filing",
    "deal": "evening deal/order filing",
    "capital": "evening capital filing",
    "people_legal": "evening management/legal filing",
    "query": "exchange clarification query",
}


def design_matrix(panel: dict[str, Any], col_names: tuple[str, ...], mask: np.ndarray) -> np.ndarray:
    cols = [panel[c][mask] for c in col_names]
    return np.column_stack(cols) if cols else np.zeros((int(np.sum(mask)), 0), dtype=np.float64)


def fit_ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pooled least squares with intercept column at index 0."""
    Xa = np.column_stack([np.ones(len(X), dtype=np.float64), X])
    beta, _, _, _ = np.linalg.lstsq(Xa, y, rcond=None)
    return beta


def predict_ols(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return beta[0] + X @ beta[1:]


def layer_columns(layer: str, r2_variant: str = "V-a", base_layer: str = "R1") -> tuple[str, ...]:
    if layer == "R0":
        return R0_COLS
    if layer == "R1_nomkt":
        return R1_NOMKT_COLS
    if layer == "R1":
        return R1_COLS
    if layer == "R2":
        price_cols = R0_COLS if base_layer == "R0" else R1_COLS
        if r2_variant == "V-b":
            return price_cols + R2_BASE_COLS + R2_VB_COLS
        if r2_variant == "V-c":
            return price_cols + R2_BASE_COLS + R2_VC_COLS
        return price_cols + R2_BASE_COLS
    if layer == "R3":
        return layer_columns("R2", r2_variant, base_layer=base_layer) + R3_FLAG_COLS
    raise ValueError(f"Unknown roughness layer {layer!r}")


class ErrorPools:
    """Empirical residual pools per Spec v1.1 §4 (ordinary 250d deciles; event 500d thirds)."""

    def __init__(
        self,
        *,
        ord_edges: np.ndarray,
        ord_bins: list[np.ndarray],
        ord_all: np.ndarray,
        ev_next_edges: np.ndarray | None,
        ev_next_bins: list[np.ndarray],
        ev_next_all: np.ndarray,
        ev_today_edges: np.ndarray | None,
        ev_today_bins: list[np.ndarray],
        ev_today_all: np.ndarray,
        ev_both_all: np.ndarray,
    ) -> None:
        self.ord_edges = ord_edges
        self.ord_bins = ord_bins
        self.ord_all = ord_all
        self.ev_next_edges = ev_next_edges
        self.ev_next_bins = ev_next_bins
        self.ev_next_all = ev_next_all
        self.ev_today_edges = ev_today_edges
        self.ev_today_bins = ev_today_bins
        self.ev_today_all = ev_today_all
        self.ev_both_all = ev_both_all

    @classmethod
    def fit(
        cls,
        outcome_dates: np.ndarray,
        y_hat: np.ndarray,
        l21: np.ndarray,
        residuals: np.ndarray,
        res_next: np.ndarray,
        res_today: np.ndarray,
        *,
        as_of_date: date,
        ord_window: int = 250,
        ev_window: int = 500,
        min_ev_rows: int = 150,
    ) -> "ErrorPools":
        """Build pools strictly from errors with `outcome_date <= as_of_date` (L6)."""
        valid = np.array([d is not None and d <= as_of_date for d in outcome_dates], dtype=bool)
        valid &= np.isfinite(y_hat) & np.isfinite(l21) & np.isfinite(residuals)
        if not np.any(valid):
            empty = np.array([0.0], dtype=np.float64)
            return cls(
                ord_edges=np.array([-1e9, 1e9]),
                ord_bins=[empty],
                ord_all=empty,
                ev_next_edges=None,
                ev_next_bins=[],
                ev_next_all=np.array([]),
                ev_today_edges=None,
                ev_today_bins=[],
                ev_today_all=np.array([]),
                ev_both_all=np.array([]),
            )

        u_dates = sorted({d for d in outcome_dates[valid]})
        ord_cut = set(u_dates[-ord_window:])
        ev_cut = set(u_dates[-ev_window:])
        in_ord = valid & np.array([d in ord_cut for d in outcome_dates], dtype=bool)
        in_ev = valid & np.array([d in ev_cut for d in outcome_dates], dtype=bool)

        score_diff = y_hat - l21
        is_ev_row = (res_next > 0.5) | (res_today > 0.5)
        ord_mask = in_ord & (~is_ev_row)
        if np.sum(ord_mask) < 50:
            ord_mask = in_ord

        ord_scores = score_diff[ord_mask]
        ord_errs = residuals[ord_mask]
        ord_edges = np.quantile(ord_scores, np.linspace(0.0, 1.0, 11))
        ord_edges[0] = -1e9
        ord_edges[-1] = 1e9
        ord_bins: list[np.ndarray] = []
        for b in range(10):
            m = (ord_scores >= ord_edges[b]) & (ord_scores < ord_edges[b + 1])
            ord_bins.append(ord_errs[m] if np.any(m) else ord_errs)

        def _build_ev_pool(ev_mask: np.ndarray):
            ev_s = score_diff[ev_mask]
            ev_e = residuals[ev_mask]
            if len(ev_e) < min_ev_rows:
                return None, [], ev_e
            edges = np.quantile(ev_s, np.linspace(0.0, 1.0, 4))
            edges[0] = -1e9
            edges[-1] = 1e9
            bins: list[np.ndarray] = []
            for b in range(3):
                m = (ev_s >= edges[b]) & (ev_s < edges[b + 1])
                bins.append(ev_e[m] if len(ev_e[m]) >= min_ev_rows else ev_e)
            return edges, bins, ev_e

        next_m = in_ev & (res_next > 0.5)
        today_m = in_ev & (res_today > 0.5) & (res_next <= 0.5)
        both_m = in_ev & is_ev_row

        en_edges, en_bins, en_all = _build_ev_pool(next_m)
        et_edges, et_bins, et_all = _build_ev_pool(today_m)
        return cls(
            ord_edges=ord_edges,
            ord_bins=ord_bins,
            ord_all=ord_errs,
            ev_next_edges=en_edges,
            ev_next_bins=en_bins,
            ev_next_all=en_all,
            ev_today_edges=et_edges,
            ev_today_bins=et_bins,
            ev_today_all=et_all,
            ev_both_all=residuals[both_m],
        )

    def _select_pool(self, diff: float, rn: float, rt: float, min_ev_rows: int = 150) -> tuple[np.ndarray, str]:
        if rn > 0.5:
            if self.ev_next_edges is not None:
                b = min(2, max(0, int(np.searchsorted(self.ev_next_edges[1:-1], diff, side="right"))))
                return self.ev_next_bins[b], "results_next_bin"
            if len(self.ev_next_all) >= min_ev_rows:
                return self.ev_next_all, "results_next_all"
            if len(self.ev_both_all) >= min_ev_rows:
                return self.ev_both_all, "results_combined"
        elif rt > 0.5:
            if self.ev_today_edges is not None:
                b = min(2, max(0, int(np.searchsorted(self.ev_today_edges[1:-1], diff, side="right"))))
                return self.ev_today_bins[b], "results_today_bin"
            if len(self.ev_today_all) >= min_ev_rows:
                return self.ev_today_all, "results_today_all"
            if len(self.ev_both_all) >= min_ev_rows:
                return self.ev_both_all, "results_combined"

        b = min(9, max(0, int(np.searchsorted(self.ord_edges[1:-1], diff, side="right"))))
        return self.ord_bins[b], "ordinary"

    def predict(
        self,
        y_hat: np.ndarray,
        l21: np.ndarray,
        res_next: np.ndarray,
        res_today: np.ndarray,
        min_ev_rows: int = 150,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(y_hat)
        p10 = np.full(n, np.nan, dtype=np.float64)
        p90 = np.full(n, np.nan, dtype=np.float64)
        p_dbl = np.full(n, np.nan, dtype=np.float64)
        pool_tag = np.full(n, "none", dtype=object)
        ln2 = math.log(2.0)

        valid = np.isfinite(y_hat) & np.isfinite(l21)
        if not np.any(valid):
            return p10, p90, p_dbl, pool_tag

        diff = y_hat - l21
        thresh = l21 + ln2 - y_hat

        def _apply_pool(mask: np.ndarray, errs: np.ndarray, tag: str) -> None:
            if not np.any(mask):
                return
            q10_val = float(np.quantile(errs, 0.10))
            q90_val = float(np.quantile(errs, 0.90))
            sorted_e = np.sort(errs)
            m_len = len(sorted_e)
            p10[mask] = np.exp(y_hat[mask] + q10_val)
            p90[mask] = np.exp(y_hat[mask] + q90_val)
            idx_ge = np.searchsorted(sorted_e, thresh[mask], side="left")
            p_dbl[mask] = (m_len - idx_ge) / float(m_len)
            pool_tag[mask] = tag

        assigned = np.zeros(n, dtype=bool)
        rn_m = valid & (res_next > 0.5)
        if np.any(rn_m):
            if self.ev_next_edges is not None:
                b_idx = np.clip(np.searchsorted(self.ev_next_edges[1:-1], diff, side="right"), 0, 2)
                for b in range(3):
                    _apply_pool(rn_m & (b_idx == b), self.ev_next_bins[b], "results_next_bin")
                assigned |= rn_m
            elif len(self.ev_next_all) >= min_ev_rows:
                _apply_pool(rn_m, self.ev_next_all, "results_next_all")
                assigned |= rn_m
            elif len(self.ev_both_all) >= min_ev_rows:
                _apply_pool(rn_m, self.ev_both_all, "results_combined")
                assigned |= rn_m

        rt_m = valid & (~assigned) & (res_today > 0.5)
        if np.any(rt_m):
            if self.ev_today_edges is not None:
                b_idx = np.clip(np.searchsorted(self.ev_today_edges[1:-1], diff, side="right"), 0, 2)
                for b in range(3):
                    _apply_pool(rt_m & (b_idx == b), self.ev_today_bins[b], "results_today_bin")
                assigned |= rt_m
            elif len(self.ev_today_all) >= min_ev_rows:
                _apply_pool(rt_m, self.ev_today_all, "results_today_all")
                assigned |= rt_m
            elif len(self.ev_both_all) >= min_ev_rows:
                _apply_pool(rt_m, self.ev_both_all, "results_combined")
                assigned |= rt_m

        ord_m = valid & (~assigned)
        if np.any(ord_m):
            b_idx = np.clip(np.searchsorted(self.ord_edges[1:-1], diff, side="right"), 0, 9)
            for b in range(10):
                _apply_pool(ord_m & (b_idx == b), self.ord_bins[b], "ordinary")

        return p10, p90, p_dbl, pool_tag


def top_drivers(
    row_x: np.ndarray,
    beta: np.ndarray,
    feat_means: np.ndarray,
    col_names: tuple[str, ...],
    k: int = 3,
) -> str:
    contribs = (row_x - feat_means) * beta[1:]
    order = np.argsort(-np.abs(contribs))[:k]
    parts = []
    for j in order:
        name = DRIVER_NAMES.get(col_names[j], col_names[j])
        sign = "+" if contribs[j] >= 0 else "-"
        parts.append(f"{name} ({sign}{abs(float(contribs[j])):.2f})")
    return "; ".join(parts)


def run_walkforward(
    panel: dict[str, Any],
    layer: str,
    *,
    score_start: date,
    score_end: date,
    refit_every: int = 63,
    r2_variant: str = "V-a",
    base_layer: str = "R1",
    pool_warmup_start: date | None = None,
    single_fit_cutoff: date | None = None,
    min_scored_for_pools: int = 125,
) -> dict[str, Any]:
    """Run strictly causal walk-forward OLS + error pools for `layer` over `[score_start, score_end]`."""
    n = int(panel["n"])
    sessions: list[date] = panel["sessions"]
    s_dates = panel["session_date"]
    n_dates = panel["next_session"]
    target_ok = panel["target_valid"]
    y = panel["y_next"]
    l21 = panel["L_21"]

    # Attach V-c columns on the fly if needed
    panel_work = dict(panel)
    if layer in ("R2", "R3") and r2_variant == "V-c":
        tvs = panel_work["log_tv_std"]
        panel_work["vc_next"] = panel_work["results_next"] * tvs
        panel_work["vc_today"] = panel_work["results_today"] * tvs
        panel_work["vc_prev"] = panel_work["results_prev"] * tvs

    # For V-b, compute baseline out-of-sample residuals if needed
    if layer in ("R2", "R3") and r2_variant == "V-b":
        base_res = run_walkforward(
            panel,
            base_layer,
            score_start=sessions[63] if len(sessions) > 63 else score_start,
            score_end=score_end,
            refit_every=refit_every,
            single_fit_cutoff=single_fit_cutoff,
            min_scored_for_pools=999999,
        )
        r1_err = y - base_res["y_hat"]
    else:
        r1_err = None

    # Base eligibility mask for this layer (use int32 date ordinals for O(n) vectorized masking)
    s_ord = np.array([0 if d is None else d.toordinal() for d in s_dates], dtype=np.int32)
    n_ord = np.array([0 if d is None else d.toordinal() for d in n_dates], dtype=np.int32)
    ss_ord = score_start.toordinal()
    se_ord = score_end.toordinal()
    wf_start_ord = (pool_warmup_start or score_start).toordinal()

    fit_mask = target_ok & (n_ord > 0)
    pred_eligible = panel_work["r1_valid"] & panel_work["traded_next"] & (n_ord >= wf_start_ord) & (n_ord <= se_ord)
    score_mask = fit_mask & (n_ord >= ss_ord) & (n_ord <= se_ord)
    if layer in ("R2", "R3"):
        known_m = panel_work["calendar_state"] == "known"
        fit_mask &= known_m
        pred_eligible &= known_m
        score_mask &= known_m
    if layer == "R3":
        an_m = panel_work["an_loaded"]
        fit_mask &= an_m
        pred_eligible &= an_m
        score_mask &= an_m

    locked_score_mask = pred_eligible & panel_work["is_locked_next"] & (n_ord >= ss_ord) & (n_ord <= se_ord)
    wf_err_mask = fit_mask & (n_ord >= wf_start_ord) & (n_ord <= se_ord)

    cols = layer_columns(layer, r2_variant, base_layer=base_layer)
    y_hat = np.full(n, np.nan, dtype=np.float64)
    p10 = np.full(n, np.nan, dtype=np.float64)
    p90 = np.full(n, np.nan, dtype=np.float64)
    p_dbl = np.full(n, np.nan, dtype=np.float64)
    pool_used = np.full(n, "none", dtype=object)

    # Identify walk-forward trading sessions on base price eligibility so R0..R3 refit on identical dates
    fit_base_mask = target_ok & (n_ord >= wf_start_ord) & (n_ord <= se_ord)
    scored_sess = sorted({int(o) for o in s_ord[fit_base_mask]})
    if not scored_sess:
        return {
            "y_hat": y_hat,
            "p10": p10,
            "p90": p90,
            "p_double": p_dbl,
            "pool_used": pool_used,
            "score_mask": score_mask,
            "locked_score_mask": locked_score_mask,
            "cols": cols,
            "beta": None,
            "feat_means": None,
            "betas_history": [],
        }

    def _populate_vb(cutoff_ord: int) -> None:
        assert r1_err is not None
        iids = panel_work["instrument_id"]
        hist_m = (n_ord > 0) & (n_ord <= cutoff_ord) & np.isfinite(r1_err)
        ev_m = hist_m & ((panel_work["results_next"] > 0.5) | (panel_work["results_today"] > 0.5) | (panel_work["results_prev"] > 0.5))
        stats: dict[str, list[float]] = {}
        for iid, e in zip(iids[ev_m], r1_err[ev_m]):
            st = stats.setdefault(iid, [0.0, 0.0])
            st[0] += float(e)
            st[1] += 1.0
        vb_val = np.zeros(n, dtype=np.float64)
        for i in range(n):
            st = stats.get(iids[i])
            if st:
                vb_val[i] = st[0] / (st[1] + 8.0)
        panel_work["vb_next"] = panel_work["results_next"] * vb_val
        panel_work["vb_today"] = panel_work["results_today"] * vb_val
        panel_work["vb_prev"] = panel_work["results_prev"] * vb_val

    last_beta = None
    last_means = None
    betas_history: list[tuple[date, np.ndarray]] = []

    if single_fit_cutoff is not None:
        cut_ord = single_fit_cutoff.toordinal()
        if r1_err is not None:
            _populate_vb(cut_ord)
        tr_m = fit_mask & (n_ord <= cut_ord)
        X_tr = design_matrix(panel_work, cols, tr_m)
        beta = fit_ols(X_tr, y[tr_m])
        X_sc = design_matrix(panel_work, cols, pred_eligible)
        y_hat[pred_eligible] = predict_ols(X_sc, beta)
        last_beta = beta
        last_means = np.mean(X_tr, axis=0)
        betas_history.append((single_fit_cutoff, beta))
    else:
        n_scored_so_far = 0
        for block_start in range(0, len(scored_sess), refit_every):
            block_ords = scored_sess[block_start : block_start + refit_every]
            refit_ord = block_ords[0]
            refit_t = date.fromordinal(refit_ord)
            blk_end_ord = block_ords[-1]
            if r1_err is not None:
                _populate_vb(refit_ord)
            tr_m = fit_mask & (n_ord <= refit_ord)
            if not np.any(tr_m):
                n_scored_so_far += len(block_ords)
                continue
            X_tr = design_matrix(panel_work, cols, tr_m)
            beta = fit_ols(X_tr, y[tr_m])
            last_beta = beta
            last_means = np.mean(X_tr, axis=0)
            betas_history.append((refit_t, beta))

            blk_m = pred_eligible & (s_ord >= refit_ord) & (s_ord <= blk_end_ord)
            if np.any(blk_m):
                X_blk = design_matrix(panel_work, cols, blk_m)
                y_hat[blk_m] = predict_ols(X_blk, beta)

                # Error pools refreshed every 63 sessions using only errors whose outcome <= refit_t (L6)
                if n_scored_so_far >= min_scored_for_pools:
                    err_m = wf_err_mask & (n_ord <= refit_ord) & np.isfinite(y_hat)
                    if np.any(err_m):
                        pools = ErrorPools.fit(
                            n_dates[err_m],
                            y_hat[err_m],
                            l21[err_m],
                            y[err_m] - y_hat[err_m],
                            panel_work["results_next"][err_m],
                            panel_work["results_today"][err_m],
                            as_of_date=refit_t,
                        )
                        bp10, bp90, bpdbl, btag = pools.predict(
                            y_hat[blk_m], l21[blk_m], panel_work["results_next"][blk_m], panel_work["results_today"][blk_m]
                        )
                        p10[blk_m] = bp10
                        p90[blk_m] = bp90
                        p_dbl[blk_m] = bpdbl
                        pool_used[blk_m] = btag
            n_scored_so_far += len(block_ords)

    return {
        "y_hat": y_hat,
        "p10": p10,
        "p90": p90,
        "p_double": p_dbl,
        "pool_used": pool_used,
        "score_mask": score_mask,
        "locked_score_mask": locked_score_mask,
        "cols": cols,
        "beta": last_beta,
        "feat_means": last_means,
        "betas_history": betas_history,
    }
