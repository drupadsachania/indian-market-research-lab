"""Quantitative forecast & systemic sentiment engine for IMRL.

Produces 6 derived DuckDB tables from ``returns_daily``, ``price_bars``,
``instruments``, and (optionally) ``breadth_daily``:
  - ``drift_diagnostics``: Lo-MacKinlay (1988) variance ratios, variance-scaling
    Hurst exponent, Bayes-Stein shrunk drift, trailing drifts.
  - ``vol_forecasts``: Garman-Klass OHLC realized vol, GJR-GARCH(1,1) QMLE with
    Student-t tail fit, HAR-RV (Corsi 2009) with OOS Mincer-Zarnowitz R2 and
    QLIKE, and India VIX / VRP diagnostics for Nifty 50.
  - ``hmm_regime_daily`` & ``hmm_regime_params``: Point-in-time Hamilton (1989)
    2-state Gaussian HMM on Nifty 50 with strict causal forward filtering.
  - ``systemic_sentiment_daily``: Kritzman et al. (2011) Absorption Ratio (60d/250d
    PC1 & PC3), sector dispersion, VIX, VRP, HMM calm prob, breadth & composite.
  - ``probabilistic_cones``: GJR-GARCH(1,1) Filtered Historical Simulation (FHS)
    cones at 5/21/63-session horizons and OOS walk-forward calibration hit rates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
from scipy import optimize, stats

METHOD_VERSION = "forecast-v1"
FHS_SEED = 20261206
FHS_NSIM = 10_000
HORIZONS = (5, 21, 63)

PRIORITY_UNIVERSE = (
    "NSE_IDX:NIFTY_50",
    "NSE_IDX:NIFTY_500",
    "NSE_IDX:NIFTY_MIDCAP_150",
    "NSE_IDX:NIFTY_SMALLCAP_250",
    "NSE_IDX:NIFTY_BANK",
    "NSE_IDX:NIFTY_PRIVATE_BANK",
    "NSE_IDX:NIFTY_PSU_BANK",
    "NSE_IDX:NIFTY_PHARMA",
    "NSE_IDX:NIFTY_IT",
    "NSE_IDX:NIFTY_FMCG",
    "NSE_IDX:NIFTY_AUTO",
    "NSE_IDX:NIFTY_METAL",
    "NSE_IDX:NIFTY_ENERGY",
    "NSE_IDX:GSEC_10Y",
    "NSE_IDX:GSEC_10Y_BENCHMARK",
    "NSE_IDX:GSEC_COMPOSITE",
)

CONE_UNIVERSE = (
    "NSE_IDX:NIFTY_50",
    "NSE_IDX:NIFTY_BANK",
    "NSE_IDX:NIFTY_SMALLCAP_250",
    "NSE_IDX:NIFTY_MIDCAP_150",
    "NSE_IDX:NIFTY_PHARMA",
    "NSE_IDX:NIFTY_IT",
    "NSE_IDX:NIFTY_FMCG",
    "NSE_IDX:GSEC_10Y",
    "NSE_IDX:GSEC_10Y_BENCHMARK",
)

BENCHMARK = "NSE_IDX:NIFTY_50"
VIX_ID = "NSE_IDX:INDIA_VIX"


# ---------------------------------------------------------------------------
# Pure numerical / econometric primitives
# ---------------------------------------------------------------------------

def lo_mackinlay_vr(r: np.ndarray, q: int) -> tuple[float, float]:
    """Lo-MacKinlay (1988) variance ratio VR(q) and heteroskedasticity-robust z*(q)."""
    r = np.asarray(r, dtype=np.float64)
    n = len(r)
    if n <= q + 1 or q < 2:
        return 1.0, 0.0
    mu = float(np.mean(r))
    e = r - mu
    e2 = e * e
    denom_1 = float(np.sum(e2))
    if denom_1 <= 1e-24:
        return 1.0, 0.0

    sigma2_1 = denom_1 / (n - 1)
    r_q = np.convolve(r, np.ones(q, dtype=np.float64), mode="valid")
    m = q * (n - q + 1) * (1.0 - q / n)
    if m <= 0.0 or sigma2_1 <= 0.0:
        return 1.0, 0.0
    sigma2_q = float(np.sum((r_q - q * mu) ** 2)) / m
    vr = sigma2_q / sigma2_1

    theta = 0.0
    denom_sq = denom_1 * denom_1
    for j in range(1, q):
        delta_j = n * float(np.sum(e2[j:] * e2[:-j])) / denom_sq
        w_j = 2.0 * (q - j) / q
        theta += (w_j * w_j) * delta_j

    if theta <= 1e-24:
        return float(vr), 0.0
    z_star = (vr - 1.0) / math.sqrt(theta / n)
    return float(vr), float(z_star)


def hurst_variance_scaling(r: np.ndarray, qs: tuple[int, ...] = (2, 5, 10, 21, 42, 63)) -> float | None:
    """Variance-scaling Hurst exponent: log-log slope of Var(r_q) vs q, divided by 2."""
    r = np.asarray(r, dtype=np.float64)
    n = len(r)
    valid_q: list[float] = []
    valid_v: list[float] = []
    for q in qs:
        if n <= q * 2:
            continue
        r_q = np.convolve(r, np.ones(q, dtype=np.float64), mode="valid")
        v = float(np.var(r_q, ddof=1))
        if v > 1e-24:
            valid_q.append(math.log(q))
            valid_v.append(math.log(v))
    if len(valid_q) < 3:
        return None
    slope = float(np.polyfit(np.array(valid_q), np.array(valid_v), 1)[0])
    return slope / 2.0


def bayes_stein_shrinkage(r: np.ndarray) -> tuple[float, float, float]:
    """Return (ann_drift, shrink_weight, shrunk_ann_drift) via Bayes-Stein shrinkage."""
    r = np.asarray(r, dtype=np.float64)
    n = len(r)
    if n < 2:
        return 0.0, 0.0, 0.0
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    ann_drift = mu * 252.0
    if sd <= 1e-18:
        return ann_drift, 0.0, 0.0
    t_stat = mu / (sd / math.sqrt(n))
    w = max(0.0, 1.0 - 1.0 / max(t_stat * t_stat, 1e-6))
    return ann_drift, float(w), float(w * ann_drift)


def garman_klass_var(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    ret_fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Daily Garman-Klass OHLC variance, clipped >= 1e-10, falling back to r^2."""
    o = np.asarray(open_, dtype=np.float64)
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)

    if ret_fallback is not None:
        r = np.asarray(ret_fallback, dtype=np.float64)
        fb = np.where(np.isfinite(r), np.maximum(r * r, 1e-10), 1e-10)
    else:
        fb = np.full(n, 1e-10, dtype=np.float64)

    valid = (
        np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
        & (o > 0.0) & (h > 0.0) & (l > 0.0) & (c > 0.0) & (h >= l)
    )
    out = fb.copy()
    if np.any(valid):
        log_hl = np.log(h[valid] / l[valid])
        log_co = np.log(c[valid] / o[valid])
        gk = 0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2)
        out[valid] = np.maximum(gk, 1e-10)
    return out


@dataclass
class GJRResult:
    omega: float
    alpha: float
    gamma: float
    beta: float
    persistence: float
    student_t_df: float
    sigma2: np.ndarray
    resid: np.ndarray
    std_resid: np.ndarray


def _gjr_filter(e: np.ndarray, omega: float, alpha: float, gamma: float, beta: float, h0: float) -> np.ndarray:
    n = len(e)
    h = np.empty(n, dtype=np.float64)
    h[0] = max(h0, 1e-12)
    e2 = e * e
    neg = (e < 0.0).astype(np.float64)
    for t in range(1, n):
        val = omega + (alpha + gamma * neg[t - 1]) * e2[t - 1] + beta * h[t - 1]
        h[t] = val if val > 1e-12 else 1e-12
    return h


def fit_gjr_garch(r: np.ndarray) -> GJRResult:
    """Fit GJR-GARCH(1,1) by Gaussian QMLE (Nelder-Mead) + Student-t df on std residuals."""
    r = np.asarray(r, dtype=np.float64)
    mu = float(np.mean(r))
    e = r - mu
    var_r = max(float(np.var(e)), 1e-10)

    # Scale returns by 100 for numerical conditioning in Nelder-Mead.
    scale = 100.0
    es = e * scale
    es2 = es * es
    neg = (es < 0.0).astype(np.float64)
    h0s = var_r * (scale * scale)
    omega_min = 1e-10 * (scale * scale)

    def nll(params: np.ndarray) -> float:
        omega_s, alpha, gamma, beta = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        if omega_s <= omega_min or alpha < 0.0 or gamma < -alpha or beta < 0.0:
            return 1e12
        if alpha + 0.5 * gamma + beta >= 0.999:
            return 1e12
        n = len(es)
        h = np.empty(n, dtype=np.float64)
        h[0] = h0s
        for t in range(1, n):
            val = omega_s + (alpha + gamma * neg[t - 1]) * es2[t - 1] + beta * h[t - 1]
            h[t] = val if val > 1e-12 else 1e-12
        return 0.5 * float(np.sum(np.log(h) + es2 / h))

    starts = [
        np.array([0.05 * h0s, 0.04, 0.06, 0.88], dtype=np.float64),
        np.array([0.02 * h0s, 0.05, 0.02, 0.90], dtype=np.float64),
        np.array([0.10 * h0s, 0.08, 0.10, 0.78], dtype=np.float64),
    ]
    best_x = starts[0]
    best_val = nll(best_x)
    for x0 in starts:
        res = optimize.minimize(
            nll,
            x0,
            method="Nelder-Mead",
            options={"maxiter": 800, "xatol": 1e-5, "fatol": 1e-5},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best_x = res.x

    omega = max(float(best_x[0]) / (scale * scale), 1e-10)
    alpha = max(float(best_x[1]), 0.0)
    gamma = max(float(best_x[2]), -alpha)
    beta = max(float(best_x[3]), 0.0)
    pers = alpha + 0.5 * gamma + beta
    if pers >= 0.999:
        adj = 0.998 / max(pers, 1e-9)
        alpha *= adj
        gamma *= adj
        beta *= adj
        pers = alpha + 0.5 * gamma + beta

    h = _gjr_filter(e, omega, alpha, gamma, beta, var_r)
    z = e / np.sqrt(h)

    # Fit Student-t degrees of freedom on standardized residuals
    def t_nll(df: float) -> float:
        return -float(np.sum(stats.t.logpdf(z, df=df)))

    t_res = optimize.minimize_scalar(t_nll, bounds=(2.1, 100.0), method="bounded")
    df_hat = float(t_res.x) if t_res.success else 10.0

    return GJRResult(
        omega=omega,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        persistence=float(pers),
        student_t_df=df_hat,
        sigma2=h,
        resid=e,
        std_resid=z,
    )


def gjr_term_structure(gjr: GJRResult, horizons: tuple[int, ...] = (5, 21, 63)) -> dict[str, float | None]:
    """Compute spot, horizon-average, and unconditional annualized GJR vols."""
    e_last = float(gjr.resid[-1])
    h_last = float(gjr.sigma2[-1])
    neg_last = 1.0 if e_last < 0.0 else 0.0
    h1 = max(gjr.omega + (gjr.alpha + gjr.gamma * neg_last) * (e_last * e_last) + gjr.beta * h_last, 1e-12)
    pers = gjr.persistence
    if pers < 0.999:
        h_uncond = max(gjr.omega / (1.0 - pers), 1e-12)
        uncond_vol: float | None = math.sqrt(h_uncond * 252.0)
    else:
        h_uncond = h1
        uncond_vol = None

    out: dict[str, float | None] = {
        "spot": math.sqrt(h1 * 252.0),
        "uncond": uncond_vol,
    }
    max_h = max(horizons)
    hs = np.empty(max_h, dtype=np.float64)
    hs[0] = h1
    for k in range(1, max_h):
        hs[k] = h_uncond + (pers ** k) * (h1 - h_uncond)
    for H in horizons:
        out[f"h{H}"] = math.sqrt(float(np.mean(hs[:H])) * 252.0)
    return out


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing rolling mean of length w; first w-1 entries are NaN."""
    out = np.full(len(x), np.nan, dtype=np.float64)
    if len(x) < w:
        return out
    cs = np.cumsum(np.insert(x, 0, 0.0))
    out[w - 1 :] = (cs[w:] - cs[:-w]) / w
    return out


def _forward_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Forward mean over t+1 .. t+w; last w entries are NaN."""
    out = np.full(len(x), np.nan, dtype=np.float64)
    if len(x) <= w:
        return out
    cs = np.cumsum(np.insert(x, 0, 0.0))
    out[:-w] = (cs[w + 1 :] - cs[1:-w]) / w
    return out


def _mz_r2_and_qlike(var_true: np.ndarray, var_pred: np.ndarray) -> tuple[float | None, float | None]:
    mask = np.isfinite(var_true) & np.isfinite(var_pred) & (var_true > 1e-14) & (var_pred > 1e-14)
    if np.sum(mask) < 10:
        return None, None
    vt = var_true[mask]
    vp = var_pred[mask]
    sst = float(np.sum((vt - np.mean(vt)) ** 2))
    r2 = 1.0 - float(np.sum((vt - vp) ** 2)) / sst if sst > 1e-24 else None
    ratio = vt / vp
    qlike = float(np.mean(ratio - np.log(ratio) - 1.0))
    return r2, qlike


# ---------------------------------------------------------------------------
# Hamilton (1989) 2-State Gaussian HMM
# ---------------------------------------------------------------------------

@dataclass
class HMMParams:
    mu: np.ndarray       # shape (2,) daily means, state 0 = calm, state 1 = stressed
    var: np.ndarray      # shape (2,) daily variances, var[0] <= var[1]
    trans: np.ndarray    # shape (2, 2) row-stochastic transition matrix
    pi0: np.ndarray      # shape (2,) stationary initial distribution


def _gaussian_pdf_2(x: float, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    z = (x - mu) ** 2 / (2.0 * var)
    return np.exp(-np.clip(z, 0.0, 500.0)) / np.sqrt(2.0 * math.pi * var)


def fit_hmm_2state(r: np.ndarray, max_iter: int = 100, tol: float = 1e-6) -> HMMParams:
    """Fit a 2-state Gaussian HMM via Baum-Welch EM; state 0 = calm, state 1 = stressed."""
    r = np.asarray(r, dtype=np.float64)
    n = len(r)
    v_all = max(float(np.var(r)), 1e-10)
    mu_all = float(np.mean(r))

    mu = np.array([mu_all + 0.0002, mu_all - 0.0005], dtype=np.float64)
    var = np.array([0.4 * v_all, 2.5 * v_all], dtype=np.float64)
    trans = np.array([[0.96, 0.04], [0.10, 0.90]], dtype=np.float64)
    pi0 = np.array([0.7, 0.3], dtype=np.float64)

    prev_ll = -np.inf
    for _ in range(max_iter):
        # Emission likelihoods B[t, s]
        diff2 = (r[:, None] - mu[None, :]) ** 2
        B = np.exp(-np.clip(diff2 / (2.0 * var[None, :]), 0.0, 500.0)) / np.sqrt(2.0 * math.pi * var[None, :])
        B = np.maximum(B, 1e-300)

        # Forward pass (scaled)
        alpha = np.empty((n, 2), dtype=np.float64)
        c = np.empty(n, dtype=np.float64)
        a0 = pi0 * B[0]
        s0 = float(np.sum(a0))
        c[0] = s0 if s0 > 1e-300 else 1e-300
        alpha[0] = a0 / c[0]
        for t in range(1, n):
            at = (alpha[t - 1] @ trans) * B[t]
            st = float(np.sum(at))
            c[t] = st if st > 1e-300 else 1e-300
            alpha[t] = at / c[t]

        ll = float(np.sum(np.log(c)))

        # Backward pass (scaled)
        beta = np.ones((n, 2), dtype=np.float64)
        for t in range(n - 2, -1, -1):
            bt = trans @ (B[t + 1] * beta[t + 1])
            beta[t] = bt / c[t + 1]

        gamma = alpha * beta
        gamma_sum = np.sum(gamma, axis=1, keepdims=True)
        gamma = np.where(gamma_sum > 1e-300, gamma / gamma_sum, 0.5)

        # Expected transitions
        xi_sum = np.zeros((2, 2), dtype=np.float64)
        for t in range(n - 1):
            m = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * trans / c[t + 1]
            ms = float(np.sum(m))
            if ms > 1e-300:
                xi_sum += m / ms

        # M-step
        nk = np.maximum(np.sum(gamma, axis=0), 1e-6)
        mu = np.sum(gamma * r[:, None], axis=0) / nk
        var = np.maximum(np.sum(gamma * ((r[:, None] - mu[None, :]) ** 2), axis=0) / nk, 1e-10)
        row_sums = np.maximum(np.sum(xi_sum, axis=1, keepdims=True), 1e-8)
        trans = np.clip(xi_sum / row_sums, 1e-4, 1.0 - 1e-4)
        trans = trans / np.sum(trans, axis=1, keepdims=True)
        pi0 = np.clip(gamma[0], 1e-4, 1.0 - 1e-4)
        pi0 = pi0 / np.sum(pi0)

        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    # Order states: 0 = calm (lower variance), 1 = stressed (higher variance)
    if var[0] > var[1]:
        order = np.array([1, 0])
        mu = mu[order]
        var = var[order]
        trans = trans[np.ix_(order, order)]
        pi0 = pi0[order]

    # Compute stationary distribution for causal filtering initialization
    p01, p10 = float(trans[0, 1]), float(trans[1, 0])
    denom = p01 + p10
    pi_stat = np.array([p10 / denom, p01 / denom], dtype=np.float64) if denom > 1e-12 else np.array([0.5, 0.5])
    return HMMParams(mu=mu, var=var, trans=trans, pi0=pi_stat)


def filter_hmm_2state(r: np.ndarray, params: HMMParams) -> np.ndarray:
    """Strictly causal forward filter: alpha[t] = normalize((alpha[t-1] @ P) * B[t])."""
    r = np.asarray(r, dtype=np.float64)
    n = len(r)
    out = np.empty((n, 2), dtype=np.float64)
    if n == 0:
        return out
    prior = params.pi0
    for t in range(n):
        if t > 0:
            prior = out[t - 1] @ params.trans
        b = _gaussian_pdf_2(float(r[t]), params.mu, params.var)
        post = prior * b
        s = float(np.sum(post))
        out[t] = post / s if s > 1e-300 else prior
    return out


# ---------------------------------------------------------------------------
# Absorption Ratio & FHS
# ---------------------------------------------------------------------------

def absorption_ratio(ret_matrix: np.ndarray, k: int) -> float | None:
    """Kritzman et al. (2011) Absorption Ratio for top-k PCs of correlation matrix.

    ``ret_matrix`` has shape (N_assets, T_sessions).
    """
    m = np.asarray(ret_matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] < max(2, k) or m.shape[1] < 2:
        return None
    sd = np.std(m, axis=1, ddof=1)
    if np.any(sd <= 1e-14):
        return None
    z = (m - np.mean(m, axis=1, keepdims=True)) / sd[:, None]
    corr = (z @ z.T) / (m.shape[1] - 1)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]
    total = float(np.sum(eigvals))
    if total <= 1e-18:
        return None
    return float(np.sum(eigvals[:k]) / total)


def simulate_fhs_paths(
    gjr: GJRResult,
    shrunk_ann_drift: float,
    horizons: tuple[int, ...] = HORIZONS,
    n_sim: int = FHS_NSIM,
    seed: int = FHS_SEED,
    h_init: float | None = None,
    e_init: float | None = None,
    z_pool: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Simulate cumulative log-return distributions via GJR-GARCH(1,1) FHS."""
    rng = np.random.default_rng(seed)
    pool = np.asarray(gjr.std_resid if z_pool is None else z_pool, dtype=np.float64)
    if len(pool) == 0:
        pool = np.array([0.0], dtype=np.float64)

    mu_d = shrunk_ann_drift / 252.0
    max_h = max(horizons)
    h = np.full(n_sim, float(gjr.sigma2[-1] if h_init is None else h_init), dtype=np.float64)
    e_prev = np.full(n_sim, float(gjr.resid[-1] if e_init is None else e_init), dtype=np.float64)
    cum_r = np.zeros(n_sim, dtype=np.float64)

    horizon_set = set(horizons)
    out: dict[int, np.ndarray] = {}
    for step in range(1, max_h + 1):
        neg = (e_prev < 0.0).astype(np.float64)
        h = np.maximum(
            gjr.omega + (gjr.alpha + gjr.gamma * neg) * (e_prev * e_prev) + gjr.beta * h,
            1e-12,
        )
        z = rng.choice(pool, size=n_sim, replace=True)
        e_prev = np.sqrt(h) * z
        cum_r += mu_d + e_prev
        if step in horizon_set:
            out[step] = cum_r.copy()
    return out


# ---------------------------------------------------------------------------
# DuckDB table DDL & helpers
# ---------------------------------------------------------------------------

def _create_empty_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE OR REPLACE TABLE drift_diagnostics (
            instrument_id VARCHAR, as_of DATE, n_obs INTEGER,
            ann_drift DOUBLE, drift_se DOUBLE, ann_vol DOUBLE, sharpe DOUBLE,
            years_95pct_sig DOUBLE, shrink_weight DOUBLE, shrunk_ann_drift DOUBLE,
            vr_2 DOUBLE, z_2 DOUBLE, vr_5 DOUBLE, z_5 DOUBLE,
            vr_10 DOUBLE, z_10 DOUBLE, vr_21 DOUBLE, z_21 DOUBLE,
            hurst DOUBLE, drift_3m DOUBLE, drift_1y DOUBLE, drift_3y DOUBLE,
            method_version VARCHAR
        )
    """)
    con.execute("""
        CREATE OR REPLACE TABLE vol_forecasts (
            instrument_id VARCHAR, as_of DATE,
            rv20_cc DOUBLE, rv20_gk DOUBLE,
            gjr_omega DOUBLE, gjr_alpha DOUBLE, gjr_gamma DOUBLE, gjr_beta DOUBLE,
            gjr_persistence DOUBLE, student_t_df DOUBLE,
            gjr_spot_vol DOUBLE, gjr_5d DOUBLE, gjr_21d DOUBLE, gjr_63d DOUBLE, gjr_uncond DOUBLE,
            har_21d DOUBLE, har_oos_r2 DOUBLE, har_oos_qlike DOUBLE,
            gjr_oos_r2 DOUBLE, gjr_oos_qlike DOUBLE,
            vix_now DOUBLE, vix_pct DOUBLE,
            vrp_rv20 DOUBLE, vrp_rv20_pct DOUBLE, vrp_har DOUBLE, vrp_har_pct DOUBLE,
            method_version VARCHAR
        )
    """)
    con.execute("""
        CREATE OR REPLACE TABLE hmm_regime_daily (
            obs_date DATE, p_calm DOUBLE, p_stressed DOUBLE, state_label VARCHAR,
            p_stressed_5d DOUBLE, p_stressed_21d DOUBLE, p_stressed_63d DOUBLE,
            method_version VARCHAR
        )
    """)
    con.execute("""
        CREATE OR REPLACE TABLE hmm_regime_params (
            state INTEGER, label VARCHAR, ann_mu DOUBLE, ann_vol DOUBLE,
            p_stay DOUBLE, expected_duration DOUBLE, method_version VARCHAR
        )
    """)
    con.execute("""
        CREATE OR REPLACE TABLE systemic_sentiment_daily (
            obs_date DATE, n_sectors INTEGER,
            ar60_pc1 DOUBLE, ar60_pc3 DOUBLE, ar250_pc1 DOUBLE, ar250_pc3 DOUBLE,
            ar60_pc1_pct DOUBLE, ar250_pc1_z1y DOUBLE, disp_21d DOUBLE,
            vix DOUBLE, vrp_rv20 DOUBLE, p_calm_hmm DOUBLE, ad20_breadth DOUBLE,
            sentiment_composite DOUBLE, method_version VARCHAR
        )
    """)
    con.execute("""
        CREATE OR REPLACE TABLE probabilistic_cones (
            as_of DATE, instrument_id VARCHAR, horizon_sessions INTEGER,
            close DOUBLE, shrunk_ann_drift DOUBLE, spot_gjr_vol DOUBLE,
            p05 DOUBLE, p10 DOUBLE, p25 DOUBLE, p50 DOUBLE,
            p75 DOUBLE, p90 DOUBLE, p95 DOUBLE,
            prob_pos DOUBLE, prob_dn5 DOUBLE, prob_up5 DOUBLE, prob_dn10 DOUBLE,
            oos_hit_80 DOUBLE, oos_hit_90 DOUBLE, oos_n_periods INTEGER,
            method_version VARCHAR
        )
    """)


def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
        [name],
    ).fetchone()
    return bool(row and row[0] > 0)


def _select_core_universe(con: duckdb.DuckDBPyConnection) -> list[str]:
    rows = con.execute("""
        SELECT r.instrument_id
        FROM (
            SELECT instrument_id, obs_date, arg_max(ret_log, source_id = 'nse_cm_bhavcopy') AS ret_log
            FROM returns_daily
            GROUP BY 1, 2
        ) r
        JOIN instruments i USING (instrument_id)
        WHERE i.asset_class IN ('equity_index', 'bond_index')
          AND r.ret_log IS NOT NULL
        GROUP BY r.instrument_id
        HAVING count(*) >= 250
        ORDER BY r.instrument_id
    """).fetchall()
    avail = {r[0] for r in rows}
    ordered = [iid for iid in PRIORITY_UNIVERSE if iid in avail]
    for iid in sorted(avail):
        if iid not in ordered:
            ordered.append(iid)
    return ordered


def _load_instrument_series(
    con: duckdb.DuckDBPyConnection, instrument_id: str
) -> tuple[list[date], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return aligned (dates, ret_log, open, high, low, close) for an instrument."""
    rows = con.execute("""
        WITH r AS (
            SELECT obs_date, arg_max(ret_log, source_id = 'nse_cm_bhavcopy') AS ret_log
            FROM returns_daily
            WHERE instrument_id = ? AND ret_log IS NOT NULL
            GROUP BY 1
        ),
        p AS (
            SELECT obs_date,
                   arg_max(open, source_id = 'nse_cm_bhavcopy') AS open,
                   arg_max(high, source_id = 'nse_cm_bhavcopy') AS high,
                   arg_max(low, source_id = 'nse_cm_bhavcopy') AS low,
                   arg_max(close, source_id = 'nse_cm_bhavcopy') AS close
            FROM price_bars
            WHERE instrument_id = ?
            GROUP BY 1
        )
        SELECT r.obs_date, r.ret_log, p.open, p.high, p.low, p.close
        FROM r
        LEFT JOIN p USING (obs_date)
        ORDER BY r.obs_date
    """, [instrument_id, instrument_id]).fetchall()
    dates = [row[0] for row in rows]
    rets = np.array([float(row[1]) for row in rows], dtype=np.float64)
    o = np.array([np.nan if row[2] is None else float(row[2]) for row in rows], dtype=np.float64)
    h = np.array([np.nan if row[3] is None else float(row[3]) for row in rows], dtype=np.float64)
    l = np.array([np.nan if row[4] is None else float(row[4]) for row in rows], dtype=np.float64)
    c = np.array([np.nan if row[5] is None else float(row[5]) for row in rows], dtype=np.float64)
    return dates, rets, o, h, l, c


def _load_vix_series(con: duckdb.DuckDBPyConnection) -> dict[date, float]:
    rows = con.execute("""
        SELECT obs_date, arg_max(close, source_id = 'nse_index_close') AS close
        FROM price_bars
        WHERE instrument_id = ? AND close > 0
        GROUP BY 1 ORDER BY 1
    """, [VIX_ID]).fetchall()
    if not rows:
        return {}
    vals = np.array([float(r[1]) for r in rows], dtype=np.float64)
    scale = 100.0 if float(np.median(vals)) > 1.0 else 1.0
    return {r[0]: float(r[1]) / scale for r in rows}


def _emp_pct(history: np.ndarray, val: float) -> float:
    return 100.0 * float(np.mean(history <= val))


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------

def _build_drift_diagnostics(
    con: duckdb.DuckDBPyConnection,
    series_cache: dict[str, tuple[list[date], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Populate ``drift_diagnostics`` and return {instrument_id: shrunk_ann_drift}."""
    rows_out: list[list] = []
    shrunk_map: dict[str, float] = {}
    for iid, (dates, r, _, _, _, _) in series_cache.items():
        n = len(r)
        as_of = dates[-1]
        ann_drift, shrink_w, shrunk_drift = bayes_stein_shrinkage(r)
        shrunk_map[iid] = shrunk_drift
        sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
        ann_vol = sd * math.sqrt(252.0)
        drift_se = (sd / math.sqrt(n)) * 252.0 if n > 0 else 0.0
        sharpe = ann_drift / ann_vol if ann_vol > 1e-12 else 0.0
        years_95 = ((1.96 * ann_vol) / abs(ann_drift)) ** 2 if abs(ann_drift) > 1e-12 and ann_vol > 0 else None

        vr2, z2 = lo_mackinlay_vr(r, 2)
        vr5, z5 = lo_mackinlay_vr(r, 5)
        vr10, z10 = lo_mackinlay_vr(r, 10)
        vr21, z21 = lo_mackinlay_vr(r, 21)
        hurst = hurst_variance_scaling(r)

        d3m = float(np.mean(r[-63:]) * 252.0) if n >= 63 else None
        d1y = float(np.mean(r[-252:]) * 252.0) if n >= 252 else None
        d3y = float(np.mean(r[-756:]) * 252.0) if n >= 756 else None

        rows_out.append([
            iid, as_of, n, ann_drift, drift_se, ann_vol, sharpe, years_95,
            shrink_w, shrunk_drift, vr2, z2, vr5, z5, vr10, z10, vr21, z21,
            hurst, d3m, d1y, d3y, METHOD_VERSION,
        ])

    if rows_out:
        con.executemany(
            f"INSERT INTO drift_diagnostics VALUES ({','.join('?' * 23)})",
            rows_out,
        )
    return shrunk_map


def _fit_and_eval_har(
    dates: list[date],
    r: np.ndarray,
    gk_var: np.ndarray,
    split_date: date,
) -> tuple[float | None, float | None, float | None, np.ndarray | None, np.ndarray | None]:
    """Fit HAR-RV on log GK vols predicting 21d forward CC vol; return (har_21d, oos_r2, oos_qlike, oos_mask, r2_fwd)."""
    n = len(r)
    gk_ann = np.maximum(gk_var * 252.0, 1e-10)
    r2_ann = np.maximum((r * r) * 252.0, 1e-10)

    v_d = 0.5 * np.log(gk_ann)
    v_w = 0.5 * np.log(np.maximum(_rolling_mean(gk_ann, 5), 1e-10))
    v_m = 0.5 * np.log(np.maximum(_rolling_mean(gk_ann, 21), 1e-10))
    fwd_var = _forward_mean(r2_ann, 21)
    y = 0.5 * np.log(np.maximum(fwd_var, 1e-10))

    valid = np.isfinite(v_d) & np.isfinite(v_w) & np.isfinite(v_m) & np.isfinite(y)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) < 40:
        return None, None, None, None, None

    is_mask_dates = np.array([d <= split_date for d in dates], dtype=bool)
    is_valid = valid & is_mask_dates
    if int(np.sum(is_valid)) >= 250:
        train_idx = np.where(is_valid)[0]
        oos_mask = valid & (~is_mask_dates)
    else:
        cut = int(0.7 * len(valid_idx))
        train_idx = valid_idx[:cut]
        oos_mask = np.zeros(n, dtype=bool)
        oos_mask[valid_idx[cut:]] = True

    X_train = np.column_stack([np.ones(len(train_idx)), v_d[train_idx], v_w[train_idx], v_m[train_idx]])
    beta_har, *_ = np.linalg.lstsq(X_train, y[train_idx], rcond=None)

    # Latest 21d forecast
    if np.isfinite(v_d[-1]) and np.isfinite(v_w[-1]) and np.isfinite(v_m[-1]):
        x_last = np.array([1.0, v_d[-1], v_w[-1], v_m[-1]], dtype=np.float64)
        har_21d = float(math.exp(float(x_last @ beta_har)))
    else:
        har_21d = None

    oos_idx = np.where(oos_mask)[0]
    if len(oos_idx) >= 10:
        X_oos = np.column_stack([np.ones(len(oos_idx)), v_d[oos_idx], v_w[oos_idx], v_m[oos_idx]])
        y_pred_log = X_oos @ beta_har
        var_pred = np.exp(2.0 * np.clip(y_pred_log, -10.0, 5.0))
        var_true = fwd_var[oos_idx]
        oos_r2, oos_qlike = _mz_r2_and_qlike(var_true, var_pred)
    else:
        oos_r2, oos_qlike = None, None

    return har_21d, oos_r2, oos_qlike, oos_mask, fwd_var


def _eval_gjr_oos(
    dates: list[date],
    r: np.ndarray,
    split_date: date,
    oos_mask: np.ndarray | None,
    fwd_var: np.ndarray | None,
) -> tuple[float | None, float | None, GJRResult | None]:
    """Fit GJR-GARCH on IS (if >= 250 IS obs) and evaluate 21d OOS R2 & QLIKE."""
    if oos_mask is None or fwd_var is None or int(np.sum(oos_mask)) < 10:
        return None, None, None
    first_oos = int(np.where(oos_mask)[0][0])
    if first_oos < 100:
        return None, None, None

    r_is = r[:first_oos]
    gjr_is = fit_gjr_garch(r_is)
    mu_is = float(np.mean(r_is))
    e_all = r - mu_is
    h_all = _gjr_filter(e_all, gjr_is.omega, gjr_is.alpha, gjr_is.gamma, gjr_is.beta, float(np.var(r_is)))

    pers = gjr_is.persistence
    h_uncond = gjr_is.omega / (1.0 - pers) if pers < 0.999 else float(np.var(r_is))

    oos_idx = np.where(oos_mask)[0]
    # Analytical 21d average annualized variance forecast from each OOS date
    weights = np.array([pers ** k for k in range(21)], dtype=np.float64)
    sum_w = float(np.sum(weights))
    var_pred = np.empty(len(oos_idx), dtype=np.float64)
    for j, t in enumerate(oos_idx):
        neg_t = 1.0 if e_all[t] < 0.0 else 0.0
        h1 = max(gjr_is.omega + (gjr_is.alpha + gjr_is.gamma * neg_t) * (e_all[t] ** 2) + gjr_is.beta * h_all[t], 1e-12)
        avg_h = h_uncond + (sum_w / 21.0) * (h1 - h_uncond)
        var_pred[j] = max(avg_h * 252.0, 1e-12)

    r2, qlike = _mz_r2_and_qlike(fwd_var[oos_idx], var_pred)
    return r2, qlike, gjr_is


def _build_vol_forecasts(
    con: duckdb.DuckDBPyConnection,
    series_cache: dict[str, tuple[list[date], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    vix_map: dict[date, float],
    split_date: date,
) -> tuple[dict[str, GJRResult], GJRResult | None, dict[date, float], dict[date, float], dict[date, float]]:
    """Populate ``vol_forecasts`` and return GJR fits + Nifty50 RV20/VRP history."""
    rows_out: list[list] = []
    gjr_map: dict[str, GJRResult] = {}
    nifty_gjr_is: GJRResult | None = None
    nifty_rv20_map: dict[date, float] = {}
    nifty_vrp_map: dict[date, float] = {}
    vix_pct_map: dict[date, float] = {}

    for iid, (dates, r, o, h, l, c) in series_cache.items():
        as_of = dates[-1]
        gk_var = garman_klass_var(o, h, l, c, ret_fallback=r)
        rv20_cc = float(np.std(r[-20:], ddof=1) * math.sqrt(252.0))
        rv20_gk = math.sqrt(float(np.mean(gk_var[-20:])) * 252.0)

        gjr = fit_gjr_garch(r)
        gjr_map[iid] = gjr
        ts = gjr_term_structure(gjr, HORIZONS)

        har_21d, har_r2, har_qlike, oos_mask, fwd_var = _fit_and_eval_har(dates, r, gk_var, split_date)
        gjr_r2, gjr_qlike, gjr_is = _eval_gjr_oos(dates, r, split_date, oos_mask, fwd_var)
        if iid == BENCHMARK:
            nifty_gjr_is = gjr_is

        vix_now = vix_pct = vrp_rv20 = vrp_rv20_pct = vrp_har = vrp_har_pct = None
        if iid == BENCHMARK and vix_map:
            # Compute rolling 20d CC vol for VRP history
            r_sq_roll = _rolling_mean(r * r, 20)
            rv20_series = np.sqrt(np.maximum(r_sq_roll * 252.0, 1e-12))
            vrp_hist: list[float] = []
            vix_hist: list[float] = []
            for d, rv_val in zip(dates, rv20_series):
                if d in vix_map:
                    vix_hist.append(vix_map[d])
                    vix_pct_map[d] = _emp_pct(np.array(vix_hist), vix_map[d])
                    if np.isfinite(rv_val):
                        nifty_rv20_map[d] = float(rv_val)
                        vrp_val = vix_map[d] - float(rv_val)
                        nifty_vrp_map[d] = vrp_val
                        vrp_hist.append(vrp_val)

            if as_of in vix_map:
                vix_now = vix_map[as_of]
                vix_pct = vix_pct_map.get(as_of)
                vrp_rv20 = vix_now - rv20_cc
                if vrp_hist:
                    vrp_arr = np.array(vrp_hist, dtype=np.float64)
                    vrp_rv20_pct = _emp_pct(vrp_arr, vrp_rv20)
                    if har_21d is not None:
                        vrp_har = vix_now - har_21d
                        vrp_har_pct = _emp_pct(vrp_arr, vrp_har)

        rows_out.append([
            iid, as_of, rv20_cc, rv20_gk,
            gjr.omega, gjr.alpha, gjr.gamma, gjr.beta, gjr.persistence, gjr.student_t_df,
            ts["spot"], ts["h5"], ts["h21"], ts["h63"], ts["uncond"],
            har_21d, har_r2, har_qlike, gjr_r2, gjr_qlike,
            vix_now, vix_pct, vrp_rv20, vrp_rv20_pct, vrp_har, vrp_har_pct,
            METHOD_VERSION,
        ])

    if rows_out:
        con.executemany(
            f"INSERT INTO vol_forecasts VALUES ({','.join('?' * 27)})",
            rows_out,
        )
    return gjr_map, nifty_gjr_is, nifty_rv20_map, nifty_vrp_map, vix_pct_map


def _build_hmm_tables(
    con: duckdb.DuckDBPyConnection,
    series_cache: dict[str, tuple[list[date], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    split_date: date,
) -> tuple[dict[date, float], int, int]:
    """Populate ``hmm_regime_daily`` and ``hmm_regime_params``; return {date: p_calm}."""
    if BENCHMARK not in series_cache:
        return {}, 0, 0
    dates, r, _, _, _, _ = series_cache[BENCHMARK]
    if len(r) < 30:
        return {}, 0, 0

    is_idx = [i for i, d in enumerate(dates) if d <= split_date]
    r_train = r[is_idx] if len(is_idx) >= 400 else r
    params = fit_hmm_2state(r_train)
    probs = filter_hmm_2state(r, params)

    p5 = np.linalg.matrix_power(params.trans, 5)
    p21 = np.linalg.matrix_power(params.trans, 21)
    p63 = np.linalg.matrix_power(params.trans, 63)

    daily_rows: list[list] = []
    p_calm_map: dict[date, float] = {}
    for d, pt in zip(dates, probs):
        pc, ps = float(pt[0]), float(pt[1])
        p_calm_map[d] = pc
        label = "stressed" if ps >= 0.5 else "calm"
        ps5 = float((pt @ p5)[1])
        ps21 = float((pt @ p21)[1])
        ps63 = float((pt @ p63)[1])
        daily_rows.append([d, pc, ps, label, ps5, ps21, ps63, METHOD_VERSION])

    con.executemany(
        f"INSERT INTO hmm_regime_daily VALUES ({','.join('?' * 8)})",
        daily_rows,
    )

    param_rows = []
    for s, lbl in ((0, "calm"), (1, "stressed")):
        p_stay = float(params.trans[s, s])
        dur = 1.0 / max(1.0 - p_stay, 1e-4)
        param_rows.append([
            s, lbl,
            float(params.mu[s]) * 252.0,
            math.sqrt(float(params.var[s])) * math.sqrt(252.0),
            p_stay, dur, METHOD_VERSION,
        ])
    con.executemany(
        f"INSERT INTO hmm_regime_params VALUES ({','.join('?' * 7)})",
        param_rows,
    )
    return p_calm_map, len(daily_rows), len(param_rows)


def _build_systemic_sentiment(
    con: duckdb.DuckDBPyConnection,
    vix_map: dict[date, float],
    vix_pct_map: dict[date, float],
    nifty_vrp_map: dict[date, float],
    p_calm_map: dict[date, float],
) -> int:
    """Populate ``systemic_sentiment_daily``."""
    sec_rows = con.execute("""
        SELECT r.instrument_id, r.obs_date, arg_max(r.ret_log, r.source_id = 'nse_cm_bhavcopy') AS ret_log
        FROM returns_daily r
        JOIN instruments i USING (instrument_id)
        WHERE i.category IN ('sector', 'thematic') AND r.ret_log IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1, 2
    """).fetchall()
    if not sec_rows:
        return 0

    by_inst: dict[str, dict[date, float]] = {}
    for iid, d, ret in sec_rows:
        by_inst.setdefault(iid, {})[d] = float(ret)

    # Keep sectors with >= 60 observations and find common dates across >= 5 sectors
    eligible = {iid: s for iid, s in by_inst.items() if len(s) >= 60}
    if len(eligible) < 5:
        return 0

    # Use dates where at least 5 eligible sectors are present; align per common set
    # Find the largest common-date core (preferring all eligible sectors if >= 60 common dates)
    common_all = sorted(set.intersection(*(set(s.keys()) for s in eligible.values())))
    if len(common_all) < 60:
        # Iteratively drop the sector with fewest observations until >= 60 common dates or < 5 sectors
        cur = dict(eligible)
        while len(cur) >= 5:
            common_all = sorted(set.intersection(*(set(s.keys()) for s in cur.values())))
            if len(common_all) >= 60:
                break
            worst = min(cur.keys(), key=lambda k: len(cur[k]))
            del cur[worst]
        eligible = cur
        if len(eligible) < 5 or len(common_all) < 60:
            return 0

    sec_ids = sorted(eligible.keys())
    n_sec = len(sec_ids)
    n_days = len(common_all)
    mat = np.array([[eligible[iid][d] for d in common_all] for iid in sec_ids], dtype=np.float64)

    # Optional breadth_daily 20d MA
    breadth_map: dict[date, float] = {}
    if _table_exists(con, "breadth_daily"):
        b_rows = con.execute("SELECT obs_date, net_breadth FROM breadth_daily ORDER BY 1").fetchall()
        if len(b_rows) >= 20:
            bdates = [r[0] for r in b_rows]
            bvals = np.array([float(r[1]) for r in b_rows], dtype=np.float64)
            bma = _rolling_mean(bvals, 20)
            for d, v in zip(bdates, bma):
                if np.isfinite(v):
                    breadth_map[d] = float(v)

    ar60_1_hist: list[float] = []
    ar250_1_hist: list[float] = []
    vrp_hist: list[float] = []
    ad20_hist: list[float] = []

    out_rows: list[list] = []
    for t in range(59, n_days):
        d = common_all[t]
        w60 = mat[:, t - 59 : t + 1]
        ar60_1 = absorption_ratio(w60, 1)
        ar60_3 = absorption_ratio(w60, min(3, n_sec))

        ar250_1 = ar250_3 = None
        if t >= 249:
            w250 = mat[:, t - 249 : t + 1]
            ar250_1 = absorption_ratio(w250, 1)
            ar250_3 = absorption_ratio(w250, min(3, n_sec))

        ar60_1_pct = None
        if ar60_1 is not None:
            ar60_1_hist.append(ar60_1)
            ar60_1_pct = _emp_pct(np.array(ar60_1_hist[-250:]), ar60_1)

        ar250_1_z1y = None
        if ar250_1 is not None:
            ar250_1_hist.append(ar250_1)
            if len(ar250_1_hist) >= 20:
                tail = np.array(ar250_1_hist[-250:], dtype=np.float64)
                sd_z = float(np.std(tail, ddof=1))
                if sd_z > 1e-12:
                    ar250_1_z1y = (ar250_1 - float(np.mean(tail))) / sd_z

        disp_21d = float(np.std(np.sum(mat[:, t - 20 : t + 1], axis=1), ddof=1))
        vix_val = vix_map.get(d)
        vrp_val = nifty_vrp_map.get(d)
        p_calm = p_calm_map.get(d)
        ad20 = breadth_map.get(d)

        comps: list[float] = []
        if d in vix_pct_map:
            comps.append(100.0 - vix_pct_map[d])
        if p_calm is not None:
            comps.append(p_calm * 100.0)
        if ar60_1_pct is not None:
            comps.append(100.0 - ar60_1_pct)
        if ad20 is not None:
            ad20_hist.append(ad20)
            comps.append(_emp_pct(np.array(ad20_hist[-250:]), ad20))
        if vrp_val is not None:
            vrp_hist.append(vrp_val)
            comps.append(_emp_pct(np.array(vrp_hist[-250:]), vrp_val))

        comp = float(np.mean(comps)) if comps else None

        out_rows.append([
            d, n_sec, ar60_1, ar60_3, ar250_1, ar250_3,
            ar60_1_pct, ar250_1_z1y, disp_21d,
            vix_val, vrp_val, p_calm, ad20, comp, METHOD_VERSION,
        ])

    if out_rows:
        con.executemany(
            f"INSERT INTO systemic_sentiment_daily VALUES ({','.join('?' * 15)})",
            out_rows,
        )
    return len(out_rows)


def _compute_oos_fhs_calibration(
    dates: list[date],
    r: np.ndarray,
    gjr_is: GJRResult | None,
    shrunk_ann_drift: float,
    split_date: date,
) -> tuple[float | None, float | None, int | None]:
    """21d non-overlapping walk-forward FHS calibration hit rates on post-split_date."""
    if gjr_is is None:
        return None, None, None
    oos_indices = [i for i, d in enumerate(dates) if d > split_date]
    if len(oos_indices) < 22:
        return None, None, None

    first_oos = oos_indices[0]
    mu_is = float(np.mean(r[:first_oos]))
    e_all = r - mu_is
    h_all = _gjr_filter(e_all, gjr_is.omega, gjr_is.alpha, gjr_is.gamma, gjr_is.beta, float(np.var(r[:first_oos])))

    hit_80 = 0
    hit_90 = 0
    n_periods = 0
    idx = first_oos
    while idx + 21 < len(r):
        actual_21d = float(np.sum(r[idx + 1 : idx + 22]))
        paths = simulate_fhs_paths(
            gjr_is,
            shrunk_ann_drift,
            horizons=(21,),
            n_sim=2000,
            seed=FHS_SEED + n_periods,
            h_init=float(h_all[idx]),
            e_init=float(e_all[idx]),
            z_pool=gjr_is.std_resid,
        )[21]
        p05, p10, p90, p95 = np.percentile(paths, [5.0, 10.0, 90.0, 95.0])
        if p10 <= actual_21d <= p90:
            hit_80 += 1
        if p05 <= actual_21d <= p95:
            hit_90 += 1
        n_periods += 1
        idx += 21

    if n_periods == 0:
        return None, None, None
    return hit_80 / n_periods, hit_90 / n_periods, n_periods


def _build_probabilistic_cones(
    con: duckdb.DuckDBPyConnection,
    series_cache: dict[str, tuple[list[date], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    shrunk_map: dict[str, float],
    gjr_map: dict[str, GJRResult],
    nifty_gjr_is: GJRResult | None,
    split_date: date,
) -> int:
    """Populate ``probabilistic_cones`` via GJR-GARCH(1,1) FHS."""
    rows_out: list[list] = []
    targets = [iid for iid in CONE_UNIVERSE if iid in series_cache and iid in gjr_map]
    for iid in targets:
        dates, r, _, _, _, closes = series_cache[iid]
        as_of = dates[-1]
        close = float(closes[-1]) if np.isfinite(closes[-1]) and closes[-1] > 0 else None
        if close is None:
            continue

        gjr = gjr_map[iid]
        shrunk_drift = shrunk_map[iid]
        spot_vol = float(gjr_term_structure(gjr, HORIZONS)["spot"])
        sim_paths = simulate_fhs_paths(gjr, shrunk_drift, horizons=HORIZONS, n_sim=FHS_NSIM, seed=FHS_SEED)

        oos_h80 = oos_h90 = oos_n = None
        if iid == BENCHMARK:
            oos_h80, oos_h90, oos_n = _compute_oos_fhs_calibration(
                dates, r, nifty_gjr_is, shrunk_drift, split_date
            )

        for H in HORIZONS:
            cum_r = sim_paths[H]
            s_t = close * np.exp(np.clip(cum_r, -10.0, 10.0))
            p05, p10, p25, p50, p75, p90, p95 = [
                float(x) for x in np.percentile(s_t, [5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0])
            ]
            prob_pos = float(np.mean(s_t > close))
            prob_dn5 = float(np.mean(s_t <= close * 0.95))
            prob_up5 = float(np.mean(s_t >= close * 1.05))
            prob_dn10 = float(np.mean(s_t <= close * 0.90))
            rows_out.append([
                as_of, iid, H, close, shrunk_drift, spot_vol,
                p05, p10, p25, p50, p75, p90, p95,
                prob_pos, prob_dn5, prob_up5, prob_dn10,
                oos_h80, oos_h90, oos_n, METHOD_VERSION,
            ])

    if rows_out:
        con.executemany(
            f"INSERT INTO probabilistic_cones VALUES ({','.join('?' * 21)})",
            rows_out,
        )
    return len(rows_out)


def build(con: duckdb.DuckDBPyConnection, split_date: date = date(2022, 12, 31)) -> dict:
    """Build all 6 quantitative forecast and sentiment tables in DuckDB."""
    _create_empty_tables(con)

    if not _table_exists(con, "returns_daily") or not _table_exists(con, "instruments"):
        return {
            "drift_diagnostics": 0,
            "vol_forecasts": 0,
            "hmm_regime_daily": 0,
            "hmm_regime_params": 0,
            "systemic_sentiment_daily": 0,
            "probabilistic_cones": 0,
        }

    core_ids = _select_core_universe(con)
    series_cache = {iid: _load_instrument_series(con, iid) for iid in core_ids}
    vix_map = _load_vix_series(con)

    shrunk_map = _build_drift_diagnostics(con, series_cache)
    gjr_map, nifty_gjr_is, _, nifty_vrp_map, vix_pct_map = _build_vol_forecasts(
        con, series_cache, vix_map, split_date
    )
    p_calm_map, n_hmm_daily, n_hmm_params = _build_hmm_tables(con, series_cache, split_date)
    n_sent = _build_systemic_sentiment(con, vix_map, vix_pct_map, nifty_vrp_map, p_calm_map)
    n_cones = _build_probabilistic_cones(
        con, series_cache, shrunk_map, gjr_map, nifty_gjr_is, split_date
    )

    return {
        "drift_diagnostics": len(shrunk_map),
        "vol_forecasts": len(gjr_map),
        "hmm_regime_daily": n_hmm_daily,
        "hmm_regime_params": n_hmm_params,
        "systemic_sentiment_daily": n_sent,
        "probabilistic_cones": n_cones,
    }
