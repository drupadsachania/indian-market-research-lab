"""Shared evaluation metrics, calibration, bootstrap CIs, and Go/No-Go gates (spec v1.1)."""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from imrl.events import association, review

TONE_LABELS: tuple[str, ...] = ("positive", "negative", "neutral", "unclear")
TONE_TO_IDX: dict[str, int] = {lbl: i for i, lbl in enumerate(TONE_LABELS)}
CATEGORY_LABELS: tuple[str, ...] = tuple(review.CATEGORIES)
CATEGORY_TO_IDX: dict[str, int] = {lbl: i for i, lbl in enumerate(CATEGORY_LABELS)}
SYSTEMIC_CATEGORIES: frozenset[str] = frozenset(association.MARKET_CATS)

# Spec §5 asymmetric payoff matrix R(true y*, action a), rows=true, cols=action
PAYOFF_R = np.array(
    [
        [1.0, -2.0, -0.3, -0.2],   # true: positive
        [-3.0, 1.0, -0.3, -0.2],   # true: negative
        [-1.0, -1.0, 0.3, 0.2],    # true: neutral
        [-1.0, -1.0, 0.2, 0.3],    # true: unclear
    ],
    dtype=np.float64,
)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return np.where(logits >= 0, 1.0 / (1.0 + np.exp(-logits)), np.exp(logits) / (1.0 + np.exp(logits)))


class CalibrationCheckError(RuntimeError):
    """Raised when temperature scaling fails the v1.3 B4 check (T==1.0 or near bound)."""


def fit_temperature_checked(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    binary: bool = False,
    log_bounds: tuple[float, float] = (-2.5, 2.5),
    bound_tol: float = 1e-3,
) -> dict[str, float]:
    """Fit post-hoc temperature scaling on float64 logits with B4 sanity checks."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) == 0:
        raise CalibrationCheckError("Cannot fit temperature on empty validation slice.")

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        scaled = logits / t
        if binary:
            p = np.clip(sigmoid(scaled), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1.0 - p)))
        p = np.clip(softmax(scaled), 1e-7, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(labels)), labels])))

    nll_at_1 = nll(0.0)
    res = minimize_scalar(nll, bounds=log_bounds, method="bounded")
    log_t = float(res.x)
    t_fit = float(np.exp(log_t))
    nll_at_fitted = float(res.fun)

    low_t = float(np.exp(log_bounds[0]))
    high_t = float(np.exp(log_bounds[1]))
    if abs(t_fit - 1.0) < 1e-12:
        raise CalibrationCheckError(
            f"B4 calibration check failed: fitted T is exactly 1.0 (nll_at_1={nll_at_1:.6f})."
        )
    if abs(t_fit - low_t) < bound_tol or abs(t_fit - high_t) < bound_tol:
        raise CalibrationCheckError(
            f"B4 calibration check failed: fitted T={t_fit:.6f} is within {bound_tol} of bounds [{low_t:.4f}, {high_t:.4f}]."
        )
    return {"temperature": t_fit, "nll_at_1": nll_at_1, "nll_at_fitted": nll_at_fitted}


def fit_temperature(logits: np.ndarray, labels: np.ndarray, *, binary: bool = False) -> float:
    """Fit post-hoc temperature scaling scalar T > 0 on validation float64 logits only."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) == 0:
        return 1.0

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        scaled = logits / t
        if binary:
            p = np.clip(sigmoid(scaled), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1.0 - p)))
        p = np.clip(softmax(scaled), 1e-7, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(labels)), labels])))

    res = minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, temperature: float, *, binary: bool = False) -> np.ndarray:
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float64) / t
    return sigmoid(scaled) if binary else softmax(scaled)


def _extract_3class_raw(probs_3class_by_name: Sequence[dict[str, float]]) -> np.ndarray:
    """Extract [positive, negative, neutral] probabilities by label name (never index)."""
    n = len(probs_3class_by_name)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    raw = np.zeros((n, 3), dtype=np.float64)
    for i, d in enumerate(probs_3class_by_name):
        norm = {str(k).lower(): float(v) for k, v in d.items()}
        p_pos = norm.get("positive", norm.get("pos", 0.0))
        p_neg = norm.get("negative", norm.get("neg", 0.0))
        p_neu = norm.get("neutral", norm.get("neu", 0.0))
        raw[i] = [p_pos, p_neg, p_neu]
    raw = np.clip(raw, 1e-6, 1.0)
    return raw / np.sum(raw, axis=1, keepdims=True)


def _fit_multinomial_lr(X: np.ndarray, y: np.ndarray, C: float, n_classes: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """L2-regularized multinomial logistic regression via L-BFGS-B."""
    n, d = X.shape
    lam = 1.0 / max(float(C), 1e-6)
    y_oh = np.zeros((n, n_classes), dtype=np.float64)
    y_oh[np.arange(n), y] = 1.0

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        W = params[: d * n_classes].reshape(d, n_classes)
        b = params[d * n_classes :]
        logits = X @ W + b
        probs = softmax(logits)
        nll = -float(np.sum(y_oh * np.log(np.clip(probs, 1e-12, 1.0))))
        reg = 0.5 * lam * float(np.sum(W * W))
        diff = probs - y_oh
        gW = (X.T @ diff) + lam * W
        gb = np.sum(diff, axis=0)
        return nll + reg, np.concatenate([gW.ravel(), gb])

    x0 = np.zeros(d * n_classes + n_classes, dtype=np.float64)
    res = minimize(loss_and_grad, x0=x0, jac=True, method="L-BFGS-B")
    W = res.x[: d * n_classes].reshape(d, n_classes)
    b = res.x[d * n_classes :]
    return W, b


def _group_kfold_indices(cluster_ids: Sequence[str], n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic greedy balanced group k-fold by dedup_cluster_id."""
    clusters: dict[str, list[int]] = {}
    for i, cid in enumerate(cluster_ids):
        clusters.setdefault(str(cid), []).append(i)
    k = min(n_splits, len(clusters))
    if k < 2:
        all_idx = np.arange(len(cluster_ids), dtype=np.int64)
        return [(all_idx, all_idx)]
    folds: list[list[int]] = [[] for _ in range(k)]
    for _, idxs in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        smallest = min(range(k), key=lambda f: len(folds[f]))
        folds[smallest].extend(idxs)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(k):
        va = np.array(sorted(folds[f]), dtype=np.int64)
        tr = np.array(sorted(i for j in range(k) if j != f for i in folds[j]), dtype=np.int64)
        out.append((tr, va))
    return out


def fit_3class_to_4class_adapter(
    probs_3class_by_name: Sequence[dict[str, float]],
    y_val: np.ndarray,
    cluster_ids_val: Sequence[str],
    *,
    c_grid: Sequence[float] = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
) -> dict[str, Any]:
    """Fit val-only multinomial LR mapping 3 log-probabilities -> 4 tone classes (spec §6 v1.2)."""
    X = np.log(_extract_3class_raw(probs_3class_by_name))
    y = np.asarray(y_val, dtype=np.int64)
    splits = _group_kfold_indices(cluster_ids_val, n_splits=5)

    best_c = float(c_grid[0])
    best_nll = float("inf")
    for c in c_grid:
        oof_nll = 0.0
        oof_n = 0
        for tr, va in splits:
            W, b = _fit_multinomial_lr(X[tr], y[tr], C=float(c), n_classes=4)
            p_va = softmax(X[va] @ W + b)
            oof_nll += -float(np.sum(np.log(np.clip(p_va[np.arange(len(va)), y[va]], 1e-12, 1.0))))
            oof_n += len(va)
        mean_nll = oof_nll / max(oof_n, 1)
        if mean_nll < best_nll:
            best_nll = mean_nll
            best_c = float(c)

    W_full, b_full = _fit_multinomial_lr(X, y, C=best_c, n_classes=4)
    return {"W": W_full, "b": b_full, "best_c": best_c, "cv_nll": best_nll}


def apply_3class_to_4class_adapter(
    probs_3class_by_name: Sequence[dict[str, float]],
    adapter: dict[str, Any],
) -> np.ndarray:
    """Apply val-fitted multinomial LR adapter to 3-class probs, returning 4-class probs summing to 1."""
    if len(probs_3class_by_name) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    X = np.log(_extract_3class_raw(probs_3class_by_name))
    return softmax(X @ adapter["W"] + adapter["b"])


def tune_tau_b_diagnostic(
    probs_3class_by_name: Sequence[dict[str, float]],
    y_val: np.ndarray,
) -> tuple[float, float]:
    """Diagnostic-only val sweep of max-p < tau_b -> unclear (not used for any gate, spec §6 v1.2)."""
    raw = _extract_3class_raw(probs_3class_by_name)
    y = np.asarray(y_val, dtype=np.int64)
    if len(y) == 0:
        return 0.5, 0.0
    max_p = np.max(raw, axis=1)
    arg3 = np.argmax(raw, axis=1)
    best_tau, best_f1 = 0.5, -1.0
    for tau in np.linspace(0.35, 0.85, 26):
        pred = np.where(max_p < tau, TONE_TO_IDX["unclear"], arg3)
        f1 = macro_f1(y, pred, 4)
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    return best_tau, best_f1


def decide_with_payoff(p_tone: np.ndarray, R: np.ndarray = PAYOFF_R) -> np.ndarray:
    """Return action index a* = argmax_a sum_y p(y|x) * R(y, a) per spec §5."""
    expected = np.asarray(p_tone, dtype=np.float64) @ R
    return np.argmax(expected, axis=1)


def mean_payoff(y_true_idx: np.ndarray, p_tone: np.ndarray, R: np.ndarray = PAYOFF_R) -> float:
    if len(y_true_idx) == 0:
        return 0.0
    actions = decide_with_payoff(p_tone, R)
    return float(np.mean(R[y_true_idx, actions]))


def class_stats(y_true: np.ndarray, y_pred: np.ndarray, cls_idx: int) -> dict[str, float]:
    tp = int(np.sum((y_true == cls_idx) & (y_pred == cls_idx)))
    fp = int(np.sum((y_true != cls_idx) & (y_pred == cls_idx)))
    fn = int(np.sum((y_true == cls_idx) & (y_pred != cls_idx)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "support": int(np.sum(y_true == cls_idx))}


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float:
    present = [c for c in range(n_classes) if np.any(y_true == c)]
    if not present:
        return 0.0
    return float(np.mean([class_stats(y_true, y_pred, c)["f1"] for c in present]))


def sign_flip_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Rate of pos<->neg flips among gold polar (positive=0, negative=1) items."""
    polar_mask = (y_true == 0) | (y_true == 1)
    n_polar = int(np.sum(polar_mask))
    if n_polar == 0:
        return 0.0
    flips = ((y_true == 0) & (y_pred == 1)) | ((y_true == 1) & (y_pred == 0))
    return float(np.sum(flips) / n_polar)


def top_label_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Top-label Expected Calibration Error using equal-mass bins (spec §7 G5)."""
    n = len(y_true)
    if n == 0:
        return 0.0
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    order = np.argsort(conf)
    bins = np.array_split(order, min(n_bins, n))
    ece = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        ece += (len(b) / n) * abs(float(np.mean(acc[b])) - float(np.mean(conf[b])))
    return float(ece)


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 4) -> float:
    if len(y_true) == 0:
        return 0.0
    one_hot = np.zeros((len(y_true), n_classes), dtype=np.float64)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def cohens_kappa(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    po = float(np.mean(y_true == y_pred))
    pe = 0.0
    for c in range(n_classes):
        pe += float(np.mean(y_true == c)) * float(np.mean(y_pred == c))
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def binary_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Average Precision / PR-AUC without external sklearn dependency."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact AUROC via average ranks (Mann-Whitney U with tie handling)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_tone_metrics(y_true: np.ndarray, p_tone: np.ndarray, sources: Sequence[str] | None = None) -> dict[str, Any]:
    y_pred = np.argmax(p_tone, axis=1)
    unc_stats = class_stats(y_true, y_pred, TONE_TO_IDX["unclear"])
    neg_stats = class_stats(y_true, y_pred, TONE_TO_IDX["negative"])
    res: dict[str, Any] = {
        "n": int(len(y_true)),
        "macro_f1": macro_f1(y_true, y_pred, 4),
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else 0.0,
        "unclear_recall": unc_stats["recall"],
        "unclear_precision": unc_stats["precision"],
        "negative_recall": neg_stats["recall"],
        "sign_flip_rate": sign_flip_rate(y_true, y_pred),
        "ece": top_label_ece(y_true, p_tone, n_bins=15),
        "brier": multiclass_brier(y_true, p_tone, n_classes=4),
        "mean_payoff": mean_payoff(y_true, p_tone, PAYOFF_R),
        "cohens_kappa": cohens_kappa(y_true, y_pred, 4),
    }
    if sources is not None:
        src_arr = np.asarray(list(sources))
        for name, mask in (
            ("nse", src_arr == "nse_announcements"),
            ("rss", src_arr != "nse_announcements"),
        ):
            if np.any(mask):
                res[name] = compute_tone_metrics(y_true[mask], p_tone[mask], sources=None)
    return res


def clustered_stratified_bootstrap(
    strata: Sequence[str],
    cluster_ids: Sequence[str],
    metric_fn: Callable[[np.ndarray], float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """2,000 bootstrap resamples stratified by source stratum and clustered by dedup_cluster_id."""
    n = len(strata)
    if n == 0:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_gt_0": 0.0}
    point = float(metric_fn(np.arange(n)))

    stratum_clusters: dict[str, list[np.ndarray]] = {}
    cluster_map: dict[tuple[str, str], list[int]] = {}
    for i, (st, cid) in enumerate(zip(strata, cluster_ids)):
        cluster_map.setdefault((str(st), str(cid)), []).append(i)
    for (st, _), idxs in cluster_map.items():
        stratum_clusters.setdefault(st, []).append(np.array(idxs, dtype=np.int64))

    rng = np.random.default_rng(seed)
    vals = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        picked: list[np.ndarray] = []
        for clist in stratum_clusters.values():
            k = len(clist)
            chosen = rng.integers(0, k, size=k)
            for c_idx in chosen:
                picked.append(clist[int(c_idx)])
        boot_idx = np.concatenate(picked)
        vals[b] = float(metric_fn(boot_idx))

    return {
        "point": point,
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "p_gt_0": float(np.mean(vals > 0.0)),
    }


def compute_v3_rules_metrics(
    y_true: np.ndarray,
    directions_v3: Sequence[str | None],
    sources: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Score v3 rules baseline (no probabilities; excluded from G5 per spec §6 v1.2)."""
    y_pred = np.array(
        [TONE_TO_IDX.get(str(d or "unclear").lower(), TONE_TO_IDX["unclear"]) for d in directions_v3],
        dtype=np.int64,
    )
    unc_stats = class_stats(y_true, y_pred, TONE_TO_IDX["unclear"])
    neg_stats = class_stats(y_true, y_pred, TONE_TO_IDX["negative"])
    res: dict[str, Any] = {
        "n": int(len(y_true)),
        "has_probs": False,
        "macro_f1": macro_f1(y_true, y_pred, 4),
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else 0.0,
        "unclear_recall": unc_stats["recall"],
        "unclear_precision": unc_stats["precision"],
        "negative_recall": neg_stats["recall"],
        "sign_flip_rate": sign_flip_rate(y_true, y_pred),
        "ece": None,
        "brier": None,
        "mean_payoff": float(np.mean(PAYOFF_R[y_true, y_pred])) if len(y_true) else 0.0,
        "cohens_kappa": cohens_kappa(y_true, y_pred, 4),
    }
    if sources is not None:
        src_arr = np.asarray(list(sources))
        for name, mask in (
            ("nse", src_arr == "nse_announcements"),
            ("rss", src_arr != "nse_announcements"),
        ):
            if np.any(mask):
                sub_dirs = [directions_v3[i] for i in np.where(mask)[0]]
                res[name] = compute_v3_rules_metrics(y_true[mask], sub_dirs, sources=None)
    return res


def _head_v_features(
    rows: Sequence[dict[str, Any]],
    subcats: Sequence[str],
    sigma_mean: float,
    sigma_std: float,
    tv_mean: float,
    tv_std: float,
) -> np.ndarray:
    sub_idx = {s: j for j, s in enumerate(subcats)}
    d = len(subcats) + 1 + 2 + 5  # subcat one-hot + routine + log_sigma + log_tv + weekday(0..4)
    X = np.zeros((len(rows), d), dtype=np.float64)
    off_routine = len(subcats)
    off_sigma = off_routine + 1
    off_tv = off_routine + 2
    off_wd = off_routine + 3
    for i, r in enumerate(rows):
        sc = str(r.get("subcategory_v3") or "")
        if sc in sub_idx:
            X[i, sub_idx[sc]] = 1.0
        X[i, off_routine] = 1.0 if r.get("is_routine_v3") else 0.0
        ls = float(np.log(max(float(r.get("prior_sigma_60d") or 1e-4), 1e-6)))
        lt = float(np.log(max(float(r.get("prior_med_tv20") or 1.0), 1.0)))
        X[i, off_sigma] = (ls - sigma_mean) / max(sigma_std, 1e-6)
        X[i, off_tv] = (lt - tv_mean) / max(tv_std, 1e-6)
        sd = r.get("session_date")
        wd = sd.weekday() if hasattr(sd, "weekday") else 0
        if 0 <= wd < 5:
            X[i, off_wd + wd] = 1.0
    return X


def _fit_binary_lr(X: np.ndarray, y: np.ndarray, C: float) -> tuple[np.ndarray, float]:
    d = X.shape[1]
    lam = 1.0 / max(float(C), 1e-6)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        p = np.clip(sigmoid(X @ w + b), 1e-12, 1.0 - 1e-12)
        nll = -float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        reg = 0.5 * lam * float(np.sum(w * w))
        diff = p - y
        gw = (X.T @ diff) + lam * w
        gb = float(np.sum(diff))
        return nll + reg, np.append(gw, gb)

    res = minimize(loss_and_grad, x0=np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    return res.x[:-1], float(res.x[-1])


def fit_head_v_nontext_lr(
    train_rows: Sequence[dict[str, Any]],
    val_rows: Sequence[dict[str, Any]],
    *,
    c_grid: Sequence[float] = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0),
) -> dict[str, Any]:
    """Fit §6 non-text L2 logistic regression on train eligible rows, choosing C on val."""
    subcats = sorted({str(r.get("subcategory_v3") or "") for r in train_rows if r.get("subcategory_v3")})
    log_sig = np.array([np.log(max(float(r.get("prior_sigma_60d") or 1e-4), 1e-6)) for r in train_rows])
    log_tv = np.array([np.log(max(float(r.get("prior_med_tv20") or 1.0), 1.0)) for r in train_rows])
    s_mean, s_std = float(np.mean(log_sig)), float(np.std(log_sig)) or 1.0
    t_mean, t_std = float(np.mean(log_tv)), float(np.std(log_tv)) or 1.0

    X_tr = _head_v_features(train_rows, subcats, s_mean, s_std, t_mean, t_std)
    y_tr = np.array([int(r["volshock_label"]) for r in train_rows], dtype=np.float64)

    best_c = float(c_grid[0])
    best_w, best_b = _fit_binary_lr(X_tr, y_tr, best_c)
    if len(val_rows) > 0:
        X_va = _head_v_features(val_rows, subcats, s_mean, s_std, t_mean, t_std)
        y_va = np.array([int(r["volshock_label"]) for r in val_rows], dtype=np.float64)
        best_nll = float("inf")
        for c in c_grid:
            w, b = _fit_binary_lr(X_tr, y_tr, float(c))
            p_va = np.clip(sigmoid(X_va @ w + b), 1e-12, 1.0 - 1e-12)
            nll = -float(np.mean(y_va * np.log(p_va) + (1.0 - y_va) * np.log(1.0 - p_va)))
            if nll < best_nll:
                best_nll = nll
                best_c = float(c)
                best_w, best_b = w, b

    return {
        "w": best_w,
        "b": best_b,
        "best_c": best_c,
        "subcats": subcats,
        "sigma_mean": s_mean,
        "sigma_std": s_std,
        "tv_mean": t_mean,
        "tv_std": t_std,
    }


def predict_head_v_nontext_lr(rows: Sequence[dict[str, Any]], model: dict[str, Any]) -> np.ndarray:
    X = _head_v_features(
        rows,
        model["subcats"],
        model["sigma_mean"],
        model["sigma_std"],
        model["tv_mean"],
        model["tv_std"],
    )
    return sigmoid(X @ model["w"] + model["b"])


def evaluate_phase1_gates(
    cand_metrics: dict[str, Any],
    baseline_metrics: dict[str, dict[str, Any]],
    *,
    deltas: dict[str, dict[str, float]],
    unseen_company_f1: float | None,
    unseen_company_n: int = 0,
    head_n_pr_auc: float | None,
    head_c_acc: float | None,
    v3_cat_acc: float | None,
    head_v_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate spec §7 Phase 1 Go/No-Go gates (G1–G10, amended v1.2)."""
    best_base_f1 = max((b["macro_f1"] for b in baseline_metrics.values()), default=0.0)
    best_base_flip = min((b["sign_flip_rate"] for b in baseline_metrics.values()), default=1.0)
    prob_briers = [b["brier"] for b in baseline_metrics.values() if b.get("brier") is not None]
    best_base_brier = min(prob_briers, default=1.0)
    best_base_payoff = max((b["mean_payoff"] for b in baseline_metrics.values()), default=0.0)
    prosus_rss_f1 = (
        baseline_metrics.get("prosus", {}).get("rss", {}).get("macro_f1", 0.0)
    )

    nse_m = cand_metrics.get("nse", {})
    rss_m = cand_metrics.get("rss", {})

    g1_delta_ci_low = deltas.get("macro_f1_vs_best_baseline", {}).get("ci_low", -1.0)
    g1 = (
        cand_metrics["macro_f1"] >= 0.65
        and cand_metrics["macro_f1"] >= best_base_f1 + 0.08
        and g1_delta_ci_low > 0.0
    )
    g2 = (
        cand_metrics["unclear_recall"] >= 0.75
        and nse_m.get("unclear_recall", 0.0) >= 0.80
        and cand_metrics["unclear_precision"] >= 0.65
    )
    g3 = cand_metrics["sign_flip_rate"] <= 0.03 and cand_metrics["sign_flip_rate"] <= best_base_flip
    g4 = rss_m.get("negative_recall", 0.0) >= 0.70
    g5 = cand_metrics["ece"] <= 0.05 and cand_metrics["brier"] < best_base_brier
    g6 = cand_metrics["mean_payoff"] > 0.0 and cand_metrics["mean_payoff"] >= best_base_payoff

    # G7 (amended v1.2 A5): unseen-company slice gated only at n >= 100
    unseen_gated = unseen_company_n >= 100
    unseen_ok = (
        (not unseen_gated)
        or (unseen_company_f1 is not None and unseen_company_f1 >= cand_metrics["macro_f1"] - 0.07)
    )
    g7 = rss_m.get("macro_f1", 0.0) >= prosus_rss_f1 and unseen_ok
    g7_unseen_status = "GATED" if unseen_gated else "INFORMATIONAL_N_LT_100"

    g8 = head_n_pr_auc is not None and head_n_pr_auc >= 0.97

    # G9: suppressed until holdout has >= 100 positive eligible rows
    if head_v_eval is None or head_v_eval.get("n_pos", 0) < 100:
        g9_status = "SUPPRESSED_INSUFFICIENT_POSITIVES"
        g9_pass = True
    else:
        g9_pass = (
            head_v_eval["auroc"] >= 0.60
            and head_v_eval["delta_auroc_vs_lr"] >= 0.02
            and head_v_eval.get("delta_ci_low", -1.0) > 0.0
        )
        g9_status = "PASS" if g9_pass else "FAIL_SHIP_SUPPRESSED"

    g10 = head_c_acc is not None and v3_cat_acc is not None and head_c_acc >= v3_cat_acc

    gates = {
        "G1_macro_f1": g1,
        "G2_unclear": g2,
        "G3_sign_flip": g3,
        "G4_rss_neg_recall": g4,
        "G5_calibration": g5,
        "G6_mean_payoff": g6,
        "G7_robustness": g7,
        "G7_unseen_company_status": g7_unseen_status,
        "G8_head_n": g8,
        "G9_head_v_status": g9_status,
        "G10_head_c": g10,
    }
    tone_promoted = all([g1, g2, g3, g4, g5, g6, g7, g8, g10])
    return {"gates": gates, "phase1_promoted": tone_promoted}


def evaluate_val_gate_preview(
    val_cand_metrics: dict[str, Any],
    val_baseline_metrics: dict[str, dict[str, Any]],
    *,
    deltas: dict[str, dict[str, float]],
    head_n_pr_auc: float | None,
    head_c_acc: float | None,
    v3_cat_acc: float | None,
) -> dict[str, Any]:
    """Evaluate spec §3 L9 val-gate preview (G1-G6, G8, G10, and RSS part of G7)."""
    res = evaluate_phase1_gates(
        val_cand_metrics,
        val_baseline_metrics,
        deltas=deltas,
        unseen_company_f1=None,
        unseen_company_n=0,
        head_n_pr_auc=head_n_pr_auc,
        head_c_acc=head_c_acc,
        v3_cat_acc=v3_cat_acc,
        head_v_eval=None,
    )
    return {
        "l9_passed": bool(res["phase1_promoted"]),
        "gates": res["gates"],
    }


def evaluate_phase2_gates(
    p2_metrics: dict[str, Any],
    p1_metrics: dict[str, Any],
    p2_vs_p1_boot: dict[str, dict[str, float]],
    *,
    teacher_qualified: bool,
) -> dict[str, Any]:
    """Evaluate spec §7 Phase 2 promotion over Phase 1."""
    non_inferior = (
        p2_metrics["macro_f1"] >= p1_metrics["macro_f1"] - 0.01
        and p2_metrics["unclear_recall"] >= p1_metrics["unclear_recall"] - 0.02
        and p2_metrics["ece"] <= p1_metrics["ece"] + 0.01
        and p2_metrics["sign_flip_rate"] <= p1_metrics["sign_flip_rate"] + 0.005
    )
    f1_imp = (
        (p2_metrics["macro_f1"] - p1_metrics["macro_f1"]) >= 0.02
        and p2_vs_p1_boot.get("macro_f1", {}).get("p_gt_0", 0.0) >= 0.90
    )
    payoff_imp = (
        (p2_metrics["mean_payoff"] - p1_metrics["mean_payoff"]) >= 0.03
        and p2_vs_p1_boot.get("mean_payoff", {}).get("p_gt_0", 0.0) >= 0.90
    )
    ece_imp = (
        (p1_metrics["ece"] - p2_metrics["ece"]) >= 0.01
        and p2_vs_p1_boot.get("ece_reduction", {}).get("p_gt_0", 0.0) >= 0.90
    )
    return {
        "teacher_qualified": teacher_qualified,
        "non_inferior": non_inferior,
        "strict_improvement": any([f1_imp, payoff_imp, ece_imp]),
        "phase2_promoted": bool(teacher_qualified and non_inferior and any([f1_imp, payoff_imp, ece_imp])),
    }
