"""Shared evaluation metrics, calibration, bootstrap CIs, and Go/No-Go gates (spec v1.1)."""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize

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


def fit_temperature(logits: np.ndarray, labels: np.ndarray, *, binary: bool = False) -> float:
    """Fit post-hoc temperature scaling scalar T > 0 on validation logits only."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) == 0:
        return 1.0

    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        scaled = logits / t
        if binary:
            p = np.clip(sigmoid(scaled), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1.0 - p)))
        p = np.clip(softmax(scaled), 1e-7, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(labels)), labels])))

    res = minimize(nll, x0=np.array([0.0]), bounds=[(-2.5, 2.5)], method="L-BFGS-B")
    return float(np.exp(res.x[0]))


def apply_temperature(logits: np.ndarray, temperature: float, *, binary: bool = False) -> np.ndarray:
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float64) / t
    return sigmoid(scaled) if binary else softmax(scaled)


def adapt_3class_probs(
    probs_3class_by_name: Sequence[dict[str, float]],
    tau_b: float,
    temperature: float = 1.0,
) -> np.ndarray:
    """Map 3-class baseline probabilities by label name (never index) into 4-class TONE_LABELS.

    Per spec §6: predict `unclear` when max p < tau_b after temperature scaling.
    """
    n = len(probs_3class_by_name)
    if n == 0:
        return np.zeros((0, 4), dtype=np.float64)
    raw = np.zeros((n, 3), dtype=np.float64)
    for i, d in enumerate(probs_3class_by_name):
        norm = {str(k).lower(): float(v) for k, v in d.items()}
        p_pos = norm.get("positive", norm.get("pos", 0.0))
        p_neg = norm.get("negative", norm.get("neg", 0.0))
        p_neu = norm.get("neutral", norm.get("neu", 0.0))
        raw[i] = [p_pos, p_neg, p_neu]
    raw = np.clip(raw, 1e-7, 1.0)
    raw = raw / np.sum(raw, axis=1, keepdims=True)
    if abs(temperature - 1.0) > 1e-6:
        raw = softmax(np.log(raw) / max(temperature, 1e-4))
    max_p = np.max(raw, axis=1)
    u = np.where(max_p < tau_b, np.clip(1.0 - max_p / max(tau_b, 1e-6), 0.55, 1.0), 0.0)
    out = np.zeros((n, 4), dtype=np.float64)
    out[:, :3] = raw * (1.0 - u[:, None])
    out[:, 3] = u
    return out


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


def evaluate_phase1_gates(
    cand_metrics: dict[str, Any],
    baseline_metrics: dict[str, dict[str, Any]],
    *,
    deltas: dict[str, dict[str, float]],
    unseen_company_f1: float | None,
    head_n_pr_auc: float | None,
    head_c_acc: float | None,
    v3_cat_acc: float | None,
    head_v_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate spec §7 Phase 1 Go/No-Go gates (G1–G10)."""
    best_base_f1 = max((b["macro_f1"] for b in baseline_metrics.values()), default=0.0)
    best_base_flip = min((b["sign_flip_rate"] for b in baseline_metrics.values()), default=1.0)
    best_base_brier = min((b["brier"] for b in baseline_metrics.values()), default=1.0)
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
    g7 = (
        rss_m.get("macro_f1", 0.0) >= prosus_rss_f1
        and (unseen_company_f1 is None or unseen_company_f1 >= cand_metrics["macro_f1"] - 0.07)
    )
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
        "G8_head_n": g8,
        "G9_head_v_status": g9_status,
        "G10_head_c": g10,
    }
    tone_promoted = all([g1, g2, g3, g4, g5, g6, g7, g8, g10])
    return {"gates": gates, "phase1_promoted": tone_promoted}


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
