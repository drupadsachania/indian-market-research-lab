"""Separate ledgered holdout scorer for FinBERT-India-v2 (spec §3 L5 & §7).

Refuses to run without a valid frozen holdout manifest matching the dataset SHA-256,
refuses to score the same candidate twice, and appends every run to an immutable JSONL ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from imrl.events.v2_dataset import compute_holdout_manifest_sha256
from imrl.events.v2_metrics import (
    CATEGORY_TO_IDX,
    TONE_TO_IDX,
    binary_auroc,
    binary_pr_auc,
    clustered_stratified_bootstrap,
    compute_tone_metrics,
    compute_v3_rules_metrics,
    evaluate_phase1_gates,
    evaluate_phase2_gates,
    fit_head_v_nontext_lr,
    macro_f1,
    mean_payoff,
    predict_head_v_nontext_lr,
    top_label_ece,
)


class HoldoutGateError(RuntimeError):
    """Raised when L5 manifest or single-use candidate invariants are violated."""


def _load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")
    preds: dict[str, dict[str, Any]] = {}
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            preds[str(row["item_id"])] = row
        return preds
    con = duckdb.connect(":memory:")
    try:
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')").fetchall()]
        rows = con.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").fetchall()
        for r in rows:
            rec = dict(zip(cols, r))
            preds[str(rec["item_id"])] = rec
    finally:
        con.close()
    return preds


def _load_dataset_rows(dataset_path: Path) -> list[dict[str, Any]]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset Parquet not found: {dataset_path}")
    con = duckdb.connect(":memory:")
    try:
        cols = [
            r[0]
            for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{dataset_path.as_posix()}')").fetchall()
        ]
        rows = con.execute(f"SELECT * FROM read_parquet('{dataset_path.as_posix()}')").fetchall()
        return [dict(zip(cols, r)) for r in rows]
    finally:
        con.close()


def _existing_ledger_entries(ledger_path: Path) -> tuple[set[str], set[str]]:
    if not ledger_path.exists():
        return set(), set()
    cands: set[str] = set()
    hashes: set[str] = set()
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        cands.add(str(obj["candidate"]))
        if obj.get("predictions_sha256"):
            hashes.add(str(obj["predictions_sha256"]))
    return cands, hashes


def score_holdout(
    *,
    dataset_path: Path,
    manifest_path: Path,
    predictions_path: Path,
    candidate: str,
    ledger_path: Path,
    out_dir: Path,
    baseline_paths: dict[str, Path] | None = None,
    phase1_preds_path: Path | None = None,
    teacher_qualified: bool = False,
) -> dict[str, Any]:
    if not manifest_path.exists():
        raise HoldoutGateError(f"Refusing to run: frozen holdout manifest missing at {manifest_path} (L5).")
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    predictions_sha256 = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    existing_cands, existing_hashes = _existing_ledger_entries(ledger_path)
    if candidate in existing_cands:
        raise HoldoutGateError(f"Refusing to run: candidate '{candidate}' already scored in {ledger_path} (L5).")
    if predictions_sha256 in existing_hashes:
        raise HoldoutGateError(
            f"Refusing to run: predictions SHA-256 '{predictions_sha256[:12]}...' already scored in {ledger_path} (L5)."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = str(manifest["manifest_sha256"])

    all_rows = _load_dataset_rows(dataset_path)
    holdout_gold_all = [r for r in all_rows if r["split"] == "test" and r["gold_direction"] is not None]
    recomputed_sha = compute_holdout_manifest_sha256(holdout_gold_all)
    if recomputed_sha != manifest_sha:
        raise HoldoutGateError(
            f"Refusing to run: holdout SHA-256 mismatch (dataset={recomputed_sha} vs manifest={manifest_sha})."
        )
    if any(str(r.get("manifest_sha256", "")) != manifest_sha for r in holdout_gold_all):
        raise HoldoutGateError("Refusing to run: dataset row manifest_sha256 does not match frozen manifest.")

    preds = _load_predictions(predictions_path)
    missing = [r["item_id"] for r in holdout_gold_all if r["item_id"] not in preds]
    if missing:
        raise HoldoutGateError(f"Predictions missing {len(missing)} holdout items (first: {missing[0]}).")

    # Filter to non-dedup-dropped eval rows
    eval_rows = [r for r in holdout_gold_all if not r["dedup_dropped_from_eval"]]
    y_true = np.array([TONE_TO_IDX[r["gold_direction"]] for r in eval_rows], dtype=np.int64)
    p_tone = np.array([preds[r["item_id"]]["p_tone"] for r in eval_rows], dtype=np.float64)
    sources = [r["source_id"] for r in eval_rows]
    strata = ["NSE" if s == "nse_announcements" else "RSS" for s in sources]
    clusters = [r["dedup_cluster_id"] for r in eval_rows]

    cand_metrics = compute_tone_metrics(y_true, p_tone, sources=sources)

    # L6 unseen-company slice
    train_symbols = {
        sym
        for r in all_rows
        if r["split"] == "train"
        for sym in (r["linked_symbols"] or [])
    }
    unseen_mask = np.array(
        [
            bool(r["linked_symbols"]) and not (set(r["linked_symbols"]) & train_symbols)
            for r in eval_rows
        ],
        dtype=bool,
    )
    unseen_f1 = (
        macro_f1(y_true[unseen_mask], np.argmax(p_tone[unseen_mask], axis=1), 4)
        if np.any(unseen_mask)
        else None
    )

    # Diagnostic unclear_reason slice
    unclear_slices: dict[str, Any] = {}
    for reason in ("info_absent", "mixed", "other"):
        m = np.array([r.get("unclear_reason") == reason for r in eval_rows], dtype=bool)
        if np.any(m):
            pred_r = np.argmax(p_tone[m], axis=1)
            unclear_slices[reason] = {
                "n": int(np.sum(m)),
                "recall": float(np.mean(pred_r == TONE_TO_IDX["unclear"])),
            }

    # Head N (G8) on all test rows not dedup-dropped
    test_all_eval = [r for r in all_rows if r["split"] == "test" and not r["dedup_dropped_from_eval"]]
    head_n_pr_auc = None
    if all("p_noise" in preds.get(r["item_id"], {}) and preds[r["item_id"]]["p_noise"] is not None for r in test_all_eval):
        y_n = np.array([int(bool(r["is_routine_v3"])) for r in test_all_eval], dtype=np.int64)
        s_n = np.array([float(preds[r["item_id"]]["p_noise"]) for r in test_all_eval], dtype=np.float64)
        head_n_pr_auc = binary_pr_auc(y_n, s_n)
        # Export top 50 disagreements for review queue (G8)
        diffs = np.abs(s_n - y_n)
        top50_idx = np.argsort(-diffs)[:50]
        disagreements = [
            {
                "item_id": test_all_eval[int(i)]["item_id"],
                "source_id": test_all_eval[int(i)]["source_id"],
                "is_routine_v3": bool(y_n[int(i)]),
                "p_noise": float(s_n[int(i)]),
                "abs_diff": float(diffs[int(i)]),
            }
            for i in top50_idx
        ]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{candidate}_head_n_top50_disagreements.json").write_text(
            json.dumps(disagreements, indent=2), encoding="utf-8"
        )

    # Head C (G10)
    head_c_acc = None
    v3_cat_acc = float(
        np.mean([r["category_v3"] == r["gold_category"] for r in eval_rows])
    )
    if all("p_cat" in preds.get(r["item_id"], {}) and preds[r["item_id"]]["p_cat"] is not None for r in eval_rows):
        y_c = np.array([CATEGORY_TO_IDX[r["gold_category"]] for r in eval_rows], dtype=np.int64)
        p_c = np.array([preds[r["item_id"]]["p_cat"] for r in eval_rows], dtype=np.float64)
        head_c_acc = float(np.mean(np.argmax(p_c, axis=1) == y_c))

    # Head V (G9) with real §6 non-text LR + paired bootstrap CI
    hv_rows = [r for r in test_all_eval if r["volshock_eligible"] and r["volshock_label"] is not None]
    hv_pos = sum(int(r["volshock_label"]) for r in hv_rows)
    head_v_eval: dict[str, Any] = {"n_rows": len(hv_rows), "n_pos": hv_pos, "suppressed": hv_pos < 100}
    if hv_pos >= 100 and all(
        "p_volshock" in preds.get(r["item_id"], {}) and preds[r["item_id"]]["p_volshock"] is not None
        for r in hv_rows
    ):
        train_hv = [r for r in all_rows if r["split"] == "train" and r["volshock_eligible"] and r["volshock_label"] is not None]
        val_hv = [r for r in all_rows if r["split"] == "val" and r["volshock_eligible"] and r["volshock_label"] is not None]
        if train_hv:
            lr_model = fit_head_v_nontext_lr(train_hv, val_hv)
            lr_s = predict_head_v_nontext_lr(hv_rows, lr_model)
            y_v = np.array([int(r["volshock_label"]) for r in hv_rows], dtype=np.int64)
            s_v = np.array([float(preds[r["item_id"]]["p_volshock"]) for r in hv_rows], dtype=np.float64)
            hv_strata = ["NSE" for _ in hv_rows]
            hv_clusters = [r["dedup_cluster_id"] for r in hv_rows]
            paired_hv = clustered_stratified_bootstrap(
                hv_strata,
                hv_clusters,
                lambda idx: binary_auroc(y_v[idx], s_v[idx]) - binary_auroc(y_v[idx], lr_s[idx]),
            )
            head_v_eval["auroc"] = binary_auroc(y_v, s_v)
            head_v_eval["lr_auroc"] = binary_auroc(y_v, lr_s)
            head_v_eval["lr_best_c"] = lr_model["best_c"]
            head_v_eval["delta_auroc_vs_lr"] = paired_hv["point"]
            head_v_eval["delta_ci_low"] = paired_hv["ci_low"]
            head_v_eval["delta_ci_high"] = paired_hv["ci_high"]

    # Baselines (including v3_rules per §6 v1.2) & paired bootstrap delta
    v3_dirs = [r.get("direction_v3") for r in eval_rows]
    baseline_metrics: dict[str, dict[str, Any]] = {
        "v3_rules": compute_v3_rules_metrics(y_true, v3_dirs, sources=sources)
    }
    baseline_pred_idx: dict[str, np.ndarray] = {
        "v3_rules": np.array(
            [TONE_TO_IDX.get(str(d or "unclear").lower(), TONE_TO_IDX["unclear"]) for d in v3_dirs],
            dtype=np.int64,
        )
    }
    baseline_predictions_sha256: dict[str, str] = {}
    for b_name, b_path in (baseline_paths or {}).items():
        if not b_path.exists():
            raise FileNotFoundError(f"Baseline predictions file not found: {b_path}")
        baseline_predictions_sha256[b_name] = hashlib.sha256(b_path.read_bytes()).hexdigest()
        b_preds = _load_predictions(b_path)
        bp = np.array([b_preds[r["item_id"]]["p_tone"] for r in eval_rows], dtype=np.float64)
        baseline_pred_idx[b_name] = np.argmax(bp, axis=1)
        baseline_metrics[b_name] = compute_tone_metrics(y_true, bp, sources=sources)

    deltas: dict[str, dict[str, float]] = {}
    best_b_name = max(baseline_metrics, key=lambda k: baseline_metrics[k]["macro_f1"])
    b_pred_best = baseline_pred_idx[best_b_name]
    deltas["macro_f1_vs_best_baseline"] = clustered_stratified_bootstrap(
        strata,
        clusters,
        lambda idx: macro_f1(y_true[idx], np.argmax(p_tone[idx], axis=1), 4)
        - macro_f1(y_true[idx], b_pred_best[idx], 4),
    )

    p1_gate_report = evaluate_phase1_gates(
        cand_metrics,
        baseline_metrics,
        deltas=deltas,
        unseen_company_f1=unseen_f1,
        unseen_company_n=int(np.sum(unseen_mask)),
        head_n_pr_auc=head_n_pr_auc,
        head_c_acc=head_c_acc,
        v3_cat_acc=v3_cat_acc,
        head_v_eval=head_v_eval,
    )

    p2_gate_report = None
    if phase1_preds_path is not None:
        p1_preds = _load_predictions(phase1_preds_path)
        p1_tone = np.array([p1_preds[r["item_id"]]["p_tone"] for r in eval_rows], dtype=np.float64)
        p1_metrics = compute_tone_metrics(y_true, p1_tone, sources=sources)
        p2_vs_p1_boot = {
            "macro_f1": clustered_stratified_bootstrap(
                strata,
                clusters,
                lambda idx: macro_f1(y_true[idx], np.argmax(p_tone[idx], axis=1), 4)
                - macro_f1(y_true[idx], np.argmax(p1_tone[idx], axis=1), 4),
            ),
            "mean_payoff": clustered_stratified_bootstrap(
                strata,
                clusters,
                lambda idx: mean_payoff(y_true[idx], p_tone[idx]) - mean_payoff(y_true[idx], p1_tone[idx]),
            ),
            "ece_reduction": clustered_stratified_bootstrap(
                strata,
                clusters,
                lambda idx: top_label_ece(y_true[idx], p1_tone[idx]) - top_label_ece(y_true[idx], p_tone[idx]),
            ),
        }
        p2_gate_report = evaluate_phase2_gates(
            cand_metrics, p1_metrics, p2_vs_p1_boot, teacher_qualified=teacher_qualified
        )

    record = {
        "candidate": candidate,
        "predictions_sha256": predictions_sha256,
        "baseline_predictions_sha256": baseline_predictions_sha256,
        "scored_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "manifest_sha256": manifest_sha,
        "n_holdout_gold_total": len(holdout_gold_all),
        "n_holdout_gold_eval": len(eval_rows),
        "tone_metrics": cand_metrics,
        "unseen_company_f1": unseen_f1,
        "unseen_company_n": int(np.sum(unseen_mask)),
        "unclear_reason_slices": unclear_slices,
        "head_n_pr_auc": head_n_pr_auc,
        "head_c_acc": head_c_acc,
        "v3_cat_acc": v3_cat_acc,
        "head_v": head_v_eval,
        "baseline_metrics": baseline_metrics,
        "bootstrap_deltas": deltas,
        "phase1_gates": p1_gate_report,
        "phase2_gates": p2_gate_report,
    }

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ledgered holdout scorer for FinBERT-India-v2 (L5).")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to imrl_nlp_v2.parquet")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to holdout_manifest.json")
    parser.add_argument("--predictions", type=Path, required=True, help="Candidate predictions (.parquet or .jsonl)")
    parser.add_argument("--candidate", type=str, required=True, help="Unique candidate name (scored once)")
    parser.add_argument("--ledger", type=Path, required=True, help="Append-only holdout_ledger.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for auxiliary gate outputs")
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        help="Optional name=path baseline prediction file (repeatable)",
    )
    parser.add_argument("--phase1-preds", type=Path, default=None, help="Phase 1 predictions for Phase 2 gate")
    parser.add_argument("--teacher-qualified", action="store_true", help="Confirm §4.0 teacher qualification passed")
    args = parser.parse_args(argv)

    baselines: dict[str, Path] = {}
    for item in args.baseline:
        if "=" not in item:
            print(f"ERROR: --baseline must be name=path, got '{item}'", file=sys.stderr)
            return 2
        k, v = item.split("=", 1)
        baselines[k] = Path(v)

    try:
        rec = score_holdout(
            dataset_path=args.dataset,
            manifest_path=args.manifest,
            predictions_path=args.predictions,
            candidate=args.candidate,
            ledger_path=args.ledger,
            out_dir=args.out_dir,
            baseline_paths=baselines,
            phase1_preds_path=args.phase1_preds,
            teacher_qualified=args.teacher_qualified,
        )
    except (HoldoutGateError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(rec, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
