"""Tests for FinBERT-India-v2 dataset exporter, leakage invariants (L1-L8), and holdout scorer."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pytest

from imrl.events import v2_dataset as vd
from imrl.events import v2_metrics as vm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_v2_holdout as svh  # noqa: E402


# ---------------------------------------------------------------------------
# 1. [CO] Company-name masking (§1.4 & Condition 4)
# ---------------------------------------------------------------------------

def test_company_masking_metacharacters_and_ltd_variants():
    # Regex metacharacters: &, (), ., +
    cases = [
        (
            "L&T Finance (India) Limited",
            "L&T Finance (India) Ltd. has informed the Exchange that L&T Finance (India) Ltd approved a dividend.",
            "[SRC: nse_announcements] [CO] — [CO] has informed the Exchange that [CO] approved a dividend.",
        ),
        (
            "M&M Financial Services Ltd.",
            "M&M Financial Services Limited reported Q2 growth.",
            "[SRC: nse_announcements] [CO] — [CO] reported Q2 growth.",
        ),
        (
            "A+B [Holdings] Private Limited",
            "A+B [Holdings] Pvt. Ltd. signed an order with A+B [Holdings] Pvt Ltd.",
            "[SRC: nse_announcements] [CO] — [CO] signed an order with [CO].",
        ),
        (
            "C.E. Info Systems Limited",
            "C.E. Info Systems Ltd wins mapping contract.",
            "[SRC: nse_announcements] [CO] — [CO] wins mapping contract.",
        ),
    ]
    for title, summary, expected in cases:
        text_model, text_raw, masked = vd.format_model_text("nse_announcements", title, summary)
        assert masked is True
        assert text_model == expected
        assert title in text_raw

    # Non-NSE/BSE RSS must NOT be masked
    rss_model, rss_raw, rss_masked = vd.format_model_text(
        "mint_markets", "Infosys Q2 profit rises", "Infosys beat street estimates."
    )
    assert rss_masked is False
    assert rss_model == "[SRC: mint_markets] Infosys Q2 profit rises — Infosys beat street estimates."
    assert rss_raw == "Infosys Q2 profit rises — Infosys beat street estimates."

    # BSE announcements strip scrip code / -$ before masking
    bse_model, bse_raw, bse_masked = vd.format_model_text(
        "bse_announcements", "Amco India Ltd-$ (530133)", "Amco India Limited has informed the Exchange."
    )
    assert bse_masked is True
    assert bse_model == "[SRC: bse_announcements] [CO] — [CO] has informed the Exchange."
    assert bse_raw == "Amco India Ltd-$ (530133) — Amco India Limited has informed the Exchange."


# ---------------------------------------------------------------------------
# 2. L2 Same-story dedup clustering
# ---------------------------------------------------------------------------

def test_l2_dedup_removes_later_split_members():
    # Cluster 1: 5-gram Jaccard >= 0.8 across train -> val
    # Cluster 2: same company + same subcategory within 3 trading sessions across val -> test
    session_idx = {
        date(2026, 11, 28): 0,
        date(2026, 11, 30): 1,
        date(2026, 12, 2): 2,
        date(2026, 12, 7): 3,
    }
    rows = [
        {
            "item_id": "a1",
            "session_date": date(2026, 11, 28),
            "split": "train",
            "source_id": "mint_markets",
            "text_raw": "RBI MPC keeps repo rate unchanged at six point five percent amid inflation watch",
            "subcategory_v3": "rbi",
            "linked_symbols": [],
            "_title": "RBI",
        },
        {
            "item_id": "a2",
            "session_date": date(2026, 11, 30),
            "split": "val",
            "source_id": "et_markets",
            "text_raw": "RBI MPC keeps repo rate unchanged at six point five percent amid inflation watch today",
            "subcategory_v3": "rbi",
            "linked_symbols": [],
            "_title": "RBI",
        },
        {
            "item_id": "b1",
            "session_date": date(2026, 12, 2),
            "split": "val",
            "source_id": "nse_announcements",
            "text_raw": "TCS Limited — Order win for cloud migration",
            "subcategory_v3": "order_win",
            "linked_symbols": ["TCS"],
            "_title": "TCS Limited",
        },
        {
            "item_id": "b2",
            "session_date": date(2026, 12, 7),
            "split": "test",
            "source_id": "nse_announcements",
            "text_raw": "TCS Limited — Clarification on earlier order win filing",
            "subcategory_v3": "order_win",
            "linked_symbols": ["TCS"],
            "_title": "TCS Limited",
        },
    ]
    cids, dropped = vd.assign_dedup_clusters(rows, session_idx)
    assert cids[0] == cids[1]
    assert dropped[0] is False
    assert dropped[1] is True  # later split (val) removed from eval
    assert cids[2] == cids[3]
    assert dropped[2] is False
    assert dropped[3] is True  # later split (test) removed from eval


# ---------------------------------------------------------------------------
# 3. Helper: synthetic DuckDB builder for L3 / L7 tests
# ---------------------------------------------------------------------------

def _seed_synthetic_db(con: duckdb.DuckDBPyConnection, *, future_ret_shock: float = 0.001) -> None:
    """Populate a minimal schema-complete IMRL DB for v2_dataset tests."""
    con.execute(
        """CREATE TABLE IF NOT EXISTS returns_daily (
               instrument_id VARCHAR, source_id VARCHAR, obs_date DATE,
               ret_log DOUBLE, quality VARCHAR
           )"""
    )
    # 70 trading sessions from 2026-09-01
    start = date(2026, 9, 1)
    sessions: list[date] = []
    cur = start
    while len(sessions) < 85:
        if cur.isoweekday() <= 5:
            sessions.append(cur)
        cur += timedelta(days=1)

    now_ts = datetime(2026, 11, 20, 12, 0, 0)
    for d in sessions:
        con.execute(
            """INSERT INTO price_bars
               (instrument_id, obs_date, source_id, frequency, close, turnover, retrieved_at_utc, quality_status, raw_file_id, processing_version)
               VALUES (?, ?, ?, 'daily', ?, ?, ?, 'validated', 'rf_test', 'v1')""",
            ["NSE_IDX:NIFTY_50", d, "nse_index_close", 24000.0, 1e11, now_ts],
        )
        con.execute(
            "INSERT INTO returns_daily (instrument_id, source_id, obs_date, ret_log, quality) VALUES (?, ?, ?, ?, ?)",
            ["NSE_IDX:NIFTY_50", "nse_index_close", d, 0.001, "validated"],
        )
        # Stock RELIANCE: alternating +/- 0.01 before target date; mutable future return
        ret_val = future_ret_shock if d > date(2026, 11, 20) else (0.01 if d.day % 2 == 0 else -0.01)
        con.execute(
            """INSERT INTO price_bars
               (instrument_id, obs_date, source_id, frequency, close, turnover, retrieved_at_utc, quality_status, raw_file_id, processing_version)
               VALUES (?, ?, ?, 'daily', ?, ?, ?, 'validated', 'rf_test', 'v1')""",
            ["NSE:EQ:INE002A01018", d, "nse_cm_bhavcopy", 2900.0, 5e7, now_ts],
        )
        con.execute(
            "INSERT INTO returns_daily (instrument_id, source_id, obs_date, ret_log, quality) VALUES (?, ?, ?, ?, ?)",
            ["NSE:EQ:INE002A01018", "nse_cm_bhavcopy", d, ret_val, "validated"],
        )
        con.execute(
            "INSERT INTO cm_bar_extras (instrument_id, obs_date, source_id, symbol, series, isin) VALUES (?, ?, ?, ?, ?, ?)",
            ["NSE:EQ:INE002A01018", d, "nse_cm_bhavcopy", "RELIANCE", "EQ", "INE002A01018"],
        )

    # Event on 2026-11-20 pre-market (08:00 IST = 02:30 UTC)
    items = [
        ("ev_train", "nse_announcements", "Reliance Industries Limited", "Reliance Industries Limited wins order.", datetime(2026, 11, 20, 2, 30, 0), date(2026, 11, 20), "order_win"),
        ("ev_null", "nse_announcements", "Reliance Industries Limited", "No session.", datetime(2026, 11, 20, 2, 30, 0), None, "other"),
        ("ev_pilot", "nse_announcements", "Reliance Industries Limited", "Pilot item.", datetime(2026, 11, 21, 2, 30, 0), date(2026, 11, 21), "other"),
        ("ev_val", "mint_markets", "Nifty gains", "Markets rally.", datetime(2026, 12, 1, 2, 30, 0), date(2026, 12, 1), "market_commentary"),
        ("ev_holdout", "mint_markets", "Inflation cools", "CPI eases.", datetime(2026, 12, 8, 2, 30, 0), date(2026, 12, 8), "economic_release"),
        ("ev_unused", "mint_markets", "Late review on old item", "Old news.", datetime(2026, 12, 9, 2, 30, 0), date(2026, 12, 9), "market_commentary"),
        ("ev_prosp", "mint_markets", "Prospective session", "Future review.", datetime(2026, 12, 22, 2, 30, 0), date(2026, 12, 22), "market_commentary"),
    ]
    for iid, src, title, summ, pub_utc, sdate, sub in items:
        rel = "official" if src == "nse_announcements" else "secondary"
        con.execute(
            """INSERT INTO news_items
               (item_id, source_id, title, summary, published_at_utc, published_precision, first_seen_utc, raw_file_id, loader_version)
               VALUES (?, ?, ?, ?, ?, 'second', ?, 'rf_news', 'v1')""",
            [iid, src, title, summ, pub_utc, now_ts],
        )
        con.execute(
            """INSERT INTO events
               (item_id, extractor_version, category, subcategory, event_date_basis, session_date, source_id, source_reliability, sentiment_model, direction, interpretation_confidence, evidence, created_at_utc)
               VALUES (?, 'v3', 'corporate_announcement', ?, 'publication', ?, ?, ?, 'ProsusAI/finbert@abc', 'positive', 'medium', 'test', ?)""",
            [iid, sub, sdate, src, rel, now_ts],
        )
    con.execute(
        "INSERT INTO event_entities VALUES ('ev_train', 'v3', 'stock', 'RELIANCE', 'Reliance', 'exact')"
    )

    reviews = [
        ("r1", "ev_train", "b_train", datetime(2026, 11, 21, 10, 0, 0), "positive", "Order win stated."),
        ("r2", "ev_pilot", "20261112T160040_b8016c", datetime(2026, 11, 12, 16, 0, 40), "unclear", "Pilot."),
        ("r3", "ev_val", "b_val", datetime(2026, 12, 2, 10, 0, 0), "positive", "Rally."),
        ("r4", "ev_holdout", "20261220T090113_994027", datetime(2026, 12, 20, 9, 2, 52), "positive", "Cutoff holdout."),
        ("r5", "ev_unused", "b_after", datetime(2026, 12, 20, 12, 0, 0), "negative", "After cutoff, pre-Dec 21 -> unused."),
        ("r6", "ev_prosp", "b_prosp", datetime(2026, 12, 22, 12, 0, 0), "unclear", "Mixed drivers but positive outlook."),
    ]
    for rid, iid, bid, rts, dirn, rat in reviews:
        con.execute(
            """INSERT INTO event_reviews
               (review_id, item_id, extractor_version, batch_id, reviewed_at_utc, reviewer, agrees, category, direction, confidence, rationale, content_sha256)
               VALUES (?, ?, 'v3', ?, ?, 'opus', true, 'corporate_announcement', ?, 'high', ?, 'sha_test')""",
            [rid, iid, bid, rts, dirn, rat],
        )


def test_l3_future_return_perturbation_invariant(con, settings, tmp_path):
    """L3: Mutating returns/turnover AFTER session_date must not change earlier Head V labels/features."""
    _seed_synthetic_db(con, future_ret_shock=0.001)
    con.commit()
    con.close()

    out1 = tmp_path / "out1"
    vd.export_v2_dataset(settings.db_path, out1, verify_audit_baselines=False)

    # Perturb future returns after 2026-11-20 massively
    con2 = duckdb.connect(str(settings.db_path))
    con2.execute(
        "UPDATE returns_daily SET ret_log = 0.25 WHERE instrument_id = 'NSE:EQ:INE002A01018' AND obs_date > DATE '2026-11-20'"
    )
    con2.execute(
        "UPDATE price_bars SET turnover = 1e12 WHERE instrument_id = 'NSE:EQ:INE002A01018' AND obs_date > DATE '2026-11-20'"
    )
    con2.close()

    out2 = tmp_path / "out2"
    vd.export_v2_dataset(settings.db_path, out2, verify_audit_baselines=False)

    m = duckdb.connect(":memory:")
    r1 = m.execute(
        f"SELECT z_adj_max, volshock_eligible, volshock_label, prior_sigma_60d, prior_med_tv20 FROM read_parquet('{(out1 / 'imrl_nlp_v2.parquet').as_posix()}') WHERE item_id='ev_train'"
    ).fetchone()
    r2 = m.execute(
        f"SELECT z_adj_max, volshock_eligible, volshock_label, prior_sigma_60d, prior_med_tv20 FROM read_parquet('{(out2 / 'imrl_nlp_v2.parquet').as_posix()}') WHERE item_id='ev_train'"
    ).fetchone()
    m.close()

    assert r1[1] is True
    assert r1 == r2


def test_l7_cutoff_and_pilot_and_null_routing(con, settings, tmp_path):
    """L1 & L7: Holdout vs prospective vs unused routing, pilot exclusion, NULL session drop."""
    _seed_synthetic_db(con)
    con.commit()
    con.close()

    out = tmp_path / "out_l7"
    rep = vd.export_v2_dataset(settings.db_path, out, verify_audit_baselines=False)

    m = duckdb.connect(":memory:")
    rows = {
        r[0]: r[1:]
        for r in m.execute(
            f"SELECT item_id, split, gold_direction, gold_excluded_pilot FROM read_parquet('{(out / 'imrl_nlp_v2.parquet').as_posix()}')"
        ).fetchall()
    }
    prosp = m.execute(
        f"SELECT item_id, gold_direction, unclear_reason FROM read_parquet('{(out / 'prospective_gold.parquet').as_posix()}')"
    ).fetchall()
    m.close()

    assert "ev_null" not in rows  # L1: NULL session_date dropped
    assert rows["ev_pilot"] == ("train", None, True)  # F3: pilot excluded
    assert rows["ev_holdout"] == ("test", "positive", False)  # L5: <= cutoff
    assert rows["ev_unused"] == ("test", None, False)  # L7: > cutoff & < Dec 21 -> unused
    assert rows["ev_prosp"] == ("test", None, False)  # L7: >= Dec 21 -> not in main gold
    assert prosp == [("ev_prosp", "unclear", "mixed")]
    assert rep["l7_post_cutoff"] == {"prospective_gold": 1, "unused_pre_prospective": 1}


# ---------------------------------------------------------------------------
# 4. L8 Read-only lock handling
# ---------------------------------------------------------------------------

def test_l8_locked_database_exits_cleanly(tmp_path):
    db_file = tmp_path / "locked.duckdb"
    rw_con = duckdb.connect(str(db_file))
    rw_con.execute("CREATE TABLE t (x INT)")
    try:
        with pytest.raises(vd.DatabaseLockedError):
            vd.open_readonly_db(db_file)
        rc = vd.main(["--db", str(db_file), "--out-dir", str(tmp_path / "out")])
        assert rc == 2
    finally:
        rw_con.close()


# ---------------------------------------------------------------------------
# 5. L5 Holdout scorer refusal, SHA check, single-use ledger & G9 suppression
# ---------------------------------------------------------------------------

def test_l5_holdout_scorer_manifest_refusal_and_ledger(con, settings, tmp_path):
    _seed_synthetic_db(con)
    con.commit()
    con.close()

    out = tmp_path / "export"
    vd.export_v2_dataset(settings.db_path, out, verify_audit_baselines=False)
    ds_path = out / "imrl_nlp_v2.parquet"
    man_path = out / "holdout_manifest.json"
    ledger_path = out / "holdout_ledger.jsonl"

    # Build minimal valid predictions JSONL + provenance sidecars + passing L9 val report
    manifest_sha = json.loads(man_path.read_text(encoding="utf-8"))["manifest_sha256"]

    def _write_prov(p_path: Path, run_id: str) -> Path:
        prov = {
            "run_id": run_id,
            "manifest_sha256": manifest_sha,
            "notebook_git_commit": "fc016f4",
            "seed": 42,
            "epoch": 5,
            "checkpoint_sha256": "abc123",
            "temperatures": {"T_tone": 1.1, "T_cat": 1.0, "T_noise": 1.0, "T_vol": 1.0},
            "max_length": 256,
            "created_at_utc": "2026-12-20T16:00:00+00:00",
        }
        pp = Path(f"{p_path}.provenance.json")
        pp.write_text(json.dumps(prov), encoding="utf-8")
        return pp

    val_rep_pass = tmp_path / "val_report_pass.json"
    val_rep_pass.write_text(
        json.dumps({"manifest_sha256": manifest_sha, "val_gate_preview": {"l9_passed": True}}),
        encoding="utf-8",
    )
    val_rep_fail = tmp_path / "val_report_fail.json"
    val_rep_fail.write_text(
        json.dumps({"manifest_sha256": manifest_sha, "val_gate_preview": {"l9_passed": False}}),
        encoding="utf-8",
    )

    preds_path = tmp_path / "preds.jsonl"
    preds = [
        {"item_id": "ev_holdout", "p_tone": [0.85, 0.05, 0.05, 0.05], "p_cat": [1.0] + [0.0] * 12, "p_noise": 0.02, "p_volshock": 0.1},
        {"item_id": "ev_unused", "p_tone": [0.2, 0.6, 0.1, 0.1], "p_cat": [1.0] + [0.0] * 12, "p_noise": 0.05, "p_volshock": 0.1},
        {"item_id": "ev_prosp", "p_tone": [0.1, 0.1, 0.1, 0.7], "p_cat": [1.0] + [0.0] * 12, "p_noise": 0.05, "p_volshock": 0.1},
    ]
    preds_path.write_text("\n".join(json.dumps(p) for p in preds), encoding="utf-8")

    # 1. Missing provenance sidecar -> refuses (B3)
    with pytest.raises(svh.HoldoutGateError):
        svh.score_holdout(
            dataset_path=ds_path, manifest_path=man_path, predictions_path=preds_path,
            candidate="cand_1", ledger_path=ledger_path, out_dir=out, val_report_path=val_rep_pass,
        )
    _write_prov(preds_path, "run_1")

    # 1b. Failing or missing L9 val report -> refuses (B1/L9)
    with pytest.raises(svh.HoldoutGateError):
        svh.score_holdout(
            dataset_path=ds_path, manifest_path=man_path, predictions_path=preds_path,
            candidate="cand_1", ledger_path=ledger_path, out_dir=out, val_report_path=val_rep_fail,
        )
    with pytest.raises(svh.HoldoutGateError):
        svh.score_holdout(
            dataset_path=ds_path, manifest_path=man_path, predictions_path=preds_path,
            candidate="cand_1", ledger_path=ledger_path, out_dir=out, val_report_path=tmp_path / "missing_val.json",
        )

    # 1c. Missing manifest -> refuses
    with pytest.raises(svh.HoldoutGateError):
        svh.score_holdout(
            dataset_path=ds_path,
            manifest_path=tmp_path / "missing_manifest.json",
            predictions_path=preds_path,
            candidate="cand_1",
            ledger_path=ledger_path,
            out_dir=out,
            val_report_path=val_rep_pass,
        )

    # 2. Tampered manifest SHA -> refuses
    bad_man = tmp_path / "bad_manifest.json"
    bad_doc = json.loads(man_path.read_text(encoding="utf-8"))
    bad_doc["manifest_sha256"] = "0" * 64
    bad_man.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(svh.HoldoutGateError):
        svh.score_holdout(
            dataset_path=ds_path,
            manifest_path=bad_man,
            predictions_path=preds_path,
            candidate="cand_1",
            ledger_path=ledger_path,
            out_dir=out,
            val_report_path=val_rep_pass,
        )

    # 3. Valid run -> succeeds, writes ledger & suppresses G9 (< 100 positives)
    rec = svh.score_holdout(
        dataset_path=ds_path,
        manifest_path=man_path,
        predictions_path=preds_path,
        candidate="cand_1",
        ledger_path=ledger_path,
        out_dir=out,
        val_report_path=val_rep_pass,
    )
    assert rec["phase1_gates"]["gates"]["G9_head_v_status"] == "SUPPRESSED_INSUFFICIENT_POSITIVES"
    assert rec["provenance"]["run_id"] == "run_1"
    assert "val_report_sha256" in rec
    assert ledger_path.exists()
    assert len(ledger_path.read_text(encoding="utf-8").splitlines()) == 1

    # 4. Duplicate candidate -> refuses (each candidate scored once)
    with pytest.raises(svh.HoldoutGateError):
        svh.score_holdout(
            dataset_path=ds_path,
            manifest_path=man_path,
            predictions_path=preds_path,
            candidate="cand_1",
            ledger_path=ledger_path,
            out_dir=out,
            val_report_path=val_rep_pass,
        )

    # 5. Renamed candidate with identical predictions SHA-256 -> refuses (A2 / R6)
    with pytest.raises(svh.HoldoutGateError):
        svh.score_holdout(
            dataset_path=ds_path,
            manifest_path=man_path,
            predictions_path=preds_path,
            candidate="cand_1_renamed",
            ledger_path=ledger_path,
            out_dir=out,
            val_report_path=val_rep_pass,
        )

    # 6. Baseline predictions hashes recorded in ledger & reusable across candidates (F2)
    base_preds_path = tmp_path / "base_prosus.jsonl"
    base_preds = [
        {"item_id": "ev_holdout", "p_tone": [0.70, 0.10, 0.10, 0.10]},
        {"item_id": "ev_unused", "p_tone": [0.25, 0.25, 0.25, 0.25]},
        {"item_id": "ev_prosp", "p_tone": [0.10, 0.20, 0.20, 0.50]},
    ]
    base_preds_path.write_text("\n".join(json.dumps(p) for p in base_preds), encoding="utf-8")
    preds2_path = tmp_path / "preds2.jsonl"
    preds2 = [
        {"item_id": "ev_holdout", "p_tone": [0.90, 0.04, 0.03, 0.03], "p_cat": [1.0] + [0.0] * 12, "p_noise": 0.02, "p_volshock": 0.1},
        {"item_id": "ev_unused", "p_tone": [0.2, 0.6, 0.1, 0.1], "p_cat": [1.0] + [0.0] * 12, "p_noise": 0.05, "p_volshock": 0.1},
        {"item_id": "ev_prosp", "p_tone": [0.1, 0.1, 0.1, 0.7], "p_cat": [1.0] + [0.0] * 12, "p_noise": 0.05, "p_volshock": 0.1},
    ]
    preds2_path.write_text("\n".join(json.dumps(p) for p in preds2), encoding="utf-8")
    _write_prov(preds2_path, "run_2")
    import hashlib
    expected_base_sha = hashlib.sha256(base_preds_path.read_bytes()).hexdigest()
    rec2 = svh.score_holdout(
        dataset_path=ds_path,
        manifest_path=man_path,
        predictions_path=preds2_path,
        candidate="cand_2",
        ledger_path=ledger_path,
        out_dir=out,
        val_report_path=val_rep_pass,
        baseline_paths={"prosus": base_preds_path},
    )
    assert rec2["baseline_predictions_sha256"] == {"prosus": expected_base_sha}

    preds3_path = tmp_path / "preds3.jsonl"
    preds3_path.write_text(preds2_path.read_text(encoding="utf-8").replace("0.90", "0.91").replace("0.04", "0.03"), encoding="utf-8")
    _write_prov(preds3_path, "run_3")
    rec3 = svh.score_holdout(
        dataset_path=ds_path,
        manifest_path=man_path,
        predictions_path=preds3_path,
        candidate="cand_3",
        ledger_path=ledger_path,
        out_dir=out,
        val_report_path=val_rep_pass,
        baseline_paths={"prosus": base_preds_path},
    )
    assert rec3["baseline_predictions_sha256"] == {"prosus": expected_base_sha}
    assert "predictions_sha256" in rec
    assert "v3_rules" in rec["baseline_metrics"]

    # 7. L10 holdout budget: 4th candidate on same manifest -> refuses (B2)
    preds4_path = tmp_path / "preds4.jsonl"
    preds4_path.write_text(preds2_path.read_text(encoding="utf-8").replace("0.90", "0.92").replace("0.04", "0.02"), encoding="utf-8")
    _write_prov(preds4_path, "run_4")
    with pytest.raises(svh.HoldoutGateError, match="budget exhausted"):
        svh.score_holdout(
            dataset_path=ds_path,
            manifest_path=man_path,
            predictions_path=preds4_path,
            candidate="cand_4",
            ledger_path=ledger_path,
            out_dir=out,
            val_report_path=val_rep_pass,
        )


def test_l2_dedup_time_bounded_no_chaining_or_distant_drops():
    """v1.2 L2 (A1): 20-session same-company/subcat and 10-session boilerplate are NOT linked/dropped."""
    session_idx = {date(2026, 11, 1) + timedelta(days=k): k for k in range(35)}
    rows = [
        # Same company + subcat 20 sessions apart across train -> test: must NOT drop
        {
            "item_id": "far_co_1",
            "session_date": date(2026, 11, 2),
            "split": "train",
            "source_id": "nse_announcements",
            "text_raw": "Eppeltone Engineers Limited — Wins Rs 10 Cr order",
            "subcategory_v3": "order_win",
            "linked_symbols": ["EPPELTONE"],
            "_title": "Eppeltone Engineers Limited",
        },
        {
            "item_id": "far_co_2",
            "session_date": date(2026, 11, 22),
            "split": "test",
            "source_id": "nse_announcements",
            "text_raw": "Eppeltone Engineers Limited — Wins Rs 25 Cr new order",
            "subcategory_v3": "order_win",
            "linked_symbols": ["EPPELTONE"],
            "_title": "Eppeltone Engineers Limited",
        },
        # Identical boilerplate 10 sessions apart across train -> val: must NOT link or drop
        {
            "item_id": "bp_1",
            "session_date": date(2026, 11, 5),
            "split": "train",
            "source_id": "nse_announcements",
            "text_raw": "ABC Limited — Trading window closure notice under SEBI PIT regulations",
            "subcategory_v3": "other",
            "linked_symbols": ["ABC"],
            "_title": "ABC Limited",
        },
        {
            "item_id": "bp_2",
            "session_date": date(2026, 11, 15),
            "split": "val",
            "source_id": "nse_announcements",
            "text_raw": "ABC Limited — Trading window closure notice under SEBI PIT regulations",
            "subcategory_v3": "other",
            "linked_symbols": ["ABC"],
            "_title": "ABC Limited",
        },
    ]
    cids, dropped = vd.assign_dedup_clusters(rows, session_idx)
    assert cids[0] != cids[1]
    assert dropped[0] is False and dropped[1] is False
    assert cids[2] != cids[3]
    assert dropped[2] is False and dropped[3] is False


# ---------------------------------------------------------------------------
# 6. unclear_reason regex & Notebook Val-only integrity
# ---------------------------------------------------------------------------

def test_unclear_reason_regex():
    assert vd.classify_unclear_reason("unclear", "Subject only; details in attachment.") == "info_absent"
    assert vd.classify_unclear_reason("unclear", "Positive order win, however margin pressure offset gains.") == "mixed"
    assert vd.classify_unclear_reason("unclear", "Ambiguous statement.") == "other"
    assert vd.classify_unclear_reason("positive", "Details in attachment.") is None


def test_colab_notebook_valid_json_and_no_holdout_scoring():
    nb_path = Path(__file__).resolve().parents[1] / "scripts" / "finbert_v2_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 10
    cell1_src = "".join(nb["cells"][1]["source"])
    cell3_src = "".join(nb["cells"][3]["source"])
    cell4_src = "".join(nb["cells"][4]["source"])
    src_all = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "transformers>=4.46,<5" not in cell1_src
    assert "val_y_t = np.array" in cell3_src
    for sym in ("def set_seed", "def build_optimizer_grouped_params", "def masked_phase1_loss", "train_ds = NewsV2Dataset(train_df)"):
        assert sym in cell4_src
    assert "evaluate_phase1_gates" not in src_all
    assert "test_mask = df['split'] == 'test'" in src_all
    assert "Vansh180/FinBERT-India-v1" in src_all
    assert "pandas>=2.2,<3" in src_all
    assert ".astype('object')" in src_all
    assert "is False" not in src_all
    assert "multi_class" not in src_all
    assert "scikit-learn>=1.5,<2" in src_all
    # v1.4: the notebook never calls the teacher; the prompt lives only in scripts/distill_v2_teacher.py
    assert "decisions.create" not in src_all and "query_teacher" not in src_all
    assert "TEACHER_RUBRIC_VERSION = 'v1.4'" in src_all and "qual_rep.get('rubric_version')" in src_all
    teacher_src = (nb_path.parent / "distill_v2_teacher.py").read_text(encoding="utf-8")
    assert "Judge ONLY the text given below" in teacher_src
    assert 'return "[CO]", summary' in teacher_src
    assert 'f"HEADLINE: {headline}\\n"' in teacher_src and 'f"SUMMARY: {summary}\\n"' in teacher_src
    assert 'RUBRIC_VERSION = "v1.4"' in teacher_src
    assert "minimize_scalar" in src_all
    assert "phase1_val_report.md" in src_all
    assert "phase2_val_report.md" in src_all
    assert "phase2_teacher_targets.parquet" in src_all
    assert "MAX_LEN = 256" in src_all
    assert "provenance.json" in src_all
    assert "val_gate_preview" in src_all
    assert "l9_passed" in src_all
    assert "nll_at_1" in src_all
    assert "RUN_DIR" in src_all
    assert "IsotonicRegression" in src_all


def test_b4_calibration_check():
    # Overconfident logits -> T > 1.0 and nll_at_fitted < nll_at_1
    logits = np.array([
        [6.0, 0.0, 0.0, 0.0],
        [0.0, 6.0, 0.0, 0.0],
        [6.0, 0.0, 0.0, 0.0],
        [0.0, 6.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0],  # wrong confident prediction -> forces T > 1
    ], dtype=np.float32)
    labels = np.array([0, 1, 0, 1, 2], dtype=np.int64)
    res = vm.fit_temperature_checked(logits, labels)
    assert res["temperature"] > 1.01
    assert res["nll_at_fitted"] < res["nll_at_1"]

    # Perfectly separable logits -> hits lower bound exp(-2.5) -> CalibrationCheckError
    easy_logits = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]], dtype=np.float64)
    easy_labels = np.array([0, 1], dtype=np.int64)
    with pytest.raises(vm.CalibrationCheckError):
        vm.fit_temperature_checked(easy_logits, easy_labels)


def test_baseline_lr_adapter_g5_g7_and_head_v_lr():
    # Val-fitted multinomial LR adapter maps 3-class probs by name to 4 classes summing to 1
    val_probs = [
        {"negative": 0.05, "neutral": 0.15, "positive": 0.80},
        {"positive": 0.10, "negative": 0.80, "neutral": 0.10},
        {"neutral": 0.70, "positive": 0.15, "negative": 0.15},
        {"neutral": 0.34, "positive": 0.33, "negative": 0.33},
    ] * 5
    y_val = np.array([0, 1, 2, 3] * 5, dtype=np.int64)
    cids = [f"c{i}" for i in range(len(y_val))]
    adapter = vm.fit_3class_to_4class_adapter(val_probs, y_val, cids)
    out = vm.apply_3class_to_4class_adapter(val_probs[:4], adapter)
    assert out.shape == (4, 4)
    assert np.allclose(out.sum(axis=1), 1.0)

    # v3_rules excluded from G5 (has_probs=False, brier=None)
    v3_m = vm.compute_v3_rules_metrics(y_val, ["positive", "negative", "neutral", "unclear"] * 5)
    assert v3_m["has_probs"] is False
    assert v3_m["brier"] is None

    # G7 unseen-company slice: informational when n < 100, gated when n >= 100
    cand_m = {
        "macro_f1": 0.75, "unclear_recall": 0.82, "unclear_precision": 0.75,
        "sign_flip_rate": 0.01, "ece": 0.02, "brier": 0.20, "mean_payoff": 0.30,
        "nse": {"unclear_recall": 0.85}, "rss": {"negative_recall": 0.80, "macro_f1": 0.75},
    }
    base_m = {
        "prosus": {"macro_f1": 0.55, "sign_flip_rate": 0.04, "brier": 0.35, "mean_payoff": 0.10, "rss": {"macro_f1": 0.60}},
        "v3_rules": v3_m,
    }
    g_info = vm.evaluate_phase1_gates(
        cand_m, base_m, deltas={"macro_f1_vs_best_baseline": {"ci_low": 0.05}},
        unseen_company_f1=0.40, unseen_company_n=28, head_n_pr_auc=0.98, head_c_acc=0.80, v3_cat_acc=0.75,
    )
    assert g_info["gates"]["G7_unseen_company_status"] == "INFORMATIONAL_N_LT_100"
    assert g_info["gates"]["G7_robustness"] is True

    g_gated = vm.evaluate_phase1_gates(
        cand_m, base_m, deltas={"macro_f1_vs_best_baseline": {"ci_low": 0.05}},
        unseen_company_f1=0.40, unseen_company_n=120, head_n_pr_auc=0.98, head_c_acc=0.80, v3_cat_acc=0.75,
    )
    assert g_gated["gates"]["G7_unseen_company_status"] == "GATED"
    assert g_gated["gates"]["G7_robustness"] is False

    # Head V non-text LR fits and predicts probabilities in (0, 1)
    hv_train = [
        {"subcategory_v3": "order_win", "is_routine_v3": False, "prior_sigma_60d": 0.02, "prior_med_tv20": 5e7, "session_date": date(2026, 11, 10), "volshock_label": 1},
        {"subcategory_v3": "other", "is_routine_v3": True, "prior_sigma_60d": 0.015, "prior_med_tv20": 2e7, "session_date": date(2026, 11, 11), "volshock_label": 0},
    ] * 10
    lr = vm.fit_head_v_nontext_lr(hv_train, hv_train[:4])
    preds_hv = vm.predict_head_v_nontext_lr(hv_train[:2], lr)
    assert preds_hv.shape == (2,)
    assert np.all((preds_hv > 0.0) & (preds_hv < 1.0))
