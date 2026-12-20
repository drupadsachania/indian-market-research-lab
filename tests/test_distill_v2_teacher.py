"""Tests for Track A offline 5W1H Teacher -> Reasoning LLM distillation (scripts/distill_v2_teacher.py)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import distill_v2_teacher as dt  # noqa: E402


def _write_synthetic_parquet(path: Path, manifest_sha: str = "m_sha_test") -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        """CREATE TABLE ds (
            item_id VARCHAR, split VARCHAR, source_id VARCHAR, title VARCHAR, summary VARCHAR,
            text_model VARCHAR, is_routine_v3 BOOLEAN, category_v3 VARCHAR, subcategory_v3 VARCHAR,
            gold_direction VARCHAR, gold_category VARCHAR, dedup_cluster_id VARCHAR,
            linked_symbols VARCHAR[], volshock_eligible BOOLEAN, volshock_label INTEGER,
            prosus_probs DOUBLE[], manifest_sha256 VARCHAR
        )"""
    )
    rows = []
    tones = ("positive", "negative", "neutral", "unclear")
    for idx in range(8):
        lbl = tones[idx % 4]
        src = "nse_announcements" if idx % 2 == 0 else "et_markets"
        rows.append([
            f"g_{idx}", "train", src, f"Co{idx} Ltd", f"Co{idx} wins order {idx}",
            f"[SRC: {src}] [CO] — [CO] wins order {idx}" if src == "nse_announcements" else f"[SRC: {src}] Co{idx} — detail",
            False, "corporate_announcement", "order_win", lbl, "corporate_announcement",
            f"cl_g_{idx}", [f"CO{idx}"], False, None, [0.4, 0.3, 0.3], manifest_sha,
        ])
    # Unreviewed train pool for active mining (with duplicate cluster and >2 company items)
    for idx in range(6):
        sym = "TCS" if idx < 4 else f"INFY{idx}"
        cid = "dup_cluster" if idx in (0, 1) else f"cl_u_{idx}"
        rows.append([
            f"u_{idx}", "train", "mint_markets" if idx % 2 == 0 else "nse_announcements",
            f"{sym} news {idx}", f"{sym} details {idx}",
            f"[SRC: mint_markets] {sym} news {idx}" if idx % 2 == 0 else f"[SRC: nse_announcements] [CO] — [CO] details {idx}",
            False, "market_commentary", "other", None, None,
            cid, [sym], True, 1 if idx == 5 else 0, [0.34, 0.33, 0.33], manifest_sha,
        ])
    # Val & Test rows (must never be touched)
    rows.append([
        "v_0", "val", "et_markets", "Val", "Val", "[SRC: et_markets] Val",
        False, "other", "other", "positive", "other", "cl_v", ["VAL"], False, None, [0.8, 0.1, 0.1], manifest_sha,
    ])
    con.executemany("INSERT INTO ds VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.execute(f"COPY ds TO '{path.as_posix()}' (FORMAT PARQUET)")


def test_l4_train_only_guard():
    dt.assert_train_only([{"item_id": "a", "split": "train"}])
    with pytest.raises(dt.LeakageError):
        dt.assert_train_only([{"item_id": "b", "split": "val"}])
    with pytest.raises(dt.LeakageError):
        dt.assert_train_only([{"item_id": "c", "split": "test"}])


def test_flag3_decision2_validation_checks():
    row = {"item_id": "x1", "source_id": "mint_markets", "title": "T", "summary": "S"}
    good = SimpleNamespace(answers={
        "is_noise": SimpleNamespace(choice="no", probabilities={"yes": 0.1, "no": 0.85, "unknown": 0.05}),
        "is_systemic_event": SimpleNamespace(choice="no", probabilities={"yes": 0.1, "no": 0.85, "unknown": 0.05}),
        "polarity": SimpleNamespace(choice="positive", probabilities={"positive": 0.8, "negative": 0.05, "neutral": 0.1, "unclear": 0.05}),
        "vol_impact": SimpleNamespace(score=2, probabilities={"0": 0.1, "1": 0.2, "2": 0.6, "3": 0.1}, confidence=0.75),
    })
    rec = dt.parse_decision2_response(row, "p", good, "3.8.0")
    assert rec["dropped"] is False

    bad_sum = SimpleNamespace(answers={
        **good.answers,
        "polarity": SimpleNamespace(choice="positive", probabilities={"positive": 0.5, "negative": 0.1, "neutral": 0.1, "unclear": 0.1}),
    })
    assert dt.parse_decision2_response(row, "p", bad_sum, "3.8.0")["dropped"] is True

    bad_choice = SimpleNamespace(answers={
        **good.answers,
        "polarity": SimpleNamespace(choice="negative", probabilities={"positive": 0.8, "negative": 0.05, "neutral": 0.1, "unclear": 0.05}),
    })
    with pytest.raises(ValueError, match="argmax"):
        dt.parse_decision2_response(row, "p", bad_choice, "3.8.0")


def test_pava_isotonic_monotone_and_bounded():
    x = np.array([0.3, 0.5, 0.7, 0.9], dtype=np.float64)
    y = np.array([0.8, 0.2, 0.9, 0.95], dtype=np.float64)  # non-monotone at 0.3 vs 0.5
    model = dt.fit_isotonic_pava(x, y)
    preds = dt.predict_isotonic_pava(model, np.array([0.2, 0.3, 0.5, 0.7, 0.9, 0.99]))
    assert np.all(preds >= 0.0) and np.all(preds <= 1.0)
    assert np.all(np.diff(preds) >= -1e-12)


def test_5w1h_fusion_and_diversity_caps():
    d2 = {"dropped": False, "answers": {"polarity": {"probabilities": {"positive": 0.75, "negative": 0.10, "neutral": 0.10, "unclear": 0.05}}}}
    r_neg = {"parsed": {"polarity": "negative", "category": "regulatory", "deciding_terms_present": True, "has_offsetting_drivers": False}}
    q, cat, src = dt.fuse_teacher_outputs(d2, r_neg, "et_markets")
    assert src == "hybrid_5w1h" and cat == "regulatory"
    assert np.isclose(q.sum(), 1.0)
    assert np.argmax(q) == 1  # RSS disagreement favors 5W1H reasoning (0.75 weight)

    # Diversity caps: <= 1 per cluster, <= 2 per company
    pool = [
        {"item_id": "a1", "split": "train", "source_id": "mint_markets", "dedup_cluster_id": "c1", "subcategory_v3": "other", "linked_symbols": ["TCS"], "volshock_eligible": False, "volshock_label": None, "prosus_probs": [0.34, 0.33, 0.33]},
        {"item_id": "a2", "split": "train", "source_id": "mint_markets", "dedup_cluster_id": "c1", "subcategory_v3": "other", "linked_symbols": ["INFY"], "volshock_eligible": False, "volshock_label": None, "prosus_probs": [0.34, 0.33, 0.33]},
        {"item_id": "a3", "split": "train", "source_id": "mint_markets", "dedup_cluster_id": "c2", "subcategory_v3": "order_win", "linked_symbols": ["TCS"], "volshock_eligible": False, "volshock_label": None, "prosus_probs": [0.34, 0.33, 0.33]},
        {"item_id": "a4", "split": "train", "source_id": "mint_markets", "dedup_cluster_id": "c3", "subcategory_v3": "ipo", "linked_symbols": ["TCS"], "volshock_eligible": False, "volshock_label": None, "prosus_probs": [0.34, 0.33, 0.33]},
    ]
    mined = dt.select_active_mining_pool(pool, budget=10)
    ids = [r["item_id"] for r in mined]
    assert "a1" in ids and "a2" not in ids  # dedup cluster cap
    assert "a3" in ids and "a4" not in ids  # <= 2 per company (TCS)


def test_qualify_and_distill_replay_roundtrip(tmp_path):
    ds_path = tmp_path / "ds.parquet"
    out_dir = tmp_path / "teacher"
    out_dir.mkdir()
    _write_synthetic_parquet(ds_path)

    tones = ("positive", "negative", "neutral", "unclear")
    d2_lines, r_lines = [], []
    # Perfect teacher on g_0..g_7 + mined u_0..u_5
    for idx in range(8):
        lbl = tones[idx % 4]
        probs = {k: (0.85 if k == lbl else 0.05) for k in tones}
        d2_lines.append(json.dumps({"item_id": f"g_{idx}", "dropped": False, "answers": {"polarity": {"choice": lbl, "probabilities": probs}}}))
        r_lines.append(json.dumps({"item_id": f"g_{idx}", "parsed": {"who": "Co", "what": "W", "when_where": "Today", "how_mechanism": "M", "deciding_terms_present": True, "has_offsetting_drivers": False, "category": "corporate_announcement", "polarity": lbl, "confidence": 0.9, "rationale": "ok"}}))
    for idx in range(6):
        probs = {"positive": 0.70, "negative": 0.10, "neutral": 0.10, "unclear": 0.10}
        d2_lines.append(json.dumps({"item_id": f"u_{idx}", "dropped": False, "answers": {"polarity": {"choice": "positive", "probabilities": probs}}}))
        r_lines.append(json.dumps({"item_id": f"u_{idx}", "parsed": {"who": "Co", "what": "W", "when_where": "Today", "how_mechanism": "M", "deciding_terms_present": True, "has_offsetting_drivers": False, "category": "corporate_announcement", "polarity": "positive", "confidence": 0.85, "rationale": "ok"}}))

    (out_dir / "gemini_decision2_calls.jsonl").write_text("\n".join(d2_lines) + "\n", encoding="utf-8")
    (out_dir / "reasoning_5w1h_calls.jsonl").write_text("\n".join(r_lines) + "\n", encoding="utf-8")

    # Distill before qualify -> refuses
    with pytest.raises(dt.QualificationError):
        dt.main(["distill", "--replay", "--dataset", str(ds_path), "--out-dir", str(out_dir)])

    rc = dt.main(["qualify", "--replay", "--per-class", "2", "--dataset", str(ds_path), "--out-dir", str(out_dir)])
    assert rc == 0
    qual = json.loads((out_dir / "qualification_report.json").read_text(encoding="utf-8"))
    assert qual["passed"] is True and qual["kappa"] == 1.0

    rc2 = dt.main(["distill", "--replay", "--dataset", str(ds_path), "--out-dir", str(out_dir)])
    assert rc2 == 0
    pq = out_dir / "phase2_teacher_targets.parquet"
    assert pq.exists()
    con = duckdb.connect(":memory:")
    exported_ids = {r[0] for r in con.execute(f"SELECT item_id FROM read_parquet('{pq.as_posix()}')").fetchall()}
    assert exported_ids.issubset({f"u_{i}" for i in range(6)})
    assert "v_0" not in exported_ids


def test_load_env_file_precedence_quotes_and_comments(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "\ufeff# comment\n\nGEMINI_API_KEY='file-key'\nexport OTHER_VAR=\"two words\"\nALREADY=from-file\n"
        "EMPTY=\nnot a pair\nBAD-NAME=x\n",
        encoding="utf-8",
    )
    for k in ("GEMINI_API_KEY", "OTHER_VAR", "EMPTY", "BAD-NAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ALREADY", "from-terminal")

    names = dt.load_env_file(env)

    assert names == ["GEMINI_API_KEY", "OTHER_VAR"]
    assert dt.os.environ["GEMINI_API_KEY"] == "file-key"
    assert dt.os.environ["OTHER_VAR"] == "two words"
    assert dt.os.environ["ALREADY"] == "from-terminal"      # terminal value wins
    assert "EMPTY" not in dt.os.environ and "BAD-NAME" not in dt.os.environ
    assert dt.load_env_file(tmp_path / "missing.env") == []
