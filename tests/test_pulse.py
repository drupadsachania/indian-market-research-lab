"""Tests for the layman-readable Market Pulse dashboard."""
from datetime import date

from imrl import pulse


def test_pulse_empty_db_renders_cleanly(settings, con):
    data = pulse.collect(con, root=settings.root)
    assert data["as_of"] == "N/A"
    assert data["cones"] == []
    html_local = pulse.render(data, artifact_mode=False)
    assert ":root {" in html_local
    assert "Indian Market Pulse" in html_local
    html_art = pulse.render(data, artifact_mode=True)
    assert ":root {" not in html_art
    assert "Today's Pulse" in html_art
    assert "Plain-English Guide" in html_art


def test_pulse_populated_and_xss_safe(settings, con):
    con.execute("UPDATE instruments SET name = '</script><script>alert(1)</script>' WHERE instrument_id = 'NSE_IDX:NIFTY_50'")
    con.execute("INSERT INTO price_bars VALUES ('NSE_IDX:NIFTY_50', DATE '2026-12-04', 25000, 25200, 24900, 25100, 100, 1e9, 'nse_index_close', 'daily', NULL, TIMESTAMP '2026-12-04 12:00:00', 'validated', 'f1', '0.1.0')")
    con.execute("CREATE OR REPLACE TABLE hmm_regime_daily (obs_date DATE, p_calm DOUBLE, p_stressed DOUBLE, state_label VARCHAR, p_stressed_5d DOUBLE, p_stressed_21d DOUBLE, p_stressed_63d DOUBLE, method_version VARCHAR)")
    con.execute("INSERT INTO hmm_regime_daily VALUES (DATE '2026-12-04', 0.98, 0.02, 'calm', 0.05, 0.08, 0.09, 'forecast-v1')")
    con.execute("CREATE OR REPLACE TABLE systemic_sentiment_daily (obs_date DATE, n_sectors INTEGER, ar60_pc1 DOUBLE, ar60_pc3 DOUBLE, ar250_pc1 DOUBLE, ar250_pc1_z1y DOUBLE, disp_21d DOUBLE, vix DOUBLE, vrp_rv20 DOUBLE, p_calm_hmm DOUBLE, ad20_breadth DOUBLE, sentiment_composite DOUBLE, method_version VARCHAR)")
    con.execute("INSERT INTO systemic_sentiment_daily VALUES (DATE '2026-12-04', 20, 0.54, 0.72, 0.58, -1.5, 0.02, 15.0, -0.015, 0.98, 1.05, 55.0, 'forecast-v1')")
    con.execute("CREATE OR REPLACE TABLE probabilistic_cones (as_of DATE, instrument_id VARCHAR, horizon_sessions INTEGER, close DOUBLE, shrunk_ann_drift DOUBLE, spot_gjr_vol DOUBLE, p05 DOUBLE, p10 DOUBLE, p25 DOUBLE, p50 DOUBLE, p75 DOUBLE, p90 DOUBLE, p95 DOUBLE, prob_pos DOUBLE, prob_dn5 DOUBLE, prob_up5 DOUBLE, prob_dn10 DOUBLE, oos_hit_80 DOUBLE, oos_hit_90 DOUBLE, oos_n_periods INTEGER, method_version VARCHAR)")
    con.execute("INSERT INTO probabilistic_cones VALUES (DATE '2026-12-04', 'NSE_IDX:NIFTY_50', 21, 25100, 0.08, 0.15, 23500, 24000, 24600, 25300, 26000, 26600, 27000, 0.61, 0.09, 0.14, 0.02, 0.87, 0.91, 46, 'forecast-v1')")

    out = pulse.write(settings, con)
    txt = out.read_text(encoding="utf-8")
    assert out.name == "market_pulse.html"
    assert "</script><script>alert(1)" not in txt
    assert "\\u003c/script>" in txt
    assert "2026-12-04" in txt


def test_pulse_summarize_fields(settings, con):
    con.execute("INSERT INTO price_bars VALUES ('NSE_IDX:NIFTY_50', DATE '2026-12-04', 25000, 25200, 24900, 25100, 100, 1e9, 'nse_index_close', 'daily', NULL, TIMESTAMP '2026-12-04 12:00:00', 'validated', 'f1', '0.1.0')")
    con.execute("CREATE OR REPLACE TABLE probabilistic_cones (as_of DATE, instrument_id VARCHAR, horizon_sessions INTEGER, close DOUBLE, shrunk_ann_drift DOUBLE, spot_gjr_vol DOUBLE, p05 DOUBLE, p10 DOUBLE, p25 DOUBLE, p50 DOUBLE, p75 DOUBLE, p90 DOUBLE, p95 DOUBLE, prob_pos DOUBLE, prob_dn5 DOUBLE, prob_up5 DOUBLE, prob_dn10 DOUBLE, oos_hit_80 DOUBLE, oos_hit_90 DOUBLE, oos_n_periods INTEGER, method_version VARCHAR)")
    con.execute("INSERT INTO probabilistic_cones VALUES (DATE '2026-12-04', 'NSE_IDX:NIFTY_50', 21, 25100, 0.08, 0.15, 23500, 24000, 24600, 25300, 26000, 26600, 27000, 0.61, 0.09, 0.14, 0.02, 0.87, 0.91, 46, 'forecast-v1')")
    con.execute("CREATE OR REPLACE TABLE index_valuations_latest (instrument_id VARCHAR, pe DOUBLE, pe_pct DOUBLE, pb DOUBLE, pb_pct DOUBLE, div_yield DOUBLE, dy_pct DOUBLE, earnings_yield DOUBLE, erp_proxy DOUBLE)")
    con.execute("INSERT INTO index_valuations_latest VALUES ('NSE_IDX:NIFTY_BANK', 15.0, 0.15, 2.1, 0.2, 1.2, 0.6, 6.6, 0.1)")
    con.execute("INSERT INTO index_valuations_latest VALUES ('NSE_IDX:NIFTY_IT', 33.0, 0.85, 7.5, 0.8, 2.0, 0.5, 3.0, -3.5)")
    con.execute("CREATE OR REPLACE TABLE perf_windows (instrument_id VARCHAR, \"window\" VARCHAR, ret DOUBLE)")
    con.execute("INSERT INTO perf_windows VALUES ('NSE_IDX:NIFTY_BANK', '3m', 0.06), ('NSE_IDX:NIFTY_IT', '3m', -0.05)")
    con.execute("CREATE OR REPLACE TABLE drift_diagnostics (instrument_id VARCHAR, ann_vol DOUBLE, vr_21 DOUBLE, z_21 DOUBLE, hurst DOUBLE)")
    con.execute("INSERT INTO drift_diagnostics VALUES ('NSE_IDX:NIFTY_BANK', 0.16, 1.0, 0.2, 0.5), ('NSE_IDX:NIFTY_IT', 0.20, 1.1, 0.5, 0.52)")

    summary = pulse.summarize(pulse.collect(con, root=settings.root))
    assert summary["as_of"] == "2026-12-04"
    assert summary["nifty_cone_21d"]["p50"] == 25300.0
    assert [s["id"] for s in summary["cheap_rising"]] == ["NSE_IDX:NIFTY_BANK"]
    assert [s["id"] for s in summary["expensive_cooling"]] == ["NSE_IDX:NIFTY_IT"]


def test_cli_pulse_readonly_artifact_and_summary(settings, con, tmp_path, capsys):
    import json
    import shutil
    from imrl import cli

    con.execute("INSERT INTO price_bars VALUES ('NSE_IDX:NIFTY_50', DATE '2026-12-04', 25000, 25200, 24900, 25100, 100, 1e9, 'nse_index_close', 'daily', NULL, TIMESTAMP '2026-12-04 12:00:00', 'validated', 'f1', '0.1.0')")
    con.close()

    shutil.rmtree(settings.logs_dir, ignore_errors=True)
    shutil.rmtree(settings.reports_dir, ignore_errors=True)
    out_file = tmp_path / "external" / "pulse_art.html"

    rc = cli.main([
        "--root", str(settings.root),
        "pulse", "--read-only", "--artifact",
        "--out", str(out_file),
        "--summary-json",
    ])
    assert rc == 0
    assert out_file.exists()
    html_txt = out_file.read_text(encoding="utf-8")
    assert ":root {" not in html_txt
    assert "Indian Market Pulse" in html_txt
    assert not settings.logs_dir.exists()
    assert not (settings.reports_dir / "market_pulse.html").exists()

    captured = capsys.readouterr().out.strip()
    parsed = json.loads(captured)
    assert parsed["as_of"] == "2026-12-04"


def test_cli_pulse_readonly_requires_out_or_summary(settings, con, capsys):
    from imrl import cli

    con.close()
    rc = cli.main(["--root", str(settings.root), "pulse", "--read-only"])
    assert rc == 2
    assert "--read-only requires --out" in capsys.readouterr().out
    assert not (settings.reports_dir / "market_pulse.html").exists()


def test_connect_readonly_with_retry_retries_on_lock(settings, con, monkeypatch):
    import duckdb
    from imrl import db

    con.close()
    calls = {"n": 0}
    real_connect = db.connect

    def flaky_connect(s, read_only=False):
        calls["n"] += 1
        if calls["n"] == 1:
            raise duckdb.IOException("Conflicting lock is held on database")
        return real_connect(s, read_only=read_only)

    monkeypatch.setattr(db, "connect", flaky_connect)
    monkeypatch.setattr(db.time, "sleep", lambda _: None)

    c = db.connect_readonly_with_retry(settings, retries=3, delay_s=0.01)
    try:
        assert calls["n"] == 2
    finally:
        c.close()
