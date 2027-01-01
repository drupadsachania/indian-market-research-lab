"""Command-line entry point: `uv run imrl <command>` (manual) or via scripts/*.ps1 (scheduled)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from imrl import db, registry, storage, validation
from imrl.config import load_settings, utc_now
from imrl.jobs import JobAlreadyRunning, job_run
from imrl.logs import setup_logging


def cmd_init(settings, con, log, args) -> int:
    version = db.migrate(con)  # must precede job_run, which writes to the job_runs table
    with job_run(settings, con, "init", f"init:{utc_now().isoformat()}", logger=log) as ctx:
        n_src = registry.load_sources(con, settings.config_dir / "sources.yaml")
        n_inst = registry.load_instruments(con, settings.config_dir / "instruments.yaml")
        ctx.detail = f"schema v{version}; {n_src} sources; {n_inst} instruments"
        print(f"initialised: {ctx.detail}; database {settings.db_path}")
    return 0


def cmd_status(settings, con, log, args) -> int:
    print(f"database: {settings.db_path}  (schema v{db.current_version(con)})")
    for t, n in db.table_counts(con).items():
        print(f"  {t:<16} {n:>10,} rows")
    print("\nsources by status:")
    for status, n in con.execute("SELECT status, count(*) FROM sources GROUP BY 1 ORDER BY 1").fetchall():
        print(f"  {status:<16} {n}")
    fr = validation.freshness_report(con, settings)
    counts = Counter(r["status"] for r in fr)
    cal = fr[0]["calendar"] if fr else "n/a"
    print(f"\ndaily-instrument freshness ({len(fr)} instruments, calendar: {cal}): "
          + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print("\nlast job runs:")
    for row in con.execute("SELECT job_name, status, started_at_utc, finished_at_utc FROM job_runs "
                           "ORDER BY started_at_utc DESC LIMIT 5").fetchall():
        print(f"  {row[0]:<14} {row[1]:<12} start {row[2]} UTC  end {row[3]}")
    return 0


def cmd_validate(settings, con, log, args) -> int:
    with job_run(settings, con, "validate", f"validate:{utc_now().isoformat()}", logger=log) as ctx:
        issues = validation.check_price_bars(con, "price_bars", settings)
        validation.save_issues(con, issues, ctx.run_id)
        sync = validation.sync_quality_status(con, issues)
        if sync["before"] != sync["after"]:
            print(f"quality_status re-synced: {sync['before']} -> {sync['after']}")
        by = Counter((i.severity, i.check) for i in issues)
        ctx.detail = f"{len(issues)} issues"
        print(f"price_bars: {len(issues)} issues" + ("" if issues else " (table has "
              f"{con.execute('SELECT count(*) FROM price_bars').fetchone()[0]} rows)"))
        for (sev, chk), n in sorted(by.items()):
            print(f"  {sev:<8} {chk:<30} {n}")
    return 1 if any(i.severity == "error" for i in issues) else 0


def cmd_export(settings, con, log, args) -> int:
    for table in ("price_bars", "observations"):
        out = storage.export_parquet(settings, con, table)
        print(f"exported {table} -> {out}")
    return 0


def cmd_register_raw(settings, con, log, args) -> int:
    from imrl.raw_import import import_manifest
    with job_run(settings, con, "register_raw", f"register_raw:{utc_now().isoformat()}", logger=log) as ctx:
        counts = import_manifest(settings, con, run_id=ctx.run_id)
        ctx.detail = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "manifest empty or absent"
        print(f"register-raw: {ctx.detail}")
    return 1 if counts.get("integrity_failed") else 0


def cmd_load(settings, con, log, args) -> int:
    from imrl.loaders import news_rss, nse_cm, nse_constituents, nse_fo, nse_index_close, nse_pr, nse_pr_text
    rejected_total = 0
    with job_run(settings, con, "load", f"load:{utc_now().isoformat()}", logger=log) as ctx:
        details = []
        for name, loader in (("nse_index_close", nse_index_close), ("nse_cm", nse_cm), ("nse_fo", nse_fo),
                             ("news_rss", news_rss), ("nse_constituents", nse_constituents),
                             ("nse_pr", nse_pr), ("nse_pr_text", nse_pr_text)):
            results = loader.load_pending(settings, con, ctx.run_id)
            rejected = [r for r in results if r["status"] == "rejected"]
            rejected_total += len(rejected)
            inserted = sum(r.get("rows_inserted", 0) for r in results)
            quarantined = sum(r.get("quarantined", 0) for r in results)
            for r in rejected:
                print(f"  REJECTED {name} {r.get('obs_date')}: {r['detail']}")
            details.append(f"{name}: {len(results)} files, {inserted:,} rows inserted, "
                           f"{quarantined} rows quarantined, {len(rejected)} files rejected")
        bf = nse_index_close.backfill_valuations(settings, con)
        if bf:
            details.append(f"nse_index_valuations_backfill: {bf:,} rows")
        ctx.detail = "; ".join(details)
        print("load: " + "\n      ".join(details))
    return 1 if rejected_total else 0


def cmd_coverage(settings, con, log, args) -> int:
    from imrl.coverage import coverage, weekdays_without_file
    rows = coverage(con)
    print(f"{'instrument':<28}{'first':>12}{'last':>12}{'bars':>7}{'years':>7}{'gaps':>6}{'flagged':>9}")
    for r in rows:
        print(f"{r['instrument_id']:<28}{str(r['first'] or '-'):>12}{str(r['last'] or '-'):>12}{r['bars']:>7}"
              f"{(r['years'] if r['years'] is not None else '-'):>7}{(r['gaps'] if r['gaps'] is not None else '-'):>6}"
              f"{r['flagged']:>9}")
    missing = weekdays_without_file(con)
    print(f"\nweekdays with no NSE file (404; holidays or unpublished): {len(missing)}"
          + (f", e.g. {', '.join(str(d) for d in missing[:6])}" if missing else ""))
    return 0


def cmd_analytics(settings, con, log, args) -> int:
    import time
    from imrl.market import (breadth, correlations, derivatives, etf_tracking, forecast, ipo, performance,
                             regimes, report, returns, snapshot, stylized, valuations, volume)
    with job_run(settings, con, "analytics", f"analytics:{utc_now().isoformat()}", logger=log) as ctx:
        steps = []
        for name, fn in (("returns", returns.build), ("periodic", performance.build_periodic),
                         ("stylized", stylized.build), ("snapshot", snapshot.build), ("breadth", breadth.build),
                         ("performance", lambda c: performance.build_windows(c, settings)),
                         ("rotation", performance.build_rotation), ("concentration", performance.build_concentration),
                         ("correlations", correlations.build), ("regimes", regimes.build), ("volume", volume.build),
                         ("etf_tracking", lambda c: etf_tracking.build(c, settings)), ("ipo", ipo.build),
                         ("derivatives", derivatives.build), ("valuations", valuations.build),
                         ("forecast", forecast.build)):
            t = time.perf_counter()
            res = fn(con)
            steps.append(f"{name}: {res} ({time.perf_counter() - t:.1f}s)")
        path = report.write(settings, con)
        ctx.detail = "; ".join(steps)
        print("\n".join(steps) + f"\nreport: {path}")
    return 0


def cmd_patterns(settings, con, log, args) -> int:
    """Phase 4: run every hypothesis family, record verdicts, write the pattern report.
    Needs the Phase 3 tables (regime_daily, ipo_listings, returns_daily): run `imrl analytics` first."""
    import time
    from imrl.patterns import engine, families, report as preport
    need = {"returns_daily", "regime_daily", "ipo_listings"}
    have = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    if need - have:
        print(f"missing Phase 3 tables {sorted(need - have)}: run `imrl analytics` first")
        return 2
    with job_run(settings, con, "patterns", f"patterns:{utc_now().isoformat()}", logger=log) as ctx:
        t = time.perf_counter()
        cfg = engine.Settings.load(settings)
        items = families.all_families(con, cfg.horizon)
        as_of = con.execute("SELECT max(obs_date) FROM regime_daily").fetchone()[0]
        run_id = engine.run(con, cfg, items, as_of)
        counts = con.execute("SELECT status, count(*) FROM pattern_verdicts WHERE run_id = ? GROUP BY 1 ORDER BY 2 DESC",
                             [run_id]).fetchall()
        path = preport.write(settings, con, run_id)
        ctx.detail = f"run {run_id}: {len(items)} hypotheses; " + ", ".join(f"{s} {n}" for s, n in counts)
        print(ctx.detail + f" ({time.perf_counter() - t:.1f}s)")
        print(f"report: {path}")
    return 0


def cmd_alpha(settings, con, log, args) -> int:
    """Phase 6: evaluate the pre-registered signals net of costs, study new-listing cohorts, build the
    opportunity boards, lock forward baskets, score baskets whose horizon has ended, write the report."""
    import time
    from imrl.alpha import board, engine, ipo, panel, report as areport
    need = {"returns_daily", "ipo_listings"}
    have = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    if need - have:
        print(f"missing Phase 3 tables {sorted(need - have)}: run `imrl analytics` first")
        return 2
    with job_run(settings, con, "alpha", f"alpha:{utc_now().isoformat()}", logger=log) as ctx:
        t0 = time.perf_counter()
        cfg = engine.Config.load(settings)
        stocks = panel.load_stocks(con, cfg.raw["benchmark"])
        data_notes = {**panel.attach_market_cap(con, stocks), **panel.attach_dividends(con, stocks)}
        panel.attach_futures_basis(con, stocks)
        panels = {"stocks": stocks, "fno": stocks,   # fno = the stock panel; its signal is defined only for F&O names
                  "sectors": panel.load_sectors(con, cfg.universes["sectors"].get("exclude", []), cfg.raw["benchmark"])}
        scored = board.score(con, panels)
        run_id, out = engine.run(con, cfg, panels)
        ipo_out = ipo.run(con, run_id, cfg.universes["stocks"]["split_date"], cfg.costs)
        boards = board.build(con, cfg, run_id, panels, out)
        locked = board.lock(settings, con, boards)
        bad = board.verify(settings, con)
        path = areport.write(settings, con, run_id, cfg, boards, ipo_out, data_notes, n_eff=out.get("n_eff"))
        counts = con.execute("SELECT status, count(*) FROM alpha_verdicts WHERE run_id = ? GROUP BY 1 ORDER BY 2 DESC",
                             [run_id]).fetchall()
        ctx.detail = (f"run {run_id}: {len(out['results'])} tests; " + ", ".join(f"{s} {n}" for s, n in counts) +
                      f"; boards {len(boards)}; baskets locked {len(locked)}, scored {scored}"
                      + (f"; TAMPERED baskets {bad}" if bad else ""))
        print(ctx.detail + f" ({time.perf_counter() - t0:.1f}s)")
        print(f"data: {data_notes}")
        print(f"report: {path}")
    return 0


def cmd_news(settings, con, log, args) -> int:
    """Phase 5: load new feed snapshots, extract events (rules + FinBERT), link events to same-session
    moves, snapshot the relationship graph, write the event report. Fetching is done by imrl-fetch."""
    import time
    from imrl.events import association, extract, graph, report as ereport, rules as R, sentiment_index
    from imrl.loaders import news_rss, nse_constituents
    with job_run(settings, con, "news", f"news:{utc_now().isoformat()}", logger=log) as ctx:
        steps = []
        for name, fn in (("load news", lambda: sum(r.get("rows_inserted", 0) for r in news_rss.load_pending(settings, con, ctx.run_id))),
                         ("load constituents", lambda: sum(r.get("rows_inserted", 0) for r in nse_constituents.load_pending(settings, con, ctx.run_id))),
                         ("extract events", lambda: extract.run(settings, con)),
                         ("sentiment_index", lambda: sentiment_index.build(con)),
                         ("associate", lambda: association.build(con, R.Rules.load(settings, con))),
                         ("graph", lambda: graph.build(settings, con, R.Rules.load(settings, con)))):
            t = time.perf_counter()
            res = fn()
            steps.append(f"{name}: {res} ({time.perf_counter() - t:.1f}s)")
        path = ereport.write(settings, con)
        ctx.detail = "; ".join(steps)
        for line in steps:
            print(line)
        print(f"report: {path}")
    return 0


def cmd_review_export(settings, con, log, args) -> int:
    from imrl.events import review
    path, n = review.export(settings, con, limit=args.limit or 120)
    print(f"exported {n} items for review: {path}" if path else "nothing to review")
    return 0


def cmd_review_import(settings, con, log, args) -> int:
    from imrl.events import review
    if not args.file:
        print("--file is required")
        return 2
    try:
        n = review.import_file(settings, con, args.file)
    except review.ReviewError as e:
        print(f"review file rejected: {e}")
        return 1
    print(f"imported {n} reviews from {args.file}")
    return 0


def cmd_models(settings, con, log, args) -> int:
    """One-time download of the local FinBERT model into storage/models/ (about 440 MB)."""
    from imrl.config import load_yaml
    from imrl.events import sentiment
    repo = load_yaml(settings.config_dir / "events.yaml")["sentiment"]["model"]
    print(f"{repo}: {sentiment.download(settings, repo)}")
    return 0


def cmd_dashboard(settings, con, log, args) -> int:
    from imrl.dashboard import write
    path = write(settings, con)
    print(f"dashboard written: {path}")
    if args.open:
        import os
        os.startfile(path)  # opens in the default browser on Windows
    return 0


def cmd_pulse(settings, con, log, args) -> int:
    from imrl import pulse

    if getattr(args, "read_only", False) and not args.out and not args.summary_json:
        print("--read-only requires --out <path> or --summary-json (will not write into storage/)")
        return 2

    data = pulse.collect(con, root=settings.root)
    written_path: Path | None = None
    if args.out or not getattr(args, "read_only", False):
        html_text = pulse.render(data, artifact_mode=bool(getattr(args, "artifact", False)))
        target = Path(args.out) if args.out else (settings.reports_dir / "market_pulse.html")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html_text, encoding="utf-8")
        written_path = target
        if not getattr(args, "summary_json", False):
            print(f"market pulse written: {target}")

    if getattr(args, "summary_json", False):
        print(json.dumps(pulse.summarize(data), ensure_ascii=False))

    if args.open and written_path is not None:
        import os
        os.startfile(written_path)
    return 0


def cmd_roughness(settings, con, log, args) -> int:
    from datetime import date
    from pathlib import Path
    from imrl.roughness import calendar as rcal, capture, ledger, score as rscore

    action = args.action
    if action == "lock":
        rec = ledger.lock(settings.root)
        print("locked:", rec)
        return 0
    if action == "open":
        if not args.window or not args.layer:
            print("--window and --layer are required for --action open")
            return 2
        rec = ledger.open_sealed(settings.root, args.window, args.layer)
        print("opened:", rec)
        return 0
    if action == "forecast":
        as_of = date.fromisoformat(args.date) if args.date else None
        try:
            if args.layer:
                res = rscore.write_live_forecasts(settings, con, args.layer, as_of_date=as_of)
            else:
                res = rscore.write_promoted_forecasts(settings, con, as_of_date=as_of)
        except (rscore.ForecastRefused, rcal.CalendarNotCovered) as exc:
            print("roughness forecast: NOT WRITTEN -", exc)
            return 3
        print("roughness forecast:", res)
        return 0
    if action == "capture-check":
        d = date.fromisoformat(args.date) if args.date else date.today()
        res = capture.check_capture(con, d, Path(settings.root) / "storage" / "roughness" / "capture_log.jsonl")
        print("capture-check:", res)
        return 0
    print(f"unknown roughness action {action!r}")
    return 2


COMMANDS = {"init": cmd_init, "status": cmd_status, "validate": cmd_validate, "export-parquet": cmd_export,
            "register-raw": cmd_register_raw, "load": cmd_load, "coverage": cmd_coverage,
            "dashboard": cmd_dashboard, "pulse": cmd_pulse, "analytics": cmd_analytics, "patterns": cmd_patterns,
            "news": cmd_news, "review-export": cmd_review_export, "review-import": cmd_review_import,
            "models": cmd_models, "alpha": cmd_alpha, "roughness": cmd_roughness}


def _compact(settings) -> int:
    r = db.compact(settings)
    print(f"compacted {r['tables']} tables, {r['rows']:,} rows: {r['before_bytes']/2**20:,.0f} MB -> "
          f"{r['after_bytes']/2**20:,.0f} MB. Original kept at {r['backup']} (delete it once you're satisfied).")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="imrl", description="Indian Market Research Lab")
    ap.add_argument("--root", help="repository root (default: this checkout)")
    ap.add_argument("command", choices=sorted(list(COMMANDS) + ["compact"]))
    ap.add_argument("--open", action="store_true", help="dashboard: open the file in the default browser")
    ap.add_argument("--file", help="review-import: the review JSON written by the reviewer")
    ap.add_argument("--limit", type=int, help="review-export: maximum items in the batch (default 120)")
    ap.add_argument("--read-only", action="store_true", help="pulse: open DuckDB strictly read-only with lock retry")
    ap.add_argument("--artifact", action="store_true", help="pulse: render HTML in artifact mode (no :root block)")
    ap.add_argument("--out", help="pulse: write HTML to custom output path")
    ap.add_argument("--summary-json", action="store_true", help="pulse: print compact JSON summary to stdout")
    ap.add_argument("--action", choices=("lock", "open", "forecast", "capture-check"), default="forecast", help="roughness: sub-action")
    ap.add_argument("--window", help="roughness: sealed window name")
    ap.add_argument("--layer", help="roughness: model layer (R0, R1, R2, R3)")
    ap.add_argument("--date", help="roughness: session date YYYY-MM-DD")
    args = ap.parse_args(argv)
    settings = load_settings(args.root)
    if args.read_only:
        if args.command != "pulse":
            print("--read-only is only supported with the pulse command")
            return 2
        log = None
        con = db.connect_readonly_with_retry(settings)
    else:
        settings.ensure_dirs()
        if args.command == "compact":  # needs exclusive access: no connection may be open
            return _compact(settings)
        log = setup_logging(settings, console=False)
        con = db.connect(settings)
    try:
        if args.command != "init" and db.current_version(con) < db.SCHEMA_VERSION:
            print(f"database schema v{db.current_version(con)} is behind v{db.SCHEMA_VERSION}; "
                  "run `imrl init` first")
            return 2
        return COMMANDS[args.command](settings, con, log, args)
    except JobAlreadyRunning as exc:
        print(f"skipped: {exc}")
        return 3
    finally:
        con.close()
