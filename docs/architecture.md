# IMRL architecture (Phase 1 baseline, 2026-11-08)

## 1. Environment assessment (measured 2026-11-08)

| Item | Finding | Consequence |
|---|---|---|
| OS | Windows 11 Pro 10.0.26300, timezone India Standard Time | Task Scheduler (`schtasks`) available; jobs run in IST |
| CPU / RAM | i5-13500H (12 cores / 16 threads), 15.7 GB RAM, ~4.6 GB free at idle | DuckDB capped at 2 GB / 4 threads; sequential jobs only |
| Disk | C: 192 GB free, D: 423 GB free | Fine for years of EOD history (bhavcopy ≈ 0.6 MB/day zipped) |
| Python | uv 0.11.19 manages CPython 3.12.10 and 3.11.15. The `python` on PATH belongs to another tool's venv (hermes-agent) | Project uses its own uv-managed `.venv` (Python 3.12); never the PATH python |
| Rust | **Not installed** (no rustc/cargo/rustup); no Visual Studio Build Tools (needed for the MSVC target) | Rust ingestion is blocked on an install decision. See §4 |
| Git | 2.52 | Repo initialised locally; nothing committed or pushed |
| Scheduler | `schtasks.exe` present | Phase 6 registers tasks; no services needed |

## 2. Architecture

```
            Windows Task Scheduler (or manual)            config/*.yaml
                         │                                     │
     ┌───────────────────┴─────────────────┐                   │
     │ fetch (Rust `imrl-fetch`)           │  polite HTTP, one │
     │  scripts/build_fetcher.ps1          │  request at a time│
     │  → storage/raw/<source>/<y>/<date>/ │                   │
     │  immutable, sha256-named, read-only │                   │
     │  + raw/_manifests/fetch_manifest.jsonl (one line/attempt)
     └───────────────────┬─────────────────┘                   │
                         ▼  `imrl register-raw` (integrity-checked, idempotent)
                         ▼                                     ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ Python `imrl` package                                       │
     │  db (DuckDB, schema v1) · storage (raw archive, Parquet)    │
     │  registry (sources, instrument master) · validation         │
     │  jobs (locks, run ledger, resume) · logs (JSON lines)       │
     │  later: market/ macro/ patterns/ events/ graph/ risk/       │
     │         portfolio/ (Black-Litterman already verified)       │
     └───────────────────┬─────────────────────────────────────────┘
                         ▼
     storage/imrl.duckdb  ── export ──▶  storage/parquet/<table>/year=YYYY/
                         ▼
     storage/reports/ (Markdown + static Plotly HTML, Phase 6)
```

Principles enforced in code, not just documented:

* **Raw is immutable.** Files are content-addressed (sha256), written with exclusive-create, set
  read-only and registered in `raw_files`. Re-downloading identical content is a no-op.
* **Provenance on every row.** `price_bars` and `observations` carry source, observation date,
  publication and retrieval timestamps (UTC), frequency, quality status, raw file id and
  processing version.
* **Point-in-time macro data.** `observations` keys on `vintage`, so revisions are added as new
  rows and earlier releases are never overwritten. That is what avoids look-ahead bias later.
* **Validation flags, never edits.** Checks write to `quality_issues`. Data is never silently
  repaired, and stale data is reported as stale.
* **One writer at a time.** Each job takes a lock file plus a `job_runs` ledger entry. A dead
  lock is recovered and its run marked `interrupted`. A run key that already succeeded is skipped
  unless `--force`.
* **Memory discipline.** Heavy lifting happens inside DuckDB (SQL, window functions, `COPY`
  to Parquet), so whole histories are never pulled into Python.

## 3. Dependencies

| Package | Why | Phase |
|---|---|---|
| duckdb | analytical DB, CSV/ZIP/Parquet I/O, SQL validation | 1 |
| pyyaml | config files | 1 |
| tzdata | Windows has no IANA tz database; `zoneinfo("Asia/Kolkata")` needs it | 1 |
| numpy | Black-Litterman / risk maths (already-verified module) | 1 |
| pytest (dev) | tests | 1 |
| polars | dataframe work where SQL is awkward | 3, added when first needed |
| scipy, statsmodels | statistics, regression, HAC errors | 3–4 |
| plotly | static HTML charts | 6 |
| scikit-learn | only after baselines exist | 4+, needs justification |
| Rust: reqwest, scraper, serde(+json), csv, zip, chrono, anyhow, tracing, clap | fetcher / file management per spec | pending §4 decision |

No PostgreSQL, Redis, graph DB, GPU, cloud or long-running service.

## 4. Decisions needing approval

1. **Rust toolchain.** *Approved and installed 2026-11-08:* rustup 1.99.1,
   `stable-x86_64-pc-windows-gnu`, minimal profile, 1.0 GB. Installer hash checked against
   static.rust-lang.org.

   **Blocker.** Current Windows API crates (`windows-sys` 0.61 via `windows-link`, pulled in by
   chrono, tokio, mio and schannel) need `dlltool` to create import libraries. The GNU toolchain
   ships `dlltool.exe` (in `lib/rustlib/x86_64-pc-windows-gnu/bin/self-contained/`) but not the
   GNU assembler `as.exe` that dlltool calls. Every build fails with `dlltool ... CreateProcess`.
   A path without spaces doesn't help (tested). Fix options, which need approval:
   * a MinGW-w64 binutils/GCC distribution (e.g. WinLibs), which also gives a C compiler for
     later crates;
   * the MSVC toolchain plus Visual Studio Build Tools (~5–7 GB);
   * a Python fetcher writing the same manifest, keeping the Rust code for later.

   **Resolved 2026-11-08** with option 1 (user-approved): WinLibs GCC 16.2.0 / binutils 2.47
   (UCRT, POSIX threads) unpacked to `%LOCALAPPDATA%\Programs\winlibs\gcc-16.2.0-ucrt-r3`,
   924 MB. SHA-256 verified against the winget manifest. It is **not on the global PATH**:
   `scripts/build_fetcher.ps1` prepends it for the build only (override with `IMRL_MINGW_BIN`).
2. **Where CSV parsing lives.** The spec lists CSV/ZIP ingestion under Rust. DuckDB's `read_csv`
   already parses NSE/BSE/AMFI files in one SQL statement, reading straight from ZIP, with
   streaming and typed output. Proposal: Rust *fetches, archives and validates files*; Python and
   DuckDB *parse them into tables*. This keeps one schema owner and removes a Rust↔Python type
   boundary. It is an architectural change, so it isn't applied yet.

## 5. Repository layout (as built)

```
indian-market-research-lab/
  pyproject.toml  README.md  .gitignore
  config/   settings.yaml  sources.yaml  instruments.yaml  market_holidays.yaml
  python/imrl/   cli.py config.py logs.py db.py schema.sql storage.py registry.py
                 validation.py jobs.py  portfolio/black_litterman.py
  tests/    conftest.py  test_*.py  fixtures/
  docs/     architecture.md data_sources.md methodology.md development_log.md
            research_log.md  research/black_litterman_notes.md
  storage/  (git-ignored) raw/ processed/ parquet/ reports/ logs/ locks/ imrl.duckdb
  rust/  scripts/   (created when their phases start)
```

## 6. Two-week plan

| Day | Work | Done when |
|---|---|---|
| 1 | Phase 1 foundation: schema, raw archive, registry, validation, jobs, logging, CLI | tests pass; `imrl init/status/validate` work (**this session**) |
| 2 | Rust decision → toolchain install; `imrl-fetch` skeleton (clap, tracing, polite reqwest client, archive to raw/) | fetches one NSE file into raw/ with registry entry |
| 3 | NSE index-close loader → `price_bars` (167 indices incl. sectoral, VIX, G-Sec) with validation gate | one real day loads, validates clean, is idempotent |
| 4 | Backfill NSE index history incrementally (resume-safe, 1 req / 3 s) | ≥ 1 year loaded; freshness report correct |
| 5 | NSE market holiday calendar (source to be confirmed) → freshness uses it | holiday file populated from an official source |
| 6 | NSE + BSE UDiFF bhavcopy loaders (equities, ETFs, SGBs) | one day of each loads; corporate-action caveat logged |
| 7 | AMFI NAVAll loader → `observations` (NAV, scheme master) | NAVs load; ETF market price kept separate from NAV |
| 8 | Probe SEBI / CCIL / MOSPI / NSDL FPI / RBI DBIE datasets; update registry | registry statuses verified, blocked sources documented |
| 9 | Phase 3 start: returns, rolling volatility, drawdowns in SQL with window/sample size columns | unit tests vs hand-computed values |
| 10 | Correlations, relative strength, breadth (advance/decline from bhavcopy) | outputs carry window + n |
| 11–12 | First daily Markdown report (data completeness section first) | report generated from real data, no invented text |
| 13 | `scripts/*.ps1` + Task Scheduler registration (manual approval to register) | tasks run once end-to-end |
| 14 | Review: resource measurements, dev log, next-phase plan | documented |
