# Indian Market Research Lab (IMRL)

A private, local research platform that observes Indian markets from public end-of-day data,
builds historical baselines, looks for patterns and tests hypotheses. It is a research lab:
no trading, no broker, no live feeds.

**Status: Phase 2 under way.** NSE daily index closes are fetched (Rust), archived, and loaded
into `price_bars` (34 instruments, 2–6 Nov 2026 so far).
See `docs/development_log.md` for what works and what doesn't.

## Quick start (Windows, PowerShell)

```powershell
cd "C:\Users\Drupad\Quants Finance\indian-market-research-lab"
uv sync                       # creates .venv with Python 3.12 + pinned deps
uv run imrl init              # schema, source registry, instrument master
uv run imrl status            # tables, sources, freshness, recent jobs
uv run imrl validate          # data-quality checks on price_bars
uv run imrl export-parquet    # storage/parquet/<table>/year=YYYY/
uv run pytest                 # 30 tests
```

Fetching (Rust; needs Rust GNU toolchain + WinLibs binutils, see docs/architecture.md §4):

```powershell
.\scripts\build_fetcher.ps1                     # release build; -Action test runs the unit tests
.\rust\ingestion\target\release\imrl-fetch.exe --root . daily --source nse_index_close --from 2026-11-02 --to 2026-11-06
uv run imrl register-raw                        # import the fetch manifest (re-hashes every file)
uv run imrl load                                # parse pending raw files into price_bars (validation-gated)
uv run imrl dashboard --open                    # static offline dashboard: storage/reports/dashboard.html
```

Use `uv run`, not the `python` on PATH (that one belongs to another tool's virtualenv).

## Layout
* `config/`: settings, source registry, instrument master, holiday calendar (unpopulated)
* `python/imrl/`: the package (db, storage, registry, validation, jobs, logs, cli, portfolio)
* `storage/` (git-ignored): `imrl.duckdb`, immutable `raw/`, `parquet/`, `logs/`, `locks/`
* `docs/`: architecture and plan, source assessment, methodology, development and research logs

## Ground rules the code enforces
Raw files are immutable and content-addressed. Every row carries its provenance. Macro data is
stored point-in-time (by vintage). Validation flags problems and never edits data. Missing data
is reported as unavailable or stale, never back-filled. One instance per job, and an interrupted
run is recovered and recorded.
