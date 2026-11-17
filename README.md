# Indian Market Research Lab (IMRL)

A private, local research platform that observes Indian markets from public end-of-day data,
builds historical baselines, looks for patterns and tests hypotheses. It is a research lab:
no trading, no broker, no live feeds.

**Status: Phases 1–6 complete (closed 2026-11-17).** Next: Phase 7, forecast accountability at
scale (weekly locked baskets and their scoring).

| Phase | What it delivers | Command |
|---|---|---|
| 1 | Foundation: schema, immutable raw archive, registry, validation, jobs, logging | `imrl init`, `imrl status`, `imrl validate` |
| 2 | Data: NSE index closes (2015–), bhavcopy stocks/ETFs/SGBs (Nov 2021–), F&O (Jul 2024–) | `imrl-fetch daily`, `imrl register-raw`, `imrl load` |
| 3 | Analytics: returns, stylized facts, breadth, correlations, regimes, listings, derivatives | `imrl analytics` |
| 4 | Pattern research with in-sample / out-of-sample verdicts | `imrl patterns` |
| 5 | News and events (rules + local FinBERT, Claude review), relationship graph | `imrl news`, `imrl review-export/import` |
| 6 | Opportunity research net of Indian trading costs, new-listing cohorts, market cap and dividends (total returns), locked forward baskets | `imrl alpha` |

All results carry their window, sample size and out-of-sample status. Boards and baskets
describe groups of instruments in the past; they are evidence to weigh, not advice. See
`docs/research_log.md` for findings and `docs/development_log.md` for what works and what doesn't.

## Quick start (Windows, PowerShell)

```powershell
cd "C:\Users\Drupad\Quants Finance\indian-market-research-lab"
uv sync                       # creates .venv with Python 3.12 + pinned deps (uv sync --extra nlp for FinBERT)
uv run imrl init              # schema, source registry, instrument master
uv run imrl status            # tables, sources, freshness, recent jobs
uv run pytest -W error        # 118 tests
```

Daily cycle (Rust fetcher needs the Rust GNU toolchain + WinLibs binutils, see docs/architecture.md §4):

```powershell
.\scripts\build_fetcher.ps1                     # release build; -Action test runs the 10 Rust tests
$f = '.\rust\ingestion\target\release\imrl-fetch.exe'
& $f daily --source nse_index_close             # also: nse_cm_bhavcopy, nse_fo_bhavcopy, nse_pr_archive
uv run imrl register-raw                        # import the fetch manifest (re-hashes every file)
uv run imrl load                                # parse pending raw files (validation-gated)
uv run imrl analytics                           # Phase 3 tables and report
uv run imrl alpha                               # Phase 6: research, boards, lock/score baskets
.\scripts\daily_news.ps1                        # Phase 5 news cycle
uv run imrl dashboard --open                    # static offline dashboard: storage/reports/dashboard.html
```

Use `uv run`, not the `python` on PATH (that one belongs to another tool's virtualenv).

## Layout
* `config/`: settings, source registry, instruments, holiday calendar (unpopulated), patterns, events,
  graph, alpha (pre-registered signals, splits and cost model)
* `python/imrl/`: the package: `loaders/`, `market/` (Phase 3), `patterns/` (4), `events/` (5),
  `alpha/` (6), `portfolio/`, `console.py` and `dashboard.py`
* `rust/ingestion/`: `imrl-fetch` (polite, resumable, content-addressed fetching)
* `storage/` (git-ignored): `imrl.duckdb`, immutable `raw/`, `parquet/`, `reports/`, `forecasts/`,
  `alpha_baskets/`, `logs/`, `locks/`
* `docs/`: architecture and plan, source assessment, methodology, development and research logs

## Ground rules the code enforces
Raw files are immutable and content-addressed. Every row carries its provenance. Macro data is
stored point-in-time (by vintage). Validation flags problems and never edits data. Missing data
is reported as unavailable or stale, never back-filled. One instance per job, and an interrupted
run is recovered and recorded. Hypotheses and signals are registered before evaluation; a changed
definition needs a new id. Forecasts and baskets are locked (SHA-256, read-only copy) before the
outcome can be known, and are never edited.
