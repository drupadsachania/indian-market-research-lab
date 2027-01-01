# Development log

## 2027-01-01 - Year-end study and live roughness fixes

* Study: `research/2027-01-01_year_end/REPORT.md`. Audit confirmed the 26 Dec roughness results; C1 (neural nets) passed its sealed
  test; H30 (ML stock ranking) and H31 (range-based sizing) failed in development, so their holdouts stay closed.
* Live forecasts: the next scheduled session is now passed to `build_panel`, so "results due next session" can be raised. Forecasts
  are refused when late, when sessions are missing, for short special sessions, or when the holiday list does not cover the year.
  Refits are on fixed dates. `build_panel` reads column arrays (peak memory 3.0 to 1.8 GB, identical values).
* `config/market_holidays.yaml` is populated for 2026 and 2027 (2027 from two reports of the circulars; NSE's PDF not read).
* `daily_cycle.ps1` ends with an error code when no roughness forecast was written.
* Open: 28-31 Dec not fetched; six special sessions missing from stock data since Nov 2023; the daily cycle is not scheduled.

## 2026-12-26: 2015-2021 stock backfill (data task D1)

* **Data:** `nse_cm_bhavcopy_legacy` and `nse_pr_archive` fetched for 2015-11-02 to 2021-11-05, plus the
  12-24 Dec 2026 gap for prices, indices, F&O and PR. 1,488 old sessions, 2,571,945 bars, 4,189 securities.
  506 companies traded in 2016 are gone by Dec 2026 and are kept (no survivorship bias).
* **Registered studies are pinned to their original window.** `REGISTERED_STOCK_START` (2021-11-08, in
  `market/common.py`) bounds the alpha panel, the new-listings table and the gold ETF pattern. Without it the next
  `imrl alpha` would have mixed 2015-2021 into results registered on data from Nov 2021. On a copy of the database,
  before and after: returns, breadth, listings, mood composite, alpha and pattern result tables are identical.
* **No signal or strategy statistic was computed on the new years.** They are the development window of the
  registered stock hypotheses; a study that uses them must be registered first.
* **Two loader/parser gaps in old NSE files, fixed:**
  * `cm13JUL2020bhav.csv` dates its rows `13-Jul-20` (read as year 20, file rejected). Two-digit years are now read
    as 20xx; the date must still equal the requested one. Its closes and previous closes match both neighbouring days.
  * Bonus/split texts such as `BON 1:2/DIV-RS 1.10 PS` and `STK SPT10 TO1` were missed or half-applied: 12 ex-dates
    in 2016-2018 changed, e.g. BAJFINANCE 2016-09-08 -49.0% -> +2.1%. No return after 8 Nov 2021 changed, so the
    method version stays `returns-v2`.
* **Checks:** no missing session against the Nifty 50 calendar, no impossible bar or duplicate; NSE's published previous
  close equals the stored one on all 2.1 million EQ rows. The turnover-weighted return of the 500 most traded
  stocks correlates 0.91-0.98 a year with the Nifty 500, the same as in the years already loaded.
* **Known limits:** demergers and rights issues are not adjusted. Most demergers are flagged and excluded, but some
  moves stay `validated` (KPIT 2019-01-24 -40.5%, IDEA 2019-03-29 -37.1%, M&MFIN 2020-07-22 -32.5%). 581 old
  returns are flagged, 569 of them in stocks under Rs 5. The CONCOR 2018-06-26 split text is cut off, so it is flagged.
  NSE has no index file for 2015-12-01 and 2016-06-20. The PR file for 2018-01-02 duplicates another day's.
* **Load order matters:** load old files in one date-ordered pass. Loading single days out of order created false
  price-jump flags.
* **Tests:** 195 passed under `pytest -W error`.

## 2026-12-20: BSE feeds, BSE classification rules and BSE notice timestamps

* **New sources:** `bse_announcements` and `bse_notices` (RSS, official). They arrived with the FinBERT-India-v2
  merge (`009f71b`) and were first fetched at 19:04 IST.
* **Problem:** BSE announcements carry a free-text description, not NSE's `|SUBJECT:` line. Matching NSE
  subject substrings let purpose words decide the category ("newspaper publication of ... results" became
  `results`; a board meeting "to consider ... amalgamation" became `merger`), and 19 of 31 fell into `other`.
  Every BSE exchange notice was a non-routine `regulatory` event, although its substance is in a PDF.
* **`bse_announcement_rules` / `bse_notice_rules` (`config/events.yaml`):** ordered regexes checked before
  `nse_subjects`. `other` drops to 4 (all attachment-only). All notices are routine (`surveillance` or
  `exchange_notice`). Tax searches and exchange penalties get a negative prior.
* **Timestamps:** BSE labels IST wall-clock time "GMT" (the announcements feed fetched at 19:04 IST said
  `lastBuildDate ... 19:04:02 GMT`). `news_rss` now reads `bse_notices` RFC 822 dates as IST. Announcements
  use the NSE-style format and were already right.
* **Extractor version not bumped:** the change only touches BSE sources, so all NSE, SEBI and publisher
  interpretations are unchanged. Bumping to v4 would re-extract about 25,000 items and detach the event reviews.
* **Database correction (one-off):** 34 `bse_notices` timestamps were shifted by −5h30. The 62 unreviewed BSE
  v3 events (and their 15 entity links) were deleted and re-derived with `imrl news`. The 3 BSE items already
  reviewed by the 19:08 scheduled run keep their original events, so their reviews still describe what was judged.
* **Tests:** two new BSE tests built from the day's real descriptions. 181 passed under `pytest -W error`.

## 2026-12-15: bonus/split ex-date returns adjusted (returns-v2, breadth-v2, listings-v3)

* **Problem:** NSE's published previous close is almost never adjusted on bonus/split ex-dates. The
  2026-12-06 rule (flag > 35% log moves near a sighting) caught big actions, but small bonuses still
  showed up as validated falls of 17-26%: 9 days, e.g. CONCOR 1:4 on 2025-07-04 at -19.5%, CUB 1:3 on
  2026-06-12 at -21.5%.
* **`returns.ca_factors(purpose)`:** parses the price factor from the purpose text. Bonus a:b gives
  b/(a+b). A face-value split or consolidation from X to Y gives Y/X, including NSE's run-together
  text ("CNSLDATNRE1 TO RS10", "FRM RS 5TO RE 1"). It also catches a bonus combined with a dividend
  (classified `dividend`).
  * Coverage: 671 of 678 purpose rows parse. The 7 that don't have no target value.
* **`returns.build`:** on the ex-date, the base is multiplied by the factor. The factor is stored in
  the new `ca_factor` column. It is not applied when:
  * NSE's previous close already reflects it (within 2%);
  * the sightings disagree on the ratio;
  * applying it would make the move bigger. That marks a shifted ex-date or a preference-share bonus:
    without this check, TVS Motor (2025-08-25) became +398% and VST Industries (2024-08-30) +954%.
  * The > 35% / > 60% flags still apply after adjustment.
* **Same adjusted base:** `breadth.build` and new-listing returns (`market/ipo.py`) now use it on
  ex-dates. ZIMLAB's first-month return is now -5.6%, not the fake -66%.
* **Live rebuild:** 333 returns adjusted. All 140 bonus/split ex-dates with a sighting are now
  validated, versus 117 flagged before. Tech Mahindra on 2026-11-30 is +4.8%. No significant moves fall
  on adjusted days.
* **Limitation:** sightings start Nov 2021, so earlier small bonuses are not adjusted.
* **Tests:** `tests/test_returns_ca.py` (18) covers ratio parsing, the adjustment, an already-adjusted
  previous close, conflicting ratios, a shifted ex-date, and breadth. 162 passed under
  `pytest -W error`.
* **Still to update:** the hypothesis text in `patterns/families.py` still says `listings-v2`. It was
  left alone because it is pre-registered text.

## 2026-12-06: quantitative diagnostics fixes, valuations, forecast engine, and sentiment v3

* **Data quality & returns (`validation.py`, `returns.py`, `association.py`):**
  * `check_price_bars` now uses NSE's `prev_close_published` (when `cm_bar_extras` exists) for `return_outlier` checks and applies a `0.35` threshold to `volatility_index` (India VIX).
  * `returns.build` no longer propagates `prev_quality = 'flagged'` on `exchange_prev_close` rows or flags legitimate 16%–35% equity moves; only errors, unadjusted >35% corporate-action jumps (`bonus`/`split` sightings ±1d), or >60% jumps are marked `flagged`. This eliminated silent zero-return truncation in `imrl alpha` and removed the `TECHM -64.62%` ex-bonus false positive from `significant_moves`.
* **Index valuations (`nse_index_close.py`, `valuations.py`):**
  * `nse_index_close` now ingests `P/E`, `P/B`, and `Div Yield` into `observations` (`backfill_valuations` backfilled **221,503 rows** across all 2,740 archived CSVs).
  * `imrl.market.valuations` builds `index_valuations_latest` with empirical percentiles, earnings yield, trailing drifts, and ERP vs `NSE_IDX:RATE_1D`.
* **Forecast & systemic sentiment engine (`imrl.market.forecast`, `forecast-v1`):**
  * Added `drift_diagnostics` (Merton SNR, Lo-MacKinlay heteroskedasticity-robust VR, variance-scaling Hurst, Bayes-Stein shrinkage), `vol_forecasts` (Garman-Klass OHLC vol, GJR-GARCH(1,1) with Student-t, HAR-RV with OOS $R^2$/QLIKE, VRP), `hmm_regime_daily`/`hmm_regime_params` (point-in-time Hamilton 2-state Gaussian HMM), `systemic_sentiment_daily` (PCA Absorption Ratio + composite), and `probabilistic_cones` (20,000-path GJR-GARCH FHS cones with OOS walk-forward calibration).
* **Alpha engine statistical rigor (`alpha/panel.py`, `sharpe.py`, `engine.py`, `board.py`, `report.py`):**
  * Removed $t+1$ close look-ahead from `eligible()` (untradable $t+1$ names earn 0% rather than being retroactively dropped), added `effective_trials()` ($N_{\text{eff}} = 9.4$) for DSR, inverse-collinearity decorrelated signal weights in `board.build()`, and per-period `predictive_interval()` for basket CI evaluation.
* **Event intelligence v3 & pipeline (`config/events.yaml`, `rules.py`, `extract.py`, `sentiment_index.py`, `report.py`, `scripts/daily_cycle.ps1`):**
  * Bumped `EXTRACTOR_VERSION = "v3"` with deterministic `macro_tone_rules` (fixing FinBERT hawkish-macro inversion), demerger-vs-IPO separation, `Co.` entity normalization, and cached FinBERT score reuse (**8,872/8,872** non-routine items reused).
  * Added `news_sentiment_daily` (`sentiment-idx-v1`) and `scripts/daily_cycle.ps1` enforcing `load -> validate -> analytics -> news -> alpha -> dashboard`.
* **Verification:** **138 passed** under `pytest -W error`; full live pipeline re-run completed through `2026-12-04`; `board.verify()` and `forecasts.verify()` clean (`[]`).

## 2026-11-24: fetcher range mode, AMFI NAV history, fund NAV study

* **`imrl-fetch range --source S --from --to --chunk-days N`:** for sources with
  `{FROM_DD-MON-YYYY}`/`{TO_DD-MON-YYYY}` URL templates. It runs newest chunk first; the manifest
  target_date is the chunk end, and chunks already archived are skipped. Rust tests: 11 (range chunking,
  range URL).
* **AMFI NAV history:** 18 May to 23 Nov 2026, 24 files, 148 MB (all schemes). Monthly requests failed
  (dropped connections); weekly ones work.
* **Index closes** fetched to 23 Nov.
* **`research/2026-11-24_fund_nav_study/`:** reads the 7 held schemes plus their Direct twins straight
  from the raw files. No loader or table yet; a NAV loader is the natural next step if fund research
  continues.



* **Delivered** (commit 5426bcf):
  * `imrl alpha`: 42 pre-registered tests over stocks, F&O names and sector indices, net of Indian
    delivery costs, with in-sample / out-of-sample verdicts, BH and Deflated Sharpe;
  * opportunity boards and locked forward baskets;
  * new-listing cohorts;
  * market cap and dividends from the NSE PR archive (total returns);
  * the dashboard's Opportunity research panel.
* **Outcome:** no signal validated.
  * Dividend yield passed in-sample and weakened out of sample.
  * 6 post-hoc candidates (large, liquid, low-volatility stocks near their highs) at about +0.03% a week
    net, with CIs including zero.
  * Clearest result: SME listings with a weak day 1 lagged Nifty 500 by about 15% over a month out of
    sample.
* **Tests:** 118 Python and 10 Rust, all passing.
* **Carried forward to Phase 7:**
  * the 2 baskets locked 2026-11-14 (signal date 12 Nov) enter at the 16 Nov close; they can be scored
    once data through 23 Nov is fetched and `imrl alpha` re-runs;
  * a weekly fetch, `imrl alpha`, score cycle (a scheduled task, after approval);
  * IPO issue price, subscription and anchor data;
  * fundamentals (XBRL);
  * Nifty 500 total-return index;
  * stock options (implied volatility);
  * the official holiday calendar.
* **Data freshness at close:** prices to 2026-11-12. The fetch for 13–17 Nov has not been run.

## 2026-11-14 (later): market cap and dividends (user choice)

* **Source:** `nse_pr_archive`, NSE's daily PR zip.
  * Probed 5 dates, one request each.
  * Backfilled 1,239 files (2021-11-08 to 2026-11-13; 71 holiday 404s; one retry succeeded) in about
    85 minutes at 3 s spacing.
  * 514 MB in storage/raw.
* **Fetcher:** `{DDMMYY}` URL placeholder plus a Rust test. 10 Rust tests pass.
* **Migration 013:** market_cap_daily, corporate_action_sightings, alpha_board.market_cap.
* **Loader `nse_pr`:**
  * v1 crashed on actions with no ex-date;
  * v2 handled abbreviations (DV, RGHTS, FVSPLT);
  * v3 handled amounts without "RS".

  Bulk insert by typed `unnest` lists, because executemany was too slow (more than 10 minutes for 80
  files; now 2 minutes for all).
* **Panel:**
  * `attach_market_cap`, vectorised: anchors plus forward-fill;
  * `attach_dividends` (total returns);
  * signals `size_mcap` and `div_yield_12m`;
  * engine method alpha-v2.
* **Board:**
  * positive out-of-sample net required;
  * the market cap column appears in the report and dashboard;
  * basket turnover is computed only against baskets of the same method version.
* **Tests:** `tests/test_nse_pr.py` (4): date formats, purposes including real abbreviations, latest-file
  resolution and summing, skip without dates, market-cap back-cast/forward, total-return arithmetic.

## 2026-11-14: Phase 6 opportunity research engine

* **User intent:** decision-support numbers that would hold up with real money: net of costs, out of
  sample, tracked forward. Not advice, not trading.
* **Built:**
  * `python/imrl/alpha/` (panel, signals, costs, sharpe, engine, board, ipo, report);
  * `config/alpha.yaml`;
  * migration 012 (alpha_signals, runs, results, verdicts, periods, board, baskets, basket outcomes, ipo);
  * `imrl alpha`;
  * an Opportunity research panel in the dashboard's Research tab: dropdowns for universe, horizon,
    verdict and signal; cumulative net chart; quintile bars; board; IPO cohorts; baskets.
* **Data reused:**
  * 3.2 M stock returns (corporate-action safe via NSE's published previous close);
  * 20 sector indices since 2015;
  * stock futures since Jul 2024;
  * ipo_listings.

  No new dependency or source.
* **Costs:** statutory rates checked against broker and NSE summaries on 2026-11-14; brokerage and spread
  are assumptions in the config.
* **Process notes:**
  * run 1 rows deleted (DSR scale bug), report kept;
  * candidate tier added post hoc and logged in research_log.md;
  * fut_carry registered before evaluation.
* **Tests:** `tests/test_alpha.py` (9). They cover:
  * fees by hand, turnover, PSR, E[max SR] and DSR;
  * signals by hand and point in time (appending future rows changes nothing);
  * the entry-day return excluded from outcomes;
  * eligibility filters and verdict rules;
  * basket lock, idempotency, entry after creation, scoring, tamper detection;
  * IPO buckets fixed in-sample.

  **114 tests pass** with warnings as errors.
* **Runtime:** `imrl alpha` takes about 75 s (38 tests, 2,996 stocks x 1,239 sessions).

## 2026-11-12 (late): research console in the dashboard

* `python/imrl/console.py`: Indicators and Research tabs added to `storage/reports/dashboard.html` (still one
  offline file, ~11.7 MB). All statistics are computed in Python and embedded; the page JavaScript only
  filters, rebases and draws, plus close/close ratios for the period tool.
* Indicators (dropdowns: indicator, instrument, underlying, range): price with SMA50/200, drawdown,
  rv20/rv60/EWMA, relative strength vs Nifty 50, rolling correlation vs Nifty 50 (60/250), point-in-time regime
  shading, NSE main-board breadth, Nifty/Bank Nifty PCR and basis (slim store). Each has a caption with
  method, window and sample count.
* Research: period analysis (any start/end; defaults to the current week), Phase 4 pattern browser
  (family/verdict filters, effect with robust CI, by-year bars, full card), sector-rotation heatmap, sector
  correlation matrix (60/250), event browser (session/category/source/tone) with same-session moves, and
  graph findings by kind.
* Checked in the browser pane: every indicator renders. Page values match the tables (Nifty 50 rv20 0.1483,
  drawdown −3.91%, SMA200 23,990.97), and the period tool reproduces the week review (+1.25%, VIX 18.43 → 16.62).
* Fixed while testing:
  * the event browser opened on the next (unpriced) session;
  * escaping only `</` in the embedded JSON left `<script>` text in the page. Now every `<` is `<`.
* `tests/test_console.py` (4 tests); **105 tests pass**.

## 2026-11-12 (night): Phase 5 news, events and relationship graph

* **Decisions (user):**
  * sources: official feeds plus publisher RSS (headline and summary only);
  * interpretation: local FinBERT plus Claude as validator through a scheduled task, no paid API.
* **Rust fetcher:** `snapshot` mode and source `group`s (news: 7 feeds; reference: Nifty 50/500
  constituents). 10 Rust tests pass.
* **Sources probed and registered:**
  * blocked/stale: RBI (still 418), Moneycontrol (feed stale since 2024);
  * to investigate: PIB (feeds returned Hindi titles without dates);
  * skipped: BSE (no robots.txt, JSON endpoints only).
* **Migrations v8–v11:** news_items, events, event_entities, event_reviews, graph_nodes/edges,
  index_constituents, review_queue, graph_findings.
* **Commands:** `imrl news`, `imrl review-export`, `imrl review-import --file`, `imrl models`.
  `scripts/daily_news.ps1` runs the whole cycle.
* **Dependencies:**
  * networkx (core);
  * optional `nlp` extra: torch (CPU index) and transformers. About 1 GB installed, plus the FinBERT
    model at 418 MB under storage/models/; I removed a duplicate .bin weights file.
  * `[tool.uv] exclude-newer = 2026-10-29` so only releases at least 2 weeks old resolve; this rolled
    back 3 packages, including a regex release from 3 days before.
* **Extractor:** v1 then v2 after the first review (see research_log.md). One development run of v1 was
  discarded before any review, after NSE link prefixes proved unreliable as symbols (uploader names,
  XBRL paths) and Mint's auto-generated price pages were found.
* **Scheduled task:** creating it was blocked by the permission classifier; the exact task is in
  `scripts/scheduled_task_news_review.md` for the user to create or approve.
* **Bugs caught by tests:**
  * with no events, association created column-less placeholder tables, which broke the graph step;
  * an unclosed file handle in review import.
* **Tests:** `tests/test_events.py` (12 tests). **101 tests pass** with warnings as errors.
* **Runtime:**
  * `imrl news` takes ~4 s with no new items;
  * a full re-extraction of 2,173 items takes ~80 s, mostly FinBERT load and scoring at 13 ms/item.
* **Known gaps:**
  * short company names missed (v3 candidate);
  * holiday calendar unpopulated (session mapping uses weekdays);
  * association statistics need weeks of history;
  * the scheduled task still needs creating.

## 2026-11-12 (evening): Phase 4 pattern research engine

* New package `python/imrl/patterns/`:
  * `stats.py`: OLS with Newey-West or cluster-robust (CR1) errors, block bootstrap, BH q-values.
    numpy/scipy only: no statsmodels, no pandas.
  * `engine.py`: registry with spec hashes; leakage-free split; verdicts.
  * `families.py`: 8 families, 45 testable hypotheses + 6 registered as data-unavailable.
  * `report.py`: per-hypothesis cards carrying the 7 required fields.
* Migration v7 (pattern_hypotheses, pattern_runs, pattern_results, pattern_verdicts);
  `config/patterns.yaml`; `imrl patterns` (~11 s after `imrl analytics`).
* First recorded run 67693959: 1 validated (the volatility-clustering positive control), 2 failed
  out of sample, 35 not significant, 7 insufficient data, 6 data not loaded. Findings are in
  research_log.md.
* Issues met: the report first used DuckDB's pandas export (pandas isn't installed), so it was
  rewritten with plain rows. A cp1252 default encoding silently skipped one scripted edit
  containing an en-dash (files were unharmed). The by-year consistency column was empty for
  monthly-horizon tests (too few independent months per year), so it now uses a descriptive floor
  that doesn't affect verdicts.
* Tests: `tests/test_patterns.py`, 13 tests:
  * Newey-West vs hand computation, HC/CR1 identity, HAC widening on overlapping sums;
  * BH vs scipy, bootstrap reproducibility and coverage;
  * split leakage, verdicts on planted effects, BH within family, refusal of a changed definition;
  * report fields, forward/weekly helpers.

  **89 tests pass** with warnings as errors.
* Next smallest useful tasks: load the data that blocks the macro hypotheses (USD/INR, yields,
  FPI flows; each needs a source decision), or start Phase 5 (news and events).

## 2026-11-12 (later): Phase 3 complete

* Added NIFTY50/NIFTY100 Equal Weight and CPSE indices (37 configured; index files reloaded) and
  `config/etf_benchmarks.yaml` (12 ETFs → benchmark, 4 asset classes).
* New derived tables: returns_periodic, perf_windows, sector_rotation, concentration, corr_rolling,
  corr_latest, regime_daily, volume_anomalies, etf_tracking, ipo_listings, deriv_index_daily,
  deriv_stock_latest. `imrl analytics` runs 14 steps in ~39 s and writes a 13-section report
  (`storage/reports/analytics/analytics_2026-11-11.md`).
* Fixes from reviewing real output: correlations rewritten from Python executemany (499 s) to SQL
  window functions (0.2 s; max difference vs numpy 8.9e-16). Listings excluded rights entitlements
  (`-RE` symbols) and were renamed "new NSE listings" (BSE-only companies can't be separated without
  BSE data). SME post-listing returns were all n=0 because SME stocks switch series ST→SM after
  listing; returns are now ISIN-level across series (SME 1m n = 482, main board 845).
  The negative Nifty futures basis on 11 Nov was checked against the raw settle price: genuine.
* Regime docstring said ~470 warm-up sessions; the real figure is 270 (20 + 250). Corrected.
* Tests: `tests/test_market_phase3.py` (window coverage rule, rolling corr, SQL corr vs numpy, regime
  look-ahead invariance, trend strength, volume z-score, listing returns across a series switch,
  PCR/basis, concentration). Updated stale index counts (34 → 37) and an unclosed file in the
  dashboard test. **76 tests pass** with warnings as errors.
* Latest state (data to 2026-11-11, descriptive): Nifty 50 regime `up_volatile` since 5 Nov;
  cap-weight leading equal-weight over 1m/3m but trailing over 1y–5y.

## 2026-11-12: catch-up, Muhurat scored, Phase 3 started

* The previous session's Muhurat fetch job never ran (the session ended first). Today: fetched 8
  (Muhurat), 9 and 11 Nov for indices, equities and F&O. 10 Nov was a holiday (404 on all sources);
  12 Nov not yet published at 17:00 IST, picked up by the next run. Loaded with 0 rejections.
* **Muhurat forecasts scored:** 3/5 directions, mean Brier 0.219, 4/4 ranges held (research_log.md).
* **Phase 3 started** (user decision; open Phase 2 items: AMFI NAVs, delivery, factors, US yields,
  corporate-action table, holiday calendar). `imrl analytics` builds returns_daily (3.23 M returns),
  stats_stylized, snapshot_indices and breadth_daily, then writes the baseline report. 5.6 s end to end.
  13,964 corporate-action candidates come for free from published-vs-stored previous close.
* Fixed after reviewing the first report: the overnight-rate index was excluded and VIX removed from
  the stylized counts; the snapshot uses the latest unbroken run (stray early NSE bars were
  distorting history starts). New dependency: scipy (chi-square p-values). **67 tests pass.**

## 2026-11-08 (14:00–14:45 IST): F&O loaded, 11-year index history, special sessions

* **F&O (slim) loaded:** 1,040,406 contract-days, 583 days (Jul 2024 → Nov 2026), 0 files rejected.
  81 option rows with a zero settlement were quarantined. That rule is too strict for options (a zero
  settlement on a near-worthless option is plausible) and needs relaxing in the next F&O loader version.
* **Index history from Nov 2015:** 1,471 more files (88 holiday 404s, 0 failures), 40,863 rows. The
  main indices now have 11 years (2,716 bars, 0 gaps). Four later-launched indices appear once in
  NSE's 7 Jul 2016 file (122 rows instead of ~100) and then not until launch; the coverage table
  reports that as gaps.
* **Special sessions:** `market_holidays.yaml` now lists evidence-backed special sessions (weekend
  Muhurat 2016/2019/2020/2023 and 2026 per NSE circular). The weekend check skips only those, which
  cleared 121 false positives. Remaining flags (8,760) are return outliers: unadjusted equity
  corporate actions plus genuine market events (Mar 2020, 4 Jun 2024, VIX spikes).
* Dashboard cards fixed (all instruments vs explorer; F&O count). 61 tests pass.

## 2026-11-08 (afternoon): equities, ETFs, bonds loaded; Muhurat pre-registration; forecasts store

**Done**
* Equity bhavcopy backfill: 1,234 files (UDiFF 579 + legacy 657, incl. the shared 5 Jul 2024), 70 holiday 404s, 0 failures, 160 MB.
* Loader `imrl.loaders.nse_cm` (both formats), schema v5 `cm_bar_extras`. Identity is
  `NSE:<series>:<ISIN>`. Classes: equity (EQ/BE/BZ, SME SM/ST/SZ), ETF (INF), SGB, G-sec, T-bill,
  SDL, REIT/InvIT. Corporate debt and partly-paid are skipped and counted. Bad rows are quarantined
  (not the whole day); file-level errors reject the file.
* **Loaded 3,222,884 bars in 6 min 44 s, 0 quarantined, 0 rejected.** Instruments: 6,055 equity
  listings (including delisted ones, so no survivorship bias), 462 ETFs, 67 SGBs, 149 G-secs,
  665 T-bills, 803 SDLs, 26 REITs/InvITs.
* **Cross-format check, 5 Jul 2024:** all 2,625 securities present in both formats are identical
  (OHLC, volume, turnover).
* 8,582 equity return flags are expected: unadjusted splits and bonuses, plus genuine small-cap
  moves. They clear once corporate actions are handled (backlog #3).
* Database size: 851 MB after load, of which 35% was free blocks. New `imrl compact` (copy, verify
  every table's row count, swap, keep .bak) brought it to **536 MB**. My earlier estimate counted
  price_bars only and missed the companion extras rows (6.5 M rows in total).
* Index files for the Muhurat study (2015–2021) got loaded as isolated days and caused 162 artefact
  flags. Fix (not deletion): index backfill from Nov 2015, queued.
* Fetcher: `--allow-weekend` for special sessions (Muhurat on Sat/Sun had been missed), and
  single-write manifest appends. F&O slim backfill running.
* Forecast store (schema v4, append-only, hash and read-only JSON, refuses after lock). Muhurat
  2026 forecasts pre-registered (docs/research_log.md). 57 tests pass.

## 2026-11-08: Phase 2 completion plan, generic fetcher, dashboard

**Decision (user):** finish all of Phase 2 before Phase 3. Backlog with verified feasibility is in
docs/phase2_backlog.md.

**Done**
* Probed the remaining sources once each. Bhavcopy format switch confirmed: legacy through 5 Jul 2024,
  UDiFF from 5 Jul 2024 (both exist that day). F&O, delivery (MTO), AMFI NAV history, IIMA
  factors and US Treasury are automatable. FRED is unreachable (connection resets), not retried.
* Fetcher: `imrl-fetch daily --source <id>` replaces the index-only command. URL tokens
  {DD},{MON},{YYYY},{YYYYMMDD},{DDMMYYYY}. Each source's `valid_from`/`valid_to` window means no
  request is made for dates where its format doesn't exist. 9 Rust tests pass.
* Equity bhavcopy 5-year backfill started (background, ~62 min).
* `imrl dashboard`: a static offline HTML file (plotly.js embedded, no server or CDN) with
  market explorer (groups, rebased/level, 1M–All, zoom rebases), latest snapshot (session-to-session
  changes only), coverage heatmap, coverage, fetch outcomes, quality flags and the source registry.
  Checked visually in a browser with no console errors. New dependency: plotly (spec-approved).
  45 Python tests pass.

## 2026-11-08 (late): five-year NSE index history

**Done**
* Fetcher: circuit breaker (stop after 5 consecutive dates without a file) and newest-first
  ordering for backfills. 8 Rust tests pass.
* **Backfill, 8 Nov 2021 to 6 Nov 2026:** 1,305 weekday requests at ≥ 3 s spacing (about 65 min).
  1,229 files archived (18 MB), 70 weekdays with no file (404, consistent with NSE holidays at
  about 14 a year), 0 failures, breaker never tripped.
* **Loaded:** 1,235 sessions, **41,327 bars**, 0 errors. 33 of 34 instruments have the complete
  5-year history (1,235 bars, 0 gaps). Nifty IPO: one stray bar on 12 Apr 2023, then continuous
  from 18 Jul 2024. NSE's file only lists it from then, so its usable history is about 2.3 years.
* **Source anomaly found by the gate:** NSE's files for 6, 10 and 11 Apr 2023 write the date
  month-first (`04-06-2023`). Loader v2 accepts that only when the month-first reading equals
  the requested date, and logs a `source_date_format` warning. The v2 reload inserted the 99
  recovered rows and verified 41,228 existing rows identical.
* **Bug in my validation, fixed:** the return-outlier test compared each bar with the previous
  *stored* bar, so Nifty IPO's 15-month gap looked like a +57% "daily" move. It now only compares
  consecutive sessions, and `imrl validate` re-syncs `quality_status` (metadata only). Remaining
  flags: 28 India VIX days, plus PSU Bank and PSE on 4 Jun 2024.
* `imrl coverage` command. **44 Python tests pass.**

**Open methodology points**
* The 15% outlier threshold suits price indices, not India VIX (28 flags in 5 years). Proposal: a
  per-asset-class threshold for volatility indices, not yet applied.
* 70 weekday 404s are *evidence* of holidays. The official holiday calendar is still unpopulated.

## 2026-11-08 (night): first loader. Real data in price_bars

**Decision**: CSV parsing lives in Python/DuckDB (user-approved); Rust fetches and archives only.

**Done**
* Schema v3: `file_loads` ledger, one row per (raw file, loader version).
* `imrl.loaders.nse_index_close` and the `imrl load` command. The flow per file: check source
  columns, parse with DuckDB, check the file's date against the requested date, map names through
  the instrument master, validate (including the day-over-day return against the previous stored
  bar), refuse conflicting revisions, then insert in one transaction. **Any error rejects the
  whole file.** Warnings load the rows with `quality_status='flagged'`. Turnover is converted from
  Rs crore to rupees, and NSE's '-' becomes NULL (never 0).
* Six loader tests, one per failure mode. **38 Python tests pass.**
* **Real load:** 5 files (2–6 Nov 2026), 170 rows, 0 issues, all validated. Nifty 50, India VIX and
  the 10y G-Sec index cross-checked against the raw CSVs, and all match. Re-run: nothing pending.
  Load time 0.8 s.
* Correction: NSE's file has **167** index rows, not 168 (the earlier count included the header).
  Fixed in docs.

**Next smallest task**: incremental backfill of NSE index history (≈ 250 requests per year at a
3 s spacing, about 13 minutes per year), then the Phase 3 stylized-facts baseline.

## 2026-11-08 (evening): fetcher unblocked, first real data archived

**Done**
* Installed WinLibs MinGW-w64 (GCC 16.2.0, binutils 2.47; 264 MB download, 924 MB unpacked).
  SHA-256 matched the winget manifest. It's project-scoped via `scripts/build_fetcher.ps1`; the
  global PATH is unchanged.
* `imrl-fetch` compiles. **7/7 Rust unit tests pass.** Fixes on the first real compile: chrono's
  `serde` feature, and an INFO level filter on both log layers (the HTTP stack's TRACE output was
  flooding the console and log file).
* **First real fetch.** NSE index closes for 2–6 Nov 2026: 5 requests, all HTTP 200, all
  archived read-only. The backfill of 4 dates took 9.1 s (≥ 3 s spacing respected). A re-run made
  no request. A future date was refused before any network call.
* `imrl register-raw` imported all 5 files (re-hash OK); a second run imported nothing. Rust's
  file id equals Python's sha256 and equals the earlier manual probe of the same file.
* Python tests: 32 pass.

**Resources**: fetcher 0.9 s for one file, peak ≈ 13 MB, binary 7.1 MB. A release build
from scratch takes about 80 s, incremental about 3 s.

**Next smallest task**: loader from the archived NSE index CSVs into `price_bars` (validation-gated,
idempotent). Needs the parsing-location decision (architecture.md §4, item 2).

## 2026-11-08 (later): Rust toolchain and fetcher

**Done**
* Installed Rust 1.99.1, GNU toolchain, minimal profile (1.0 GB; user PATH gains
  `%USERPROFILE%\.cargo\bin`). The installer was unsigned, so its SHA-256 was checked against the
  checksum published on static.rust-lang.org (match). Hello-world compiles and links.
* `rust/ingestion` = `imrl-fetch`. It reads the same config/*.yaml and refuses sources whose status
  isn't `automatable`. It never requests weekends or listed holidays, and keeps a ≥ 3 s gap
  between requests. It retries only network errors and 5xx, and treats 404 as `not_published`.
  It rejects HTML or unexpected headers, archives content-addressed read-only files with the same
  layout as Python, and appends a JSON-line manifest. It is incremental: an archived date makes
  no request.
* Python: ordered schema migrations (v1 → v2 adds `fetch_events`). `imrl register-raw` imports
  the manifest into fetch_events, raw_files and source_checks, re-hashes every archived file
  first, and records a `raw_integrity` error instead of importing a mismatched file. Commands
  refuse to run on an outdated schema. Real database migrated to v2.
* Tests: **32 Python tests pass**.

**Blocked**
* `imrl-fetch` does **not compile**. The toolchain's bundled `dlltool` can't find the GNU
  assembler (`as.exe`) that current `windows-sys` builds need (details and options:
  architecture.md §4). The 6 Rust unit tests are written but have never run. No real file has
  been fetched by the new code.

## 2026-11-08: Phase 1 foundation

**Done**
* Environment assessed (docs/architecture.md §1). Rust is not installed; Python via uv (3.12.10).
* Data sources probed once each. NSE index closes, NSE and BSE bhavcopy and AMFI NAVs are
  automatable. RBI blocks scripts (HTTP 418). FBIL uses reCAPTCHA. Five sources still to
  investigate (docs/data_sources.md).
* Python package `imrl`: DuckDB schema v1 (provenance on every row, point-in-time macro table),
  immutable content-addressed raw archive, source registry and instrument master (34 NSE
  indices, names verified against NSE's own file), SQL validation suite, freshness report, job
  runner (locks, ledger, duplicate-run skip, crash recovery), JSON-line logs, CLI.
* Verified Black-Litterman module brought in from earlier research, with tests.
* Tests: **30 passed**. They include an end-to-end check that archives a real NSE file
  (06-11-2026), maps all 34 instruments and validates clean.

**Resource use** (measured inside the interpreter)
| command | work time | peak working set |
|---|---|---|
| status | 0.07 s | 69 MB |
| validate | 0.09 s | 70 MB |
| export-parquet | 0.06 s | 66 MB |
Interpreter startup adds about 0.5 s. Database file: 2.3 MB (empty). Measuring from outside the
process reports about 11 MB, because `.venv\Scripts\python.exe` is uv's launcher process, not
the interpreter.

**Bugs found and fixed during testing**
* `init` opened its run-ledger entry before the schema existed (order fixed: migrate first).
* DuckDB 2.0 `printf('%s', double)` is rejected, so validation messages now use casts.

**Not done / known gaps**
* No production loaders yet. The real-file test uses test-local SQL, on purpose.
* Market holiday calendar not populated. Freshness counts weekdays only and says so.
* Rust toolchain absent. Fetcher not started (decision pending: docs/architecture.md §4).
* Corporate-action adjustment not designed yet (needed before long-horizon stock returns).
* Nothing committed to git yet. The repository is initialised only.

**Next smallest useful task**
Decide on Rust (or approve Python fetching for now), then build the NSE index-close fetcher and
loader for one day, idempotent and with validation, and backfill incrementally.
