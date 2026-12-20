# Methodology

## Data provenance (Phase 1)
Every row in `price_bars` and `observations` carries: `source_id`, the instrument or series id,
`obs_date` (exchange-local date), `published_at_utc` (when known), `retrieved_at_utc`,
`frequency` (native, never resampled at storage time), `quality_status`, `raw_file_id` (sha256
of the original file in `raw_files`) and `processing_version`.

Macro series are stored **point-in-time**: the key includes `vintage` (the release date), so a
revision adds a row. Analyses must select the vintage that was known at each historical date.

## Validation rules (`imrl.validation`)
| check | severity | rule |
|---|---|---|
| schema | error | required columns present with expected types |
| duplicate_key | error | (instrument, date, source) appears more than once |
| missing_value | error | close or any provenance column is NULL |
| ohlc_inconsistent | error | close ≤ 0, high < low, or open/close outside [low, high] |
| future_date | error | obs_date after today (IST) |
| retrieved_before_observation | error | retrieval (converted to IST) earlier than the observation date |
| unknown_instrument | error | id not in the instrument master |
| weekend_date | warning | a daily exchange bar dated Saturday or Sunday |
| return_outlier | warning | abs(daily log return) above `outlier_abs_log_return` (0.15). Flagged for review; it may be a real move or a corporate action |

Issues go to `quality_issues`. Prices are never modified by validation. `imrl validate` re-syncs
the `quality_status` metadata column with the current checks.

**Returns are computed only between consecutive sessions.** A session is a date on which the
source published bars. Comparing an instrument's bar with its previous *stored* bar across a gap
(an instrument absent from NSE's file for months) produces fake one-day moves. Phase 3 return
calculations must follow the same rule.

**Source date quirk.** A few NSE index files write the date month-first. The loader accepts that
reading only when it equals the date that was requested, and records a `source_date_format`
warning. Otherwise the file is rejected.

## Freshness
Lag is counted in business days: weekdays minus `config/market_holidays.yaml`. The holiday
calendar is **not yet populated**, so reports state `calendar: weekdays_only`, and a holiday can
make an instrument look one day staler than it is. Status is `fresh`, `stale` (lag above
`stale_after_business_days`) or `unavailable` (no data). Nothing is forward-filled.

## Phase 3 analytics (`imrl analytics`): returns, stylized facts, snapshot, breadth, performance, correlations, regimes, listings, derivatives
All outputs are derived tables rebuilt from `price_bars` on every run (`returns_daily`,
`stats_stylized`, `snapshot_indices`, `breadth_daily`), plus a Markdown report in `storage/reports/analytics/`.

* **Returns (`returns-v2`):** consecutive sessions of the same source only. Bhavcopy securities use
  NSE's *published* previous close. Days where it differs from our stored close by more than 0.1% are
  marked `prev_close_adjusted`.
  * **Bonus and split ex-dates:** NSE almost never adjusts the published previous close on these days
    (checked 2026-11-17: 1 of 271 ex-dates). So on the ex-date the base is multiplied by the action's
    price factor, from `corporate_action_sightings` (NSE PR archive, Nov 2021 onward):
    * bonus a:b (a new shares for every b held) → b/(a+b);
    * face-value split or consolidation from X to Y → Y/X.

    The factor is stored in `ca_factor`. It is not applied when the published previous close already
    reflects it (within 2%), or when the sightings for that day disagree on the ratio.
  * **Flagged returns:** a return stays `flagged` if, after adjustment, it is still a > 35% log move
    within a day of a bonus/split sighting (an unparsed ratio or a shifted ex-date), or a > 60% log move
    anywhere.
  * **Limitation:** ex-dates before Nov 2021 have no sightings, so they are not adjusted. The large
    ones are caught by the 60% rule; smaller bonuses before then are not.
  * **Breadth and new-listing returns** use the same adjusted base on ex-dates.
* **Stylized facts** (Cont 2001) for equity and G-Sec indices, windows 1y/3y/5y/10y/full with
  minimum samples (200/600/1000/2000/250): annualised mean and volatility (×252, √252), skew and excess
  kurtosis (bias-corrected), Jarque-Bera, ACF lag 1 of r, ACF lags 1 and 20 of |r|, Ljung-Box Q(10)
  on r and r², leverage corr(r_t, |r_t+1|), and monthly excess kurtosis. India VIX is shown for
  reference, not counted; the overnight-rate index is excluded (not a risk asset).
* **Snapshot:** calendar-window trailing returns, rv20/rv60, EWMA volatility (λ = 0.94, seeded with
  the first 20 squared returns), drawdowns on closing levels, 50/200-session averages, and 1-year
  performance relative to Nifty 50. Computed on the latest unbroken run of data only, so stray early
  appearances in NSE files are excluded.
* **Breadth (`breadth-v2`):** NSE main board (series EQ, ISIN INE*), advance/decline against the
  published previous close, or the bonus/split-adjusted base on ex-dates (see Returns). UDiFF is used
  where both formats exist.

* **Windowed returns** (`market.common.window_return`): compound of daily log returns over sessions in
  (start, end] of a calendar window (1w 7d, 1m 30d, 3m 91d, 6m 182d, 1y 365d, 3y 1095d, 5y 1826d, ytd).
  Shown only if ≥ 95% of calendar sessions have a return **and** the last session is present;
  otherwise blank. Every row stores n_sessions and coverage.
* **Periodic returns** (`returns_periodic`, performance-v1): weekly/monthly `exp(Σ log r) − 1` with n_days.
* **Sector rotation:** at each of the last 13 month-ends, 3-month return of each sector/thematic index
  relative to Nifty 50, `(1+r)/(1+r_bench) − 1`, ranked (1 = strongest); 1-month return for dispersion.
* **Concentration:** cap-weighted vs equal-weighted twin (Nifty 100, Nifty 50), `(1+r_cap)/(1+r_ew) − 1`.
  Positive = gains concentrated in the largest stocks.
* **Correlations** (correlations-v1): Pearson on daily log returns over the last 60 and 250 *common*
  sessions (SQL `corr() OVER ROWS n−1 PRECEDING`; a window is kept only when it holds exactly n
  pairs). Each index vs Nifty 50; equity–bond, equity–gold, bond–gold. "Extreme" = current value in the
  top/bottom 5% of its own last 750 daily values. A changed relationship is an observation, not a cause.
* **Trend strength** (snapshot): 20-session slope of the 200-session average (%), 60-session
  efficiency ratio |net move| / Σ|daily moves| (1 = straight line), share of up days in 60 sessions.
* **Regimes** (regimes-v1, Nifty 50, point-in-time): trend = close vs SMA200; volatility = rv20 vs the
  median of rv20 over the *previous* 250 sessions. Four labels; the first 270 sessions are unlabelled.
  Labels use only data up to that day, which is tested (appending future data changes no past label).
* **Volume anomalies** (volume-v1): z-score of log volume vs the previous 60 sessions (≥ 40 present),
  main board, average traded value ≥ ₹5 crore over those 60 sessions; `volume_vs_typical` = volume / geometric mean of those 60 sessions.
* **ETF tracking** (etf-tracking-v1): ETF market-price window return minus benchmark price-index return;
  tracking error = annualised std of daily differences over the last 250 common sessions (≥ 200).
  Biased upward by the index dividend yield (price vs total return) and includes premium/discount to NAV.
* **New NSE listings** (listings-v2): first appearance of an INE ISIN (EQ/BE/BZ/SM/ST/SZ) after a
  15-session buffer, with a never-seen symbol and no '-' suffix (excludes rights entitlements).
  Post-listing returns are ISIN-level, so they span series changes (SME ST→SM, BE→EQ): close vs NSE's
  published previous close, counted only when the ISIN also traded in the preceding session, and a
  horizon (5/21/63 sessions from the day-1 close) only when every session has a return. Benchmark
  Nifty 500 over the same sessions. Superset of IPOs (includes BSE-only companies and BSE SME
  migrations listing on NSE); no issue price, so no listing gain vs offer.
* **Derivatives** (derivatives-v1, research only): PCR = put OI / call OI for the nearest expiry and for
  the 3 stored expiries. The slim store holds strikes within ±10% of spot only, so this is **not
  full-chain PCR**. Basis = near-month future settle / underlying − 1, annualised × 365 / days to expiry.
  Stock futures classed by sign of OI change × price change (descriptive, not a signal).

## Phase 4 pattern research (`imrl patterns`, patterns-v1)
Runs after `imrl analytics`. Code: `python/imrl/patterns/` (stats, engine, families, report).
Settings: `config/patterns.yaml` (split dates fixed 2026-11-12, before any test was run).

* **Registry.** Each hypothesis has an id, family, title, exact definition, effect, limitations and
  alternative explanations (`pattern_hypotheses`). The spec is hashed; a changed definition under
  the same id is refused, so it needs a new id. Runs, results and verdicts are append-only.
  (The registry was cleared once on 2026-11-12, after one development run, before the first
  recorded run; only titles and report formatting changed, no test rule.)
* **Split.** In-sample = observations whose outcome is fully known on or before `split_date`
  (2022-12-31). Out-of-sample = observations made after it. Forward windows that straddle the split
  are dropped, so nothing leaks across. Series that start in Nov 2021 (gold ETF, listings) use
  `short_split_date` (2024-06-30).
* **Estimation.** OLS `y = a + b d (+ controls)`. Overlapping h-session forward returns use
  Newey-West HAC errors with h lags (Bartlett kernel). Non-overlapping data uses the
  floor(4(n/100)^(2/9)) rule. Listings use cluster-robust errors (CR1) by listing month. p-values use
  t with n−k (or G−1) df. A 95% moving-block bootstrap (block ≥ h, 2,000 resamples, fixed seed;
  clusters resampled for listings) is reported alongside.
* **Multiple testing.** Benjamini-Hochberg q-values within each family, in-sample.
* **Minimum data.** Each group needs ≥ 10 independent observations (count ÷ horizon, or distinct
  months for listings) in both samples. A regression or mean test needs ≥ 30.
* **Verdicts.** `validated_oos`: in-sample q < 0.05, then out-of-sample same sign with one-sided
  p < 0.05. `weakened_oos`: same sign, p ≥ 0.05. `failed_oos`: sign reversed. Otherwise
  `not_significant`, `insufficient_data` or `data_unavailable`. A by-calendar-year sign count is
  shown as a descriptive stability check (looser floor: 2 independent observations per group). It
  does not affect the verdict.
* **Families (v1):** regime → next-month return (4) and realised volatility (positive control);
  high India VIX (≥ 80th percentile of the previous 250 closes) → next-month return and volatility;
  20 sector/thematic relative returns after volatile vs calm regimes; sector momentum (3m, 12-1m,
  top-3 minus bottom-3, monthly); weekday and turn-of-month effects; weekly bank/realty returns on
  10-year G-Sec index returns controlling for Nifty 50; gold ETF in equity-down weeks and 10%+
  drawdowns; listing first-month excess return by trend and volatility regime at listing.

## Phase 5 news, events and relationship graph (`imrl news`, extractor v2, assoc-v1, graph-v1)
Code: `python/imrl/events/`, loaders `news_rss`, `nse_constituents`. Rules: `config/events.yaml`;
hypothesised channels: `config/graph.yaml`. Daily cycle: `scripts/daily_news.ps1`.

* **Collection.** `imrl-fetch snapshot --group news` stores each feed's bytes once (identical content
  is a duplicate). Only headline, publisher summary (<= 1,000 chars), link and timestamps are kept;
  article pages are never fetched. Feeds have no history, so the record starts at the first snapshot
  (2026-11-12). NSE's announcements feed holds about 20 hours, so it must be fetched at least twice a day.
* **Classification (deterministic).** NSE filings by their SUBJECT (43 rules, 15 marked routine:
  NAV declarations, statutory notices, trading-window filings and the like). SEBI and publisher items by
  whole-word keyword scores (title x2 + summary). Publisher auto-generated price pages are routine.
* **Entities.** NSE filings: exact company-name match against NSE's constituent lists, then names learned
  from filing links that carry a valid symbol, then the link symbol. Publishers: whole-word company
  names (Nifty 500 names and aliases), sector and macro keywords. Known gap: registered names with "Co."
  ("Tata Power Co.") miss headline usage ("Tata Power").
* **Tone (local FinBERT, ProsusAI/finbert@0bc2ac10).** Scored on "title. summary" for non-routine items.
  `direction` is the tone of the text for the named entities, not a forecast. Official filings use a
  filing-type prior (order win, buyback, dividend positive; delay or default negative), otherwise FinBERT
  only if positive or negative with p >= 0.60, otherwise `unclear`. (v1 mapped FinBERT 'neutral' on
  boilerplate filings to a neutral impact; review showed this was wrong.)
* **Confidence vs reliability.** `source_reliability` (official | secondary) belongs to the source;
  `interpretation_confidence` (low | medium | high) belongs to the interpretation; both are stored.
* **Session mapping.** Published before 15:30 IST on a session day: that session; otherwise the next
  weekday not in the holiday list (holiday list still unpopulated).
* **Review (Claude, local).** `imrl review-export` makes a batch ordered by materiality; a Claude Code
  scheduled task (`scripts/scheduled_task_news_review.md`) judges each item from its headline and summary only;
  `imrl review-import` validates it strictly and appends `event_reviews`. Events are never changed; a
  systematic disagreement leads to a new extractor version.
* **Event-market co-occurrence.** Significant move: index |r| >= 2σ; main-board stock |r| >= max(5%, 3σ)
  with turnover >= ₹5 crore (σ from the previous 60 sessions). A link means the event named the
  instrument (or its sector) in the same session. It is not causal, and tone vs move sign is only reported.
* **Graph.** NetworkX snapshot per session in `graph_nodes`/`graph_edges` (+ GraphML). Each edge's basis
  is observed (correlations with window and n, event associations), structural (index membership, NSE
  industry, ETF underlying) or hypothesised (config/graph.yaml). Findings: strong (250d corr >= 0.80),
  changing (60d corr moved >= 0.25 in 20 sessions, or 3-year extreme), breakdown (60d <= 250d − 0.30),
  clusters (greedy modularity on 250d corr >= 0.5), cross-cluster (60d >= 0.70), worth investigating.

## Phase 6 opportunity research (`imrl alpha`, alpha-v1)
Code: `python/imrl/alpha/`. Pre-registration: `config/alpha.yaml` (2026-11-14). Report: `storage/reports/alpha/`.

* **Question.** Which groups of instruments did better than their universe, in a period the rule was not
  fitted to, **after realistic trading costs**? Results describe baskets, not single names.
* **Universes.**
  * stocks: NSE main board, series EQ, median traded value >= Rs 10 crore over 60 sessions, >= 55 sessions
    traded, price >= Rs 20, trades on the entry session;
  * fno: the same, restricted to names with a single-stock future (Jul 2024 onwards);
  * sectors: 20 NSE sector/thematic price indices, investable through index funds/ETFs.
* **Signals.** 11 literature signals, each stated with its source and expected sign: momentum 12-1 and
  6-1, 1-week and 1-month reversal, low volatility, low beta, 52-week high, MAX, volume shock, Amihud
  illiquidity, traded-value size proxy. `fut_carry` (minus the annualised basis of the nearest stock
  future) was registered after the first run but before it was evaluated. A changed definition needs a
  new id (spec hash).
* **Timing.** Signal at close t from data up to t; position at close t+1; outcome = sessions (t+1, t+1+h],
  h = 5 (weekly) or 21 (monthly), non-overlapping. This is tested: the entry-day return never counts.
* **Evaluation per period.**
  * Spearman rank IC;
  * equal-weight quintile returns minus the equal-weight universe;
  * one-way turnover of the top and bottom quintiles.
* **Costs** (`alpha/costs.py`; rates checked 2026-11-14). Per side:
  * delivery STT 0.1%;
  * stamp duty 0.015% (buy only);
  * NSE transaction charge 0.00325%;
  * SEBI fee 0.0001%;
  * brokerage 0.03% (assumed);
  * GST 18% on brokerage and charges;
  * half spread 5 bps (assumed; no quotes loaded);
  * square-root impact 0.5 x daily vol x sqrt(Rs 5 lakh / median traded value).

  Sector baskets: 0.2% round trip. Cost per rebalance = turnover x round trip.
* **Long leg.** Top or bottom quintile, chosen by the sign of the in-sample IC, then fixed. Long only.
* **Split.**
  * Stocks: 2024-06-30. In-sample is only 18 monthly / 79 weekly periods after the 12-month warm-up.
  * fno: 2025-06-30.
  * Sectors: 2022-12-31.
  * In-sample = outcome known by the split date; out-of-sample = signal after it.
* **Verdicts.**
  * validated / weakened / failed / not significant / insufficient data: as in Phase 4, with BH across
    all tests.
  * `candidate_oos` (post-hoc tier, added after the first run): not significant in-sample, but the same
    sign out of sample with BH q < 0.05 across all out-of-sample tests, and positive net excess.
  * Economic label: out-of-sample mean net excess and its one-sided p.
  * Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) over all N tests. Sharpe variance is computed on
    an annual scale, so weekly and monthly tests can be compared.
* **Opportunity board.** Today's universe ranked by the mean percentile of the highest-level signals. The
  top quintile (max 30 names) is **locked** as an equal-weight basket: SHA-256 plus a read-only JSON copy.
  Entry is at the close of the first session after both the signal date and the creation date (IST).
  After h sessions it is scored against the universe and Nifty 500, net of turnover cost.
* **New listings** (`alpha/ipo.py`).
  * Entry at the listing-day close.
  * 1m/3m excess vs Nifty 500.
  * Listing-day close vs open, in terciles fixed on in-sample listings.
  * Errors clustered by listing month.
  * Net = minus one round trip of fees and spread.

### Market cap, dividends and total returns (alpha-v2, loader nse_pr v3)
* **Source.** NSE's daily PR archive `PRddmmyy.zip` (`nse_pr_archive`), 1,239 files, Nov 2021 to Nov 2026.
* **Market cap.**
  * `mcapddmmyyyy.csv` gives issue size and market cap per security, daily from 2024-02-01.
  * The panel uses NSE's figure on file dates; between files, the last value moved by the stock's own price
    return.
  * Before a stock's first file, the value is **back-cast** with its own split-adjusted price returns,
    assuming constant shares. Issuance and buybacks before Feb 2024 are missed, and stocks delisted before
    then have no market cap.
* **Corporate actions.**
  * `bcddmmyyyy.csv` lists actions for about the next two weeks, so every day's sighting is kept.
  * One dividend per symbol and ex-date: the latest file that lists it wins, and distinct texts in that
    file are summed (final + special).
  * Amounts are parsed from free text: "RS 2", "RS 7.50 & 86.50", "DIV-20 SPLDIV-15", "13.5 RS PER SH".
    Ratios, percentages and dates are excluded.
  * Missing EX_DT falls back to the record date (T+1 settlement).
  * 7,895 dividends resolved. Texts with no rupee amount at all (e.g. "INTERIM DIVIDEND") are excluded.
* **Total returns.**
  * On an ex-date, r = ln(exp(r_price) + D / P_prev), with P_prev NSE's published previous close.
  * 7,288 dividends applied; 607 had no traded session on the ex-date (mostly non-main-board or pre-panel
    dates).
  * Sector indices and Nifty 500 remain **price** indices.
* **New signals** (registered before evaluation):
  * `size_mcap`: minus log market cap;
  * `div_yield_12m`: the sum over 252 sessions of D / P_prev on each ex-date, which is split-invariant.
* **Board rule** (added after run 4): a signal drives a board only if its out-of-sample mean net excess
  is positive.

## Black-Litterman (Phase 8, core verified now)
`imrl.portfolio.black_litterman` reproduces Idzorek (2004) and He & Litterman (1999). See
`docs/research/black_litterman_notes.md` for conventions (canonical Σ+M vs alternative Σ),
Ω recipes and known pitfalls.
