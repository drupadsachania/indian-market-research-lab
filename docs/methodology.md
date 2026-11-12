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

* **Returns:** consecutive sessions of the same source only. Bhavcopy securities use NSE's
  *published* previous close (adjusted on split/bonus ex-dates). Days where it differs from our stored
  close by more than 0.1% are marked `prev_close_adjusted` (corporate-action candidates).
* **Stylized facts** (Cont 2001) for equity and G-Sec indices, windows 1y/3y/5y/10y/full with
  minimum samples (200/600/1000/2000/250): annualised mean and volatility (×252, √252), skew and excess
  kurtosis (bias-corrected), Jarque-Bera, ACF lag 1 of r, ACF lags 1 and 20 of |r|, Ljung-Box Q(10)
  on r and r², leverage corr(r_t, |r_t+1|), and monthly excess kurtosis. India VIX is shown for
  reference, not counted; the overnight-rate index is excluded (not a risk asset).
* **Snapshot:** calendar-window trailing returns, rv20/rv60, EWMA volatility (λ = 0.94, seeded with
  the first 20 squared returns), drawdowns on closing levels, 50/200-session averages, and 1-year
  performance relative to Nifty 50. Computed on the latest unbroken run of data only, so stray early
  appearances in NSE files are excluded.
* **Breadth:** NSE main board (series EQ, ISIN INE*), advance/decline against the published previous
  close. UDiFF is used where both formats exist.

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

## Black-Litterman (Phase 8, core verified now)
`imrl.portfolio.black_litterman` reproduces Idzorek (2004) and He & Litterman (1999). See
`docs/research/black_litterman_notes.md` for conventions (canonical Σ+M vs alternative Σ),
Ω recipes and known pitfalls.
