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

## Phase 3 baseline analytics (`imrl analytics`, methods returns-v1 / stylized-v1 / snapshot-v1 / breadth-v1)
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

## Black-Litterman (Phase 8, core verified now)
`imrl.portfolio.black_litterman` reproduces Idzorek (2004) and He & Litterman (1999). See
`docs/research/black_litterman_notes.md` for conventions (canonical Σ+M vs alternative Σ),
Ω recipes and known pitfalls.
