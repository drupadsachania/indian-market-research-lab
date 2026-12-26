# Roughness Forecaster v1: Engineering & Validation Spec

* Status: **v1.1, draft for owner approval.** v1.1 answers an outside review of v1.0; each decision is in §11. Nothing in §6 may be run until the owner approves this file and it is
  hash-locked (§6.1).
* Owner of targets, inputs, windows and gates: Claude (Opus 5.6). Implementer: to be assigned.
* Written 2026-12-26 from `storage/imrl.duckdb` and the raw NSE archives, both read-only. Numbers marked *(measured)*
  were measured for this spec or in the 26 Dec analysis. The implementer re-derives each one and stops on a mismatch
  above 2%.
* While writing v1.0 and v1.1, no price range, return or other outcome for 2015-2021 stocks was computed, and none was joined
  to filings. The v1.1 checks used stock-days already seen on 26 Dec, and results meetings only for sessions 12 Nov - 4 Dec 2026,
  which every test excludes. Only counts, file times and dates were read.

**What it does.** Every evening, for each liquid NSE stock, it forecasts how rough the next session will be: the size of
the high-low range, how that compares with the stock's normal, and the chance of a range at least twice normal.

**What it does not do.** It says nothing about direction. In the 26 Dec test, the tenth of stock-days forecast to be
roughest closed up 48.3% of the time, against 47.2% of all days *(measured)*. It places no orders and sizes no positions.
Using it for either is a new hypothesis with its own registration.

---

## 0. Findings that shaped the design

| # | Finding *(measured)* | Consequence |
|---|---|---|
| F1 | Jul 2024 - 11 Dec 2026, 537,596 stock-days: next-day range R² is 0.334 for HAR (3 numbers), 0.348 for a 13-input linear formula and 0.354 averaged with two neural nets. The ceiling is about 0.68, because one day's range is itself a noisy measure. | The linear formula is v1. Neural nets are a challenger only (§3.6). |
| F2 | On Nifty 50 alone, a recurrent net lost clearly to a 5-input formula (R² 0.375 against 0.545). | No index-level neural net. |
| F3 | After-hours filings, 11 Nov - 4 Dec 2026 (15 sessions with data): next-session range +44% after board outcomes, +29% after press releases, +11% after all non-routine filings, +2% (not significant) after routine ones. Simple news flags did **not** improve forecasts in the one later week. | A lead, not a result: 15 sessions, mostly results season. It needs far more history. |
| F4 | NSE's daily PR archive, already in our raw store, also holds `an` (all announcements), `bm` (board-meeting notices) and `bh` (price-band hits) on every session since 2 Nov 2015: 2,749 archives in the first inventory, 2,754 files in all. IMRL loads only `bc` (corporate actions) and `mcap` from it. | Filing history goes from weeks to 11 years. §3.3 and §3.4 become testable on history. |
| F5 | The PR file is generated **after the close**: typically 16:10-16:55 IST in every year, 99th percentile between 18:10 and 20:05 by year. In Nov-Dec 2026 it usually held 85-100% of filings stamped before 16:00 (on 14 Dec, some hours fell to 71-78%) and few of those after 17:00. Of 5,307 filings after 17:00, 93% are in the **next** session's file. | A filing in file *t* is known on the evening of *t*. A filing in file *t+1* may not be, although it may have come out that same evening. Using file *t+1* to forecast session *t+1* is **leakage** (test L3). |
| F6 | Board-meeting notices name a **future** date, with a median lead of 7-10 days (10th percentile 3-6). Liquid stocks have 8,388 results meetings scheduled for the next session in 2015-2021, and 12,708 from 1 Jan 2022 to 10 Nov 2026. | The results calendar is the main new layer. It is free of the timing problem in F5. |
| F7 | For pre-announced meetings on liquid stocks, the first outcome filing we captured came after 16:33 in 36 cases, 15:30-16:33 in 12 and in market hours in 29. | Both "meeting next session" and "meeting today" matter: most outcomes arrive after the close and hit the following session. |
| F8 | The board-meeting list is empty on **277 sessions**: 41 in 2015-2021 (mostly Feb-Apr 2018) and 236 later (22 Feb - 16 Dec 2022, 20 Sep - 12 Oct 2023, 9 - 25 Jan 2024, and single days). | An empty list means the calendar is incomplete, never "no meetings" (§2.4). |
| F9 | Announcement subjects changed over time. `order_win` averages 0 a day before 2024 and 5.7-12.6 in 2025-26. In 2015-2018 the subject is often spliced into the company name ("Tata CoOutcome of Board Meetingonsultancy"). | Filing groups are coarse (§3.4). Matching is by substring, never by position. |
| F10 | Of the 30 sessions from 12 Nov to 24 Dec 2026, our time-stamped NSE feed has no snapshot on 9 (2, 4, 8-11 and 16-18 Dec) and one before 09:15 on only 6. The 09:00 task runs only while the Claude app is open. NSE's feed holds about 20 hours of filings; BSE's holds about 30 items. | The morning layer (§3.5) cannot be tested until capture is fixed (§7). |
| F11 | Five PR files (7-11 Dec 2026) and their price files are in `raw_files` but have no `fetch_events` row. | Find files through `raw_files`, never through `fetch_events`. |
| F12 | On 12 Nov - 4 Dec 2026, liquid stocks with a results meeting **today** had a next-session range 60% above the price forecast; counting the overnight gap as well, 82% (114 rows, 5 sessions). With a meeting **next session**: 46% on both measures (129 rows, 4 sessions). | The high-low target misses part of the move after a results day. The true range is reported beside it (§5). |
| F13 | None of those 244 event rows was locked at a price band. Over all seen data 456 of 922,313 eligible rows were (0.05%), nearly all after a gap above 4%; 4.2% of such gaps lock. | Dropping locked rows costs little, but it drops extreme moves, so they are counted and reported by group. |
| F14 | Forecast errors on results rows are spread 1.25 times as wide as on ordinary rows with similar forecasts (95% interval 1.13-1.38). With the average shift included but ordinary-day spread, `p_double` said 17.8% where 23.9% happened. | Results rows get their own error pools (§4). |
| F15 | Even on ordinary rows, pools by tenth of `ŷ` over all history overstate `p_double`: observed over forecast is 0.85 in the top tenth. Pools by tenth of `ŷ` **minus the stock's normal**, over the last 250 sessions, give 0.93. | §4 uses the second kind. It was the best of 6 versions tried on seen data, so expect a little less. |
| F16 | Tried on seen data against R1, with refits every 63 sessions: log India VIX makes loss 0.23% **worse** (t 1.5), today's overnight gap 0.06% worse (t 0.9). With a single fit, Huber regression changes it by 0.04% (t 0.3). HAR is 2.5% worse than R1 (t 7.0). | R1 stays at 13 inputs, fitted by least squares. |
| F17 | Boosted trees (depth 4, L2) on the 13 inputs only match R1 (0.08% worse, t 0.4). Averaged with R1 they cut loss by 0.38% (t 3.6); the 26 Dec nets cut it by 1.0%. | Trees do not replace the nets as challenger. |

---

## 1. Target and universe

* **Sessions:** weekday dates with an NSE bhavcopy. Weekend special sessions are neither inputs nor targets. `t` is the
  session just closed and `t+1` the next one.
* **Universe at t:** series `EQ`, ISIN starting `INE`, close ≥ ₹20, median turnover over the last 60 sessions ≥ ₹5 crore
  with at least 50 sessions present. This is the registry's universe. Median size: 565 stocks in 2022, 962 in 2026
  *(measured)*. A ₹1 crore universe (about 1,360 stocks) is reported, never gated.
* **Target:** `y(t+1) = ln( ln(High / Low) )` on session `t+1`. High and low are from one session, so bonuses, splits and
  demergers do not distort it.
* **Excluded rows, all counted in the report, separately for event and other rows:** `High ≤ 1.0005 × Low` (stuck at a price band, F13), no trade on `t+1`, or a missing input.
* **Secondary target (report only):** realised variance from 5-minute closes, for the 108 stocks in
  `storage/intraday/kite_1min/2025-12_to_2026-11/`. It is a less noisy check on the same forecasts, but covers seen dates.

---

## 2. Data work

### 2.1 New loader `nse_pr_text`

Reads `an`, `bm` and `bh` from archived `nse_pr_archive` files. No new download is needed. Tables:

| Table | Key | Columns |
|---|---|---|
| `board_meetings` | `file_date, symbol, meeting_date, purpose_hash` | `purpose_text`, `is_results`, `raw_file_id`, `loader_version` |
| `pr_announcements` | `file_date, symbol, text_hash` | `text`, `subcategory`, `is_routine`, `raw_file_id`, `loader_version` |
| `price_band_hits` | `file_date, symbol, series` | `side` (H/L), `raw_file_id`, `loader_version` |
| `pr_file_status` | `file_date, member` | `generated_at_ist`, `rows`, `bytes`, `status` (`loaded`, `thin`, `empty`, `missing`) |

`price_band_hits` is not used here. It is loaded in the same pass because it supplies most of data task D6 (H08).

### 2.2 Parsing rules

* A record starts at `<name><spaces><SYMBOL><spaces>:<space><text>`. A line that does not start a record continues the
  previous one. In a sample of 172 files, 2 lines could not be placed *(measured)*; more than 0.1% in any year stops the build.
* `is_results`: the purpose contains `result`, case-insensitive.
* `subcategory`: the existing `nse_subjects` rules in `config/events.yaml`, first match wins, applied as substrings to the
  first 160 characters. Do not add a second rule set. Fund NAV declarations are dropped.
* A symbol maps to an instrument through `cm_bar_extras` **on the file date**, so later symbol changes cannot leak back.

### 2.3 What is known when

* Everything in the PR file dated `t` counts as known at the evening forecast for `t+1`.
* `generated_at_ist` comes from the zip member's time stamp. If it is later than 09:00 on `t+1`, the file is `missing`.
  *(Measured: one 2026 file is stamped a day late.)*
* A meeting counts at `t` only if a notice for it appears in a file dated `≤ t` and before the meeting date.
* When a later notice moves a meeting, the old date is dropped from the later notice's file date onward. A notice counts as
  a move if its text says so (`re-scheduled`, `postponed`, `cancel`, `revised`).

### 2.4 Missing lists

A notice normally appears once, so an empty list hides the meetings announced that day until they happen. 95% of notices come
within 16 sessions of the meeting *(measured)*. The state at `t` depends on the 17 sessions ending at `t`, which gives
`results_prev` 15 sessions of notice, `results_today` 16 and `results_next` 17:

| State | `bm` lists empty or missing in the 17 sessions | Testing | Live |
|---|---|---|---|
| `known` | none | used | R2 / R3 forecast |
| `partial` | 1-4 | left out of fitting and scoring | R2 / R3 forecast from the meetings we did capture, marked "some meetings may be missing" |
| `unknown` | 5 or more | left out | falls back to the price layer, and says so |

| Window | Known | Partial | Unknown | `results_next` rows on known sessions |
|---|---|---|---|---|
| Development, scored | 864 | 43 | 53 | 5,400 of 5,645 |
| Holdout | 864 | 76 | 257 | 11,716 of 12,708 |

A captured meeting is reliable in any state. What a gap damages is the **absence** of a flag, which is why partial sessions stay
out of the tests but are still useful live. Forward results are reported separately for `partial` sessions and never gated.

An announcement file (`an`) smaller than 35% of the previous 250-session median is `thin`. That is 66 sessions, 15 of them with a
good `bm` list *(measured)*. R3 is neither fitted nor scored on a `thin`, `empty` or `missing` `an` file; live, it falls back to R2.

---

## 3. Model layers

Each layer is judged only by what it adds to the one before it. All are pooled least squares on the log target. Every
coefficient is refitted every 63 sessions on all earlier rows whose outcome is already known.

### 3.1 R0: baseline (HAR)

Constant plus the stock's own `y` today, its 5-session mean and its 21-session mean.

### 3.2 R1: price layer, 13 inputs

Exactly the formula measured on 26 Dec. With `L = ln(ln(High/Low))`, `r` the validated log return (rows with `|r| ≥ 0.6`
are missing) and `V = ln(turnover)`:

| Input | Definition | Minimum sessions |
|---|---|---|
| 1-4 | `L`; its mean over 5, 21 and 63 sessions | 3, 15, 45 |
| 5-6 | `max(-z, 0)` and `max(z, 0)`, with `z = r / exp(21-session mean of L)`, clipped to ±4 | 15 |
| 7-8 | `V` minus its 21-session mean, clipped to ±3; the same one session earlier | 15 |
| 9-11 | Nifty 500's own `L`; its mean over 5 and 21 sessions | 4, 16 |
| 12-13 | Nifty 500's fall and rise terms, built like 5-6 | 16 |

Inside the inputs only, `High/Low` is floored at 1.002; the target is never floored. On seen data this changes nothing, because
no eligible row is that quiet (minimum `L` is -6.21). It is insurance for 2015-2021, which cannot be inspected.

All windows end at `t`. Inputs 5-6 and 12-13 carry H24 (falls make the next days rougher); inputs 7-8 are a daily cousin
of H25 (unusual volume).

### 3.3 R2: results-calendar layer

R1 plus flags known on the evening of `t`:

* `results_next`: a results meeting dated after `t` and on or before `t+1` (so a weekend meeting counts for Monday).
* `results_today`: a results meeting dated `t`. Its outcome often comes after the close.
* `results_prev`: a results meeting dated on the session before `t`. R1 over-reacts to yesterday's results-day spike; this
  term lets the model correct for it.
* `other_next`, `other_today`: board meetings for any other purpose.

Three variants, chosen on the development window only:

* **V-a:** the five flags.
* **V-b:** V-a, plus the results flags times the stock's own average R1 error on its earlier results flags, shrunk by `n/(n+8)`.
* **V-c:** V-a, plus the results flags times the stock's log 60-session median turnover, standardised across stocks that day.

V-b or V-c replaces V-a only if it cuts event-row loss by at least a further 1% with t ≥ 2.

### 3.4 R3: filings in the evening file

R2 plus one flag per group, from the PR file dated `t`:

| Group | Subcategories |
|---|---|
| `outcome` | results, board_outcome, press_release, **not** already covered by `results_today` |
| `deal` | acquisition, order_win, merger, capacity |
| `capital` | fund_raising, allotment, buyback, bonus_split, dividend |
| `people_legal` | management_change, litigation, material_issue, credit_rating |
| `query` | exchange_clarification |
| `routine` (placebo, never in the model) | every subcategory marked `routine: true` |

There are no variants. By F5 this layer sees filings up to about 16:33 only, so it will understate the effect of evening
filings. That is accepted: the alternative is leakage.

### 3.5 R4: morning update (forward only)

R3's groups, from **time-stamped** NSE filings published between the evening file's cut-off and 09:00 on `t+1`.
There is no usable history, so it is tested forward, after §7 is in place. BSE filings stay out: at about 30 items, that feed
turns over too fast for two snapshots a day to catch everything.

### 3.6 Challenger C1

The average of R1 and the two nets from 26 Dec (13-input feed-forward, 22-day recurrent), with settings frozen as in that
script. On seen data it cut loss by 1.0% against R1 (t 6.5) *(measured)*. It gets one run, in the same opening as R1, and
replaces R1 only by passing G1c. Boosted trees were tried and did less (F17).

### 3.7 Left out of v1

* **Text tone (FinBERT).** FinBERT-India-v2 has not passed its gates. When it does, tone becomes a new layer in a new version.
* **Anything aimed at direction.** The 26 Dec search over 678 indicators found none that beat luck (adjusted p 0.30).
* **F&O data.** It starts in July 2024.
* **India VIX and the overnight gap as inputs.** Tried on seen data; neither helped (F16).
* **A rolling or decaying fit for R3.** Filing types drift (F9), so step C reports 2022-2023 and 2024-2026 separately. If they
  differ clearly, a 3-year window is the first candidate for v2.

---

## 4. Outputs

Table `roughness_forecasts`, one row per stock, session and layer, append-only:

| Column | Meaning |
|---|---|
| `made_at_utc, session_date, instrument_id, layer, model_version` | identity; `made_at_utc` must be before 09:15 IST on `session_date` |
| `range_median` | `exp(ŷ)`, the expected high-low range as a log return |
| `times_normal` | `exp(ŷ - 21-session mean of L)` |
| `range_p10, range_p90` | 80% band, from past out-of-sample errors in the row's pool (below) |
| `p_double` | chance that the range is at least twice normal, from the same pool |
| `drivers` | the three largest contributions, in plain words ("results due tomorrow") |
| `calendar_state` | `known`, `partial` or `unknown` (§2.4) |

**Error pools.** Refreshed every 63 sessions, from errors whose outcome is already known:

* *Ordinary rows:* the last 250 sessions, split into tenths of `ŷ` minus the 21-session mean of `L`.
* *`results_next` rows* and *`results_today` rows:* one pool each (a row with both goes to `results_next`), from the last 500
  sessions, split into thirds of the same quantity. A third with fewer than 150 rows uses its flag's whole pool; a flag with
  fewer than 150 rows uses both flags together; failing that, the ordinary pools, and the output says so.
* `results_prev` rows use the ordinary pools.
* In the sealed tests, bands and `p_double` are scored only once 125 sessions of errors exist.

The dashboard shows the 20 highest `p_double` values with their drivers, and the line: *"Rough means big moves, up or down.
Ranges are within the session; an overnight gap comes on top. This is not a buy or sell signal."*

---

## 5. Measures

* **Primary loss:** mean squared error of `y`, averaged within each session, then across sessions. Every session counts once.
* **Test:** the daily loss difference between two layers, with Newey-West errors (10 lags).
* **Event rows:** rows with any `results_*` flag. The loss is averaged within a session; sessions with fewer than 5 event rows
  are pooled with the next one.
* **Secondary, must agree in sign:** QLIKE on `(ln(High/Low))² / (4 ln 2)`, with the forecast corrected for log bias using
  past errors only.

* **Diagnostics, reported beside every result and never gated:**
  * the same comparisons on the **true range**, `ln( ln( max(High, PC) / min(Low, PC) ) )`, where `PC` is the previous close
    adjusted by the validated `returns-v2` return. Rows without a validated return are left out;
  * the share of locked rows, for event and other rows;
  * G4 and G5 again with each locked row counted as "at least twice normal" when its true range is.

Power *(measured on Jul 2024 - Dec 2026 stock-days, which are already seen)*:

| Question | Sample | Smallest effect provable at 80% power |
|---|---|---|
| Does R1 beat HAR? | 921 sessions | 0.8% lower loss (measured gain on seen data: 2.0%) |
| Same, forward | 120 / 250 sessions | 2.3% / 1.6%, so 120 sessions cannot settle it |
| Average extra range on event rows | about 500 sessions, 20+ rows each | about 1% extra range |

For scale: extra range of 10% on every event row is worth about a 6% cut in event-row loss, and 20% about 18%.

---

## 6. Validation

### 6.1 Rules

* `config/roughness.yaml` holds every window, input, threshold and seed in this file. Its SHA-256 and this file's go into
  `storage/roughness/ledger.jsonl` **before** the first sealed run.
* Each sealed window opens **once** per layer. `imrl roughness score --open <window>` writes the ledger entry before it reads
  any outcome, and refuses a second opening. A crash after that point counts as an opening, unless the log shows that no loss
  was computed.
* Any change to a locked item is a new version, and it is judged on forward data only.
* No layer may be fitted or chosen on a window it is later scored on.

### 6.2 What has already been seen

| Data | Seen in | Consequence |
|---|---|---|
| Stock ranges, 8 Nov 2021 - 11 Dec 2026 | 26 Dec price tests | No holdout value for R1 or C1. |
| Filings and results meetings against ranges, 11 Nov - 4 Dec 2026 | 26 Dec filing test, v1.1 checks | Excluded from every R2 and R3 test. |
| Nifty and sector index ranges, 2015-2026 | H24 work, 26 Dec search | R1's market terms (inputs 9-13) are not fresh even in 2015-2021. Report R1 without them as well. |
| Stock ranges, 2 Nov 2015 - 4 Nov 2021 | never | R1's sealed window. |
| Board meetings or PR announcements against any outcome, up to 10 Nov 2026 | never | R2's and R3's windows. |

### 6.3 Windows

| Step | Window | Use |
|---|---|---|
| A. R1 and C1, sealed | 2 Nov 2015 - 4 Nov 2021. First fit on 500 sessions after a 63-session warm-up; scored 9 Feb 2018 - 4 Nov 2021, **921 sessions** | One opening. The recipe is fixed; coefficients come from inside the window only. |
| B. R2 and R3, development | the same dates, extended to 31 Dec 2021: 960 scored sessions, 5,645 `results_next` rows (5,400 on the 864 known-calendar sessions) | Choose V-a, V-b or V-c. Runs only after step A. |
| C. R2 and R3, holdout | 1 Jan 2022 - 10 Nov 2026: 1,197 sessions, 12,708 `results_next` rows (11,716 on the 864 known-calendar sessions, in 17 quarters) | One opening per layer. |
| D. Forward | from the lock date | All promoted layers, scored monthly. |

A row belongs to a window by its **outcome** session, `t+1`. So the holdout's last outcome is on or before 10 Nov 2026, clear of
the seen sessions from 11 Nov.

These match the registry's development and holdout windows. In step C the price layer was chosen partly on the same dates,
which favours R1 and makes the test harder for R2 and R3. Both facts go in the report.

### 6.4 Gates

| Gate | Requirement | Applies to |
|---|---|---|
| G0 | All leakage and data tests in §8 pass. Placebos have an average effect whose 95% interval lies within ±3% extra range: (a) `routine` filings; (b) results meetings moved **30 sessions** earlier (about six weeks, so mostly the same weekday). Both are measured against the same session's unflagged rows. A failure voids the run. | all |
| G1 | Loss at least **1.0%** below HAR with one-sided t ≥ 2.0, and QLIKE agrees in sign. | R1, step A |
| G1c | Loss at least **0.5%** below R1 with t ≥ 3.0. Otherwise the simpler formula stays. | C1, step A |
| G2 | Event-row loss at least **5%** below R1 with t ≥ 3.0; positive in each half of the holdout; loss on other rows no more than 0.1% worse. | R2, step C |
| G3 | Loss on rows with an R3 flag at least **1%** below R2 with t ≥ 3.0; loss on other rows no more than 0.1% worse. | R3, step C |
| G4 | Slope of actual on forecast `y` between 0.90 and 1.10. The 80% band covers 77-83%. Observed over forecast `p_double` between 0.80 and 1.25 in the top tenth. | each promoted layer |
| G4e | Observed over forecast `p_double` between 0.80 and 1.25 on `results_next` rows, and on `results_today` rows. | R2, step C |
| G5 | In the top tenth by `p_double`, the range is at least twice normal at least **2.0 times** as often as overall (seen data: 14.8% against 6.0%). | each promoted layer |
| G6 | No calendar year, and no third of the universe by turnover, has loss more than 1% worse than the layer below. | each promoted layer |
| G7 | Benjamini-Hochberg at q = 0.10 across every sealed test in this spec (R1, C1, R2, R3). | all |

Report without gating: the share of top-tenth rows that closed up, the effect of each flag with its interval, results by year,
R3 for 2022-2023 and 2024-2026 separately, the §5 diagnostics, and the ₹1 crore universe.

If R1 fails G1, HAR becomes the price layer and steps B and C run against HAR. If R2 fails, R3 is not opened.

### 6.5 Forward stage

* R1 is judged at **250 sessions**. By the power table, an earlier verdict would not mean anything.
* R2 is judged after at least two results seasons **and** 1,000 `results_next` rows on known-calendar sessions.
* R4 is judged after 120 sessions that meet the capture rule (§7), including one full results season and at least 40 sessions
  outside one. G3's thresholds apply.
* A layer is switched off if its cumulative loss against the layer below is worse at its verdict date.

---

## 7. Capture needed for the morning layer

* A Windows scheduled task that only fetches and registers the NSE feed, at **08:50 and 19:00 IST** every day. It must not
  depend on the Claude app being open. The existing 09:00/19:00 review task stays as it is.
* Two snapshots a day are enough because NSE's feed holds about 20 hours.
* Daily check, once the next PR file arrives: the share of its listed-stock filings that we also hold with a time stamp. A
  session counts for R4 only if that share is at least **95%** and the 08:50 snapshot succeeded.
* The computer must be on at 08:50. A missed snapshot is recorded as missed and never back-filled.

Start this first. It costs nothing, and lost mornings cannot be recovered.

---

## 8. Tests required before any sealed run

| # | Test |
|---|---|
| L1 | **Truncation:** features for `t` are identical when every table is cut off after `t`. Check 50 random dates, all layers. |
| L2 | **Future noise:** replacing all prices after `t` with random numbers changes no feature, coefficient or forecast made at `t`. |
| L3 | **File date:** a filing present only in file `t+1` never affects the forecast for `t+1`. |
| L4 | **Calendar:** a meeting first noticed in file `t+1` is invisible at `t`; a rescheduled meeting moves only from its notice date. |
| L5 | **Missing list:** 1 and 4 empty `bm` files in 17 sessions give `partial`, 5 give `unknown`; never plain zeros. In `partial`, a captured meeting still raises its flag. |
| L6 | **Error pools:** no pool used at `t` contains an error whose outcome falls after `t`. |
| P1 | Parser fixtures cut from real files: 11 Aug 2016 (spliced subjects), 12 Feb 2020 (two-part text), an empty 2022 list, 12 Nov 2026. |
| P2 | Counts match §0 within 2%: 2,754 files, 277 empty sessions, 8,388 and 12,708 `results_next` rows, the §2.4 table, 66 thin `an` files. |
| M1 | Reproduces the 26 Dec numbers on seen data (R² 0.334 and 0.348 within 0.003) before step A is opened, using that run's setup: one fit on rows before 1 Jul 2024, scored to 11 Dec 2026, rows weighted equally. |
| M2 | On the same rows, refitted every 63 sessions: HAR's loss is 2.5% above R1's, and the top-tenth `p_double` ratio is 0.93 (within 0.3 points and 0.03). |
| S1 | The ledger refuses a second opening, and refuses a run whose config hash differs from the locked one. |

---

## 9. Build order

1. The 08:50 and 19:00 fetch task, and the capture check (§7).
2. `nse_pr_text` loader and tables, tests P1-P2 and L3-L5. Load on a copy of the database first, then live.
3. `python/imrl/roughness/` (`features.py`, `model.py`, `calendar.py`, `score.py`, `ledger.py`), `config/roughness.yaml`, tests
   L1, L2, L6, M1, M2, S1.
4. Owner approves; lock the hashes; add the registry entries below.
5. Step A. Report. Then step B. Report the chosen variant. Then step C.
6. `imrl roughness forecast` in `daily_cycle.ps1`, writing forecasts for promoted layers only, plus the dashboard panel.

Existing results stay as they are. `REGISTERED_STOCK_START` keeps pinning the alpha, listings and gold studies; this module
reads the longer history under its own registration.

### Registry entries to add (owner's document; next free number is H26)

| ID | Claim | Windows |
|---|---|---|
| H26 | A 13-input price formula forecasts next-session range better than HAR (R1). | Sealed 2015-2021, then forward |
| H27 | A pre-announced results meeting makes the next session rougher than price history implies (R2). | Development 2015-2021, holdout 2022 - 10 Nov 2026 |
| H28 | Non-routine filings known by the evening add to H27 (R3). | As H27 |
| H29 | Filings published overnight add to H28 (R4). | Forward only |

The registry leaves news sentiment unregistered until 250 sessions exist. This spec keeps to that: it uses no tone. H27 and H28
use filing dates and types, which have 11 years of history.

---

## 10. Risks and limits

* **It may only confirm the obvious.** Results days are known to be rough. The value lies in how much, for which stocks, and
  whether the chances quoted are right. That is why G4 and G5 gate calibration and usefulness, not just significance.
* **The filing effect may shrink.** The +44% in F3 comes from one results season and 111 stock-days, and
  F12 from the last few days of the same season.
* **The universe grew** from about 270 stocks a session in 2016 to 960 in 2026. Session-level averaging and G6 guard against
  recent years dominating.
* **The 2022 calendar hole** removes most of 2022 from the calendar tests. Closing it needs another source of
  board-meeting dates; none has been checked.
* **NSE only.** Companies that notify only BSE are missed.
* **A good roughness forecast is not a profit.** Any trading or sizing use needs its own registered test, net of costs.

---

## 11. Review of v1.0: decisions

| # | Point raised | Decision | Why |
|---|---|---|---|
| 1 | High-low misses overnight gaps and drops locked rows | **Adopted** as diagnostics (§5) | Confirmed for gaps (60% against 82%). Locked event rows were feared but none occurred in 244 (F13). |
| 2 | A placebo 10 sessions early lands on notices and in results season | **Adopted**, 30 sessions | At -10, 26% of placebo dates fall on or after the notice and a median of 10 liquid peers report that day. At -30: 0.9% and 0 *(measured)*. |
| 3 | Error pools must separate results rows | **Adopted**, and widened | Confirmed (F14). The check also showed that the ordinary pools were poorly built (F15). |
| 4 | Very quiet days distort the fit | Floor **adopted as insurance**; Huber **rejected** | The case does not occur in this universe: 0 of 925,994 eligible rows are below 1.002. Huber changes nothing (F16). |
| 5a | Add India VIX and the overnight gap | **Rejected** | VIX had not been tried on 26 Dec. Tested now, neither helps (F16). |
| 5b | Boosted trees as challenger | **Rejected** for v1 | Weaker than the nets already chosen (F17). Its appeal, interactions with results flags, cannot be checked without opening unseen data; V-c covers the liquidity one. |
| 5c | Filing types drift | Split report **adopted**; rolling fit left for v2 | A second fitting window would be one more variant to test. |
| 6 | Look-back too short; live mode too strict | **Adopted**, with 17 sessions | 16 would still give `results_prev` one session less notice than intended. |

The boosted trees were one plain implementation with one setting, because no boosting library is installed.
