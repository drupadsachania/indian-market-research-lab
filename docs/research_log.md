# Research log

Findings are recorded here: observed facts, statistical relationships (with window and sample
size), hypotheses, and whether they were validated out of sample.

## 2026-12-06: week of 30 Nov - 4 Dec, and market moves around scheduled events (research/2026-12-06_week_and_event_calendar/)

**Type:** descriptive event study, Nov 2015 - 27 Nov 2026; event dates with sources in `event_dates/`.

* **Week:** Nifty 50 +0.36% (+2.12% on 30 Nov, then two down days); India VIX 16.55 -> 15.06; G-Sec indices
  -0.2% to -0.3%. The user's portfolio was +0.86% (HDFC Defence +4.36%).
* **RBI, 4 Dec 2026:** repo rate +50 bp to 6.00%, vote 5-1 (RBI prid 64116). On the session: Nifty +0.20%,
  Nifty Bank +1.33%, 10Y G-Sec -0.04%, VIX -1.6%.
* **Event sessions:** tested FOMC (87), US CPI (132), India CPI (91), RBI rate changes (23: 9 hikes, 14 cuts) and
  Nifty monthly expiry (29) against all other sessions, on 7 markets. p-values come from 20,000 random draws; BH is
  applied within each measure (49 tests each).
  * The only q < 0.10 results are the 10Y G-Sec index on RBI change days: moves 2.45x usual size (hikes 3.1x, average
    -0.39%, up 2 of 9).
  * Shares: no event type has bigger-than-usual moves or a reliable direction.
  * VIX median change on event sessions is negative (FOMC -1.2% vs -0.3% on all sessions), but not significant.
* **Hiking cycles:** in 2018 and 2022-23, Nifty 50 rose during both cycles and small caps lagged. The six months
  after went opposite ways (-17% vs +23%). Bond indices were positive over both cycles.
* **Gaps:**
  * RBI holds are not covered (no dated list found).
  * Budget days are not covered (weekend Budget sessions are missing from the index files).
  * India CPI dates follow the rule of a release on the 12th; months where the 12th was not a session are left out.
* **Calendar to 26 Feb 2027:** saved in `event_dates/upcoming_calendar.csv`. Sources: MoSPI ARC 2026-27, BLS,
  Federal Reserve, RBI, and the NSE F&O contract list.

## 2026-11-27: week review, first scored baskets, low-risk categories (research/2026-11-27_week_and_low_risk/)

**Type:** descriptive.

* **Week 20 to 27 Nov (4 sessions; 24 Nov holiday):**
  * Nifty 50 -0.75%, Smallcap 250 +0.25%;
  * IT +4.6%; PSU Bank -3.9%, Media -4.6%;
  * breadth recovered from 653/1,736 (Mon) to 1,417/973 (Fri).
* **First 3 forward baskets scored**, net excess vs universe:
  * candidates +0.65% and +1.81%;
  * dividend-yield basket -0.53%.

  Three weekly outcomes are anecdotes. The report's "inside CI" column compares one week with the CI of
  the *mean*, which is the wrong yardstick; a per-period range should replace it.
* **Asset classes 2015-2026** (NSE total-return G-Sec and overnight indices; equity price indices):
  * overnight 5.4% a year with no losing year;
  * G-Sec 4-8 yr 7.4%, max drawdown -3.3%, no losing 1-year window;
  * Nifty 50 11.2% (price), max drawdown -38%, 17% of 1-year windows negative;
  * 80/20 G-Sec/Nifty 50 mix: 8.5%, volatility 4.2%, worst year -0.8%.
* **AMFI Direct-Growth categories, 6 months:**
  * money market, ultra short and low duration: 6.6-7.2% annualised with worst days under -0.1%;
  * gilt 6.6% but a -2.5% drawdown;
  * gold ETFs fell about 20% since May (GOLDBEES 129.7 to 103.8).
* **User portfolio:** about 91% equity funds; volatility 9.2% and max drawdown -8.2% since May; +4.8%
  over the period.

## 2026-11-24: why the user's fund NAVs moved against the market (research/2026-11-24_fund_nav_study/)

**Type:** descriptive study of 7 held schemes; AMFI NAV history 18 May to 23 Nov 2026 (129 sessions).

* **Timing:** each NAV dated d reflects the market close of d. Same-session correlation with the matching
  index is 0.80-0.98; previous-session correlation is 0.02-0.08.
* **The app is one day late.** Comparing the portfolio with Nifty 50 on the same session, the signs
  disagreed on 1 of 10 sessions since 9 Nov (16 Nov: Nifty +0.58%, small caps -0.94%). Comparing the
  NAV change an app shows (session d-1) with Nifty 50 on the day it is viewed, they disagreed on 6 of 9.
  The app's "Today's G/L" on 24 Nov (Bandhan -2,966 on 2.84 lakh, about -1.04%) matches the 23 Nov NAV
  change (-1.03%).
* **The funds do not track Nifty 50:**
  * small cap: R² 0.41 vs Nifty 50, 0.89 vs Smallcap 250;
  * energy: 0.24 vs Nifty 50, 0.85 vs Nifty Energy;
  * defence: 0.19 vs Nifty 50.

  Each moved opposite to Nifty 50 on 20-34% of sessions.
* **Regular vs Direct:** over the sample the Regular plans returned 0.6-1.6% a year less than the Direct
  plans of the same schemes (the expense-ratio gap).

 (alpha-v2, run be476569)

**Type:** data addition and re-run of the pre-registered signals; 2 new signals registered before evaluation.

* **Data:** NSE PR archive, 1,239 daily files.
  * Market cap daily from 2024-02-01 (back-cast before).
  * 7,895 dividends; 7,288 applied as total returns.
* **Total returns changed little:** the same 4 candidates as alpha-v1 remain, and `low_vol` weekly joins
  them. Dividends add roughly the same yield to most stocks, so ranks barely move.
* **`div_yield_12m` weekly** is the **first signal in the project to pass the pre-registered in-sample
  test** (IC +0.040, BH q 0.001, 79 periods). Out of sample it **weakened**: IC +0.014, t 1.39, net
  -0.02% a week, Q1..Q5 flat. A real in-sample effect that did not persist after mid-2024; a high-yield
  (PSU, energy) tilt that had its best run before the split is one possible reason. It is not tradable on
  this evidence.
* **`size_mcap` weekly** is a candidate: larger companies beat smaller ones out of sample (IC -0.044,
  t -2.74), net +0.01% a week. It agrees with the traded-value proxy. Out of sample, large caps led while
  small caps corrected (late 2024 to 2025): this is one regime, not a law.
* **Process:**
  * run 4 locked a stocks/weekly basket from the weakened dividend-yield board (expected net -0.02%);
  * that basket stays locked and will be scored;
  * the board rule now requires positive out-of-sample net economics, and run 5's board is the
    6-candidate composite (large, liquid, low-volatility stocks near their highs).
* **Still none validated.** DSR is about 0 for all 42 tests. The forward baskets (entry at the
  16 Nov close) are the next real evidence.

## 2026-11-14: Phase 6 opportunity research (alpha-v1, data to 2026-11-12)

**Type:** pre-registered signal research net of costs, and new-listing cohorts.

* **Run 1 (pre-registered rules), 36 tests: none passed.** Every test was `not_significant` in-sample.
  The stock in-sample window is too short to pass BH across 36 tests: 18 monthly / 79 weekly periods.
  Report kept at `storage/reports/alpha/alpha_2026-11-12_run1_prehoc.md`. Its database rows were deleted
  because the run's DSR mixed weekly and monthly Sharpe scales (bug, fixed).
* **Post-hoc decision, recorded here:** a `candidate_oos` tier was added after seeing run 1. Out of sample,
  several stock signals kept their in-sample sign with t of about 2.5-3. The tier requires BH q < 0.05
  across all out-of-sample tests plus positive net excess. It changes no split date or definition, and its
  baskets count as evidence only once tracked forward.
* **Run 3** (61f3f3c3, 38 tests incl. `fut_carry`): 4 candidates, all stocks/weekly:
  * 52-week high;
  * 12-1 momentum;
  * liquidity (bottom quintile of illiquidity);
  * larger size (bottom quintile of the size proxy).

  Their OOS ICs are +0.03 to +0.04. But net excess after costs is only +0.02% to +0.05% a week, and every
  95% CI includes zero. DSR is about 0 for all 38: nothing is distinguishable from the best of 38 lucky draws.
* **Costs decide.**
  * Short-term reversal (1-week) has 80% turnover; it loses -0.42% a week net out of sample.
  * Volume shock: -0.29% a week net.
  * fut_carry: 76% turnover, -0.23% a week net.

  The monthly momentum and 52-week-high tests look better on paper (+0.35% / +0.45% a month net OOS),
  but have only 18 in-sample periods.
* **New listings (strongest results):**
  * **SME listings with a weak day 1** (close < open): 1-month excess -5.2% in-sample (median -8.1%) and
    -15.0% out of sample (median -17.8%; CI -21% to -9%; only 22% beat Nifty 500). Consistent in sign,
    in mean and in median.
  * **Main-board listings with a strong day 1** (close >= open + 2.4%): 1-month mean excess +17.9%
    in-sample and +5.1% out of sample (CI +1.7% to +8.5%). But the median is only about +1.2% and the
    hit rate 54%: a few large winners drive the mean.
* **First forward basket** locked 2026-11-14: stocks/weekly candidate, 30 names, entry at the 16 Nov close.
* **Limitations:**
  * one market cycle of stock data;
  * price returns only (no dividends), no market cap or fundamentals, assumed spreads;
  * IPO results lack the issue price, subscription data and anchor lock-ins.

## 2026-11-12: first event-intelligence run and first Claude review (Phase 5)

**Type:** system validation, not a market finding.

* **Data:** 2,173 feed items (NSE filings 1,960, SEBI 30, four publishers 180), first snapshot 2026-11-12;
  one session (12 Nov) of overlap with price data.
* **Review:** 70 machine interpretations reviewed in 2 batches (Claude, headline and summary only).
  Extractor v1 agreed on 34/70 (49%), and on 0/10 results filings. The disagreement was systematic:
  FinBERT correctly reads boilerplate NSE filing text as neutral, and v1 turned that into a *neutral
  impact*. The substance of those filings is in the attachment, so the honest label is *unclear*. Some
  filing types also carry a known prior (order win, buyback: positive). Extractor v2 encodes this. It
  matches all 70 reviewed directions, but that is **in-sample** (the rules were written from these
  reviews); future batches are the real test.
* **Co-occurrence, 12 Nov:** 24 significant moves; 9 had a same-session event naming the instrument or its
  sector (e.g. Page Industries −13.8% with its Q2 results and dividend news), and 15 had none in the feeds.
  One session is far too little for any association statistic.
* **Graph, 250 sessions:** 4 sector clusters (financials with consumption-linked sectors; commodity/PSU;
  defensives/infra/media; IT alone). 21 strong pairs, 1 breakdown (Private Bank ~ Media 60d 0.08 vs 250d 0.39).
* **Limitations:** RSS windows are short, so coverage is partial; publisher headlines skew to price-move
  commentary; entity matching misses short company names; FinBERT is trained on English financial news,
  not Indian exchange filings.

## 2026-11-12: first pattern-research run (Phase 4, run 67693959, storage/reports/patterns/patterns_2026-11-11.md)

**Type:** 45 tested hypotheses in 8 families, plus 6 registered as untestable (data not loaded).
Split fixed before testing: in-sample = outcome known by 2022-12-31 (2024-06-30 for series from
Nov 2021), out-of-sample after. BH q within family; Newey-West or month-clustered errors.

* **Validated out of sample: 1, the positive control.** After a 'volatile' regime, next-month Nifty
  50 realised volatility is higher: +6.7 pp in-sample (n = 1,476 sessions, 2016-12 → 2022-12,
  q = 0.006), +3.4 pp out-of-sample (n = 931, 2023-01 → 2026-10, one-sided p < 0.001). This is
  volatility clustering, a known stylized fact; it shows the engine finds a real effect, and is not a
  discovery.
* **Failed out of sample: 2.** (a) Next-month Nifty 50 return after an `up_volatile` regime was
  −2.4% vs other regimes in-sample (q = 0.021) but +0.4% out-of-sample. (b) Tuesday returns
  +0.18%/day vs other weekdays in-sample (q = 0.032), −0.07% out-of-sample. Both look like in-sample
  noise. The Tuesday case is the classic calendar-anomaly pattern of data mining.
* **Not significant in-sample: 35.** Includes all 20 sector-vs-Nifty relative returns after volatile
  vs calm regimes, sector momentum (3m and 12-1m), turn-of-month, the other weekdays, bond-price vs
  bank/realty betas, gold during equity-down weeks and drawdowns (GOLDBEES, Nov 2021 →), and
  listing excess returns by volatility regime.
* **Insufficient data: 7.** `down_calm` and `down_volatile` regimes are too rare in one half of the
  sample, as is the high-VIX state out-of-sample (fewer than 10 independent months). Listings in
  downtrends cover too few months in-sample, and Nifty Healthcare history is too short.
* **Not testable (data not loaded):** crude, USD/INR, bond yields, FPI/DII flows, macro releases, ETF NAVs.
* **Interpretation:** in ten years of NSE index data at a one-month horizon, simple conditional
  patterns (regime, VIX, sector rotation, calendar) do not survive a fixed out-of-sample split.
  Volatility is predictable; returns are not, with these tools. That matches the literature, and it
  is the baseline any later method must beat.
* **Limitations:** hypotheses were written after seeing the Phase 3 descriptive report (not fully
  blind); price indices; no costs; few independent episodes, so the power to detect small effects
  is low. A null result means "not detectable here", not "zero".

## 2026-11-12: baseline stylized facts of NSE indices (storage/reports/analytics/baseline_2026-11-11.md)

**Type:** observed statistical regularities (descriptive). No out-of-sample claims, no signals.

* **Full window** (32 equity and G-Sec index series, about 2,700 sessions each, Nov 2015 → Nov 2026):
  heavy tails in 32/32 (Nifty 50 excess kurtosis 20.9, n = 2,718); volatility clustering in 31/32
  (Nifty 50 ACF1 of |r| = 0.28); leverage effect (negative corr of r_t with |r_t+1|) in 29/32;
  monthly returns closer to normal than daily in 30/32. Linear autocorrelation is small
  (|ACF1| < 0.1) in 30/32.
* **Exceptions worth investigating:** Nifty Smallcap 250 ACF1 = +0.131 (full, n = 2,622; Ljung-Box
  p = 4e-15), still +0.094 over the 5y window; Nifty 15y+ G-Sec +0.116. A textbook *alternative
  explanation* for positive index autocorrelation is non-synchronous trading (stale prices of
  thinly traded constituents), which inflates measured autocorrelation without any exploitable
  predictability after costs. Not tested here.
* **Regime dependence:** 5y-window kurtosis is much lower than full-window (Nifty 50: 3.85 vs 20.9),
  because the full window includes March 2020. Tail statistics depend heavily on whether crisis
  periods are in the sample.
* **Limitations:** price indices (no dividends), one market, overlapping windows, thresholds are
  conventions.

## 2026-11-08: Muhurat 2026 pre-registration (research/2026-11-08_muhurat/)

**Type:** one-off seasonal/sentiment hypothesis test. Not a validated pattern.

**Observed facts (stored NSE data, as of the 6 Nov 2026 close)**
* Nifty 50 25,030.35: +2.01% on 6 Nov, +8.6% for the week, −4.2% YTD; P/E 20.65.
* Breadth on 6 Nov (NSE EQ series): 972 advances, 1,735 declines. Nifty Midcap 150 −0.09%,
  Smallcap 250 −0.85%.
* India VIX 17.47, +12.1% on 6 Nov; 5-year median 14.07.

**Reported context (secondary sources, not verified by the lab):** 7th straight up day; Nifty above
25,000 for the first time since 27 Feb 2026; PTI attributes it to foreign inflows, easing crude, a
firmer rupee and Q2 earnings, despite a global sell-off.

**Historical evidence:** 11 Muhurat sessions 2015–2025, each verified by NSE's file and a Nifty 50
volume of 9–25% of the prior session. Nifty 50 up 9/11 (median +0.47%); Midcap 100 and Smallcap
100 up 9/9; Smallcap 100 beat Nifty 50 in 9/9; India VIX mixed (7/11 up).

**Forecasts** (locked 12:05 IST; session lock 14:05 IST; model `muhurat-base-rate-v1`): Nifty 50
up, Nifty Bank up, Midcap 100 up, Smallcap 100 up, Smallcap 100 outperforms Nifty 50, India VIX
no call. Ranges are historical min–max. Probabilities are Laplace base rates (uncalibrated).
Confidence is low for all.

**Contrary evidence recorded beforehand:** extended rally, elevated and rising VIX, negative breadth
on 6 Nov, reported global sell-off.

**Outcome (scored 2026-11-12 by the pre-written score_forecasts.py; integrity check passed).**
The 8 Nov file is a short session: Nifty 50 volume 68.4 M vs 491.0 M on 6 Nov (13.9%).

| Forecast | Actual | Direction | Range |
|---|---|---|---|
| Nifty 50 up | −0.18% | miss | in |
| Nifty Bank up | −0.40% | miss | in |
| Midcap 100 up | +0.13% | hit | in |
| Smallcap 100 up | +1.01% | hit | in |
| Smallcap 100 > Nifty 50 | +1.01% vs −0.18% | hit | — |
| India VIX (no call) | +5.50% | — | — |

Directional hits 3/5; mean Brier 0.219 (0.25 = uninformative). All 4 actuals fell inside the
historical min–max ranges.

**What this does and doesn't show.** One session can't validate or refute a base rate. Updated
counts: Nifty 50 up 9/12, Nifty Bank 8/12, Midcap 100 10/10, Smallcap 100 10/10, small-caps beat
Nifty 50 10/10. The large-cap misses are *consistent* with the contrary evidence recorded beforehand
(an extended rally, rising VIX, narrow breadth), but reading that as confirmation would be post-hoc;
the method used none of it. The cleanest surviving observation is the small-cap-vs-large-cap
divergence on Muhurat days, which held again even though small caps had *fallen* on the prior
session. It is a hypothesis worth a proper test (with out-of-sample years and a control for the
ordinary small-cap drift), not a validated pattern.
