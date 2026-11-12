# Research log

Findings are recorded here: observed facts, statistical relationships (with window and sample
size), hypotheses, and whether they were validated out of sample.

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
