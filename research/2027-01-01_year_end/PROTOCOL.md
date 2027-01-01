# Year-end 2026 study: protocol

Written 1 Jan 2027, before any result below was computed. Data: a frozen copy of `imrl.duckdb` taken 1 Jan 2027, prices to
**24 Dec 2026** (28-31 Dec were never fetched). No new data, no new libraries: numpy, scipy and torch only.

## Which techniques fit our data

| Technique | Our data | Decision |
|---|---|---|
| Regularised linear | 11 years of daily stock data | Run: H30 variant A |
| Boosted trees | same | Run: H30 variant B (own numpy implementation) |
| Recurrent and feed-forward nets | same | Run: C1, the unused opening in roughness spec v1.1 |
| Text models (FinBERT) | about 40 sessions of headlines | Not run: registry asks for 250 sessions |
| Order-book nets, RL execution, market making | no order book, no own trades | Not possible |
| Graph nets | no supply-chain or ownership history | Not possible |
| TFT / PatchTST | daily data only; nets added 1% on ranges | Not run unless C1 passes |

## Common rules

* Universe, timing and costs are the registry's: series EQ, ISIN `INE`, close >= Rs 20, 60-session median turnover >= Rs 5 crore
  (>= 50 sessions present), measured at the signal close `t`; trade at the close of `t+1`; cost model `imrl.alpha.costs` at Rs 5 lakh a position.
* A name not traded on `t+1`, or closing locked that day (High <= 1.0005 x Low), is not bought. A held name that stops trading
  exits at its last close. Weekday sessions only. Returns: `returns_daily`, `validated` rows; a flagged return counts as 0 and is counted.
* Development outcomes end on or before **31 Dec 2021**. Holdout outcomes: 1 Jan 2022 - 24 Dec 2026.
* **The holdout is opened once per hypothesis, by the study owner, only after the development gate passes.** Development code must
  refuse to load any price after 31 Dec 2021.
* The holdout is **not fully clean**: IMRL's alpha engine has already scored single signals (momentum, low volatility, reversal and
  others) on Nov 2021 - Dec 2026, none significantly net of costs. A holdout pass is therefore a lead that only the forward record can confirm.

## H30: combining price and volume characteristics ranks stocks

**Claim.** A model combining the characteristics below, fitted only on the past, picks a top quintile that beats the equal-weighted
universe net of costs.

**Inputs (20, known at the close of `t`, each ranked across the universe that day to [-0.5, 0.5], missing = 0):** log return over
(t-252,t-21], (t-126,t-21], (t-21,t], (t-5,t]; close over 252-session high; volatility of daily returns over 21, 60 and 252 sessions;
beta to Nifty 500 over 250 sessions; residual volatility from the same regression; largest daily return in 21 sessions; log turnover
(60-session median); turnover shock (5 over previous 60 sessions); trade-count shock (5 over previous 60); average trade size against
its 60-session mean; Amihud illiquidity (60); sum of overnight returns (21); sum of intraday returns (21); mean log range (21) minus mean
log range (252); skewness of daily returns (60).

**Training target:** return from the close of `t+1` to the close of `t+22`, ranked across the universe to [-0.5, 0.5].
Training rows: every 5th session. Refit each January and July on all rows whose outcome ended before the refit date. First fit
needs 12 months of rows.

**Variants (three, all reported):**
* A: ridge, penalty chosen from {1, 10, 100, 1000, 10000} x (rows/1000) on the last 20% of training dates, 22-session gap.
* B: boosted trees, depth 3, learning rate 0.05, 64 bins, at least 200 rows a leaf, L2 = 10, half the rows and half the inputs per
  tree, tree count (max 300) chosen on the same split, 5 seeds averaged.
* C: average of the ranks of A and B.

Comparison only, not a variant: an equal-weighted rank average of 12-1 momentum, low 252-session volatility and closeness to the 52-week high.

**Evaluation:** formation at each month's last session, equal-weighted top quintile held to the next formation's trade. Monthly net excess over the equal-weighted
universe (the universe itself is charged nothing, which is conservative), Newey-West t (3 lags); Spearman IC; turnover; drawdown.

**Gate:** development t >= 2.0 on net excess. If several pass, the highest t goes to the holdout. Holdout: one-sided p < 0.05 and mean net excess > 0.

## H31: sizing positions by forecast range steadies a portfolio

**Claim.** Weights proportional to 1 / forecast range (R1 of roughness v1.1) give a steadier portfolio than equal weights, and steadier than the same rule
using each stock's trailing 21-session range, so the forecast itself earns its keep.

**Rule, one version only:** every 5th session, weight proportional to `1 / exp(forecast)`, capped at 3x the equal weight; same universe, timing
and costs, charged on traded weight including drift. R1 refitted every 63 sessions on known outcomes, as in the spec.
**Benchmarks:** EW (equal weight, same dates, same costs) and TR (weight proportional to `1 / exp(L_21)`, same cap).

**Gates (development: 9 Feb 2018 - 31 Dec 2021; then the same on the holdout):**
1. Annual volatility at least **10% lower** than EW (ratio <= 0.90), block-bootstrap (21 sessions, 2,000 draws) one-sided 95% bound below 1.
2. Annual net return no more than 1 percentage point below EW.
3. Volatility lower than TR, bootstrap one-sided p < 0.05. If 1 and 2 pass but 3 fails, the finding is "use the simple trailing range".

## C1: neural nets against the R1 range formula

Registered in roughness spec v1.1 (section 3.6, gate G1c); never run. Average of R1, the 13-input feed-forward net and the 22-day recurrent net,
hyper-parameters exactly as in the 26 Dec script, refitted on the same 63-session schedule as R1, each fit seeing only known outcomes (last 70
sessions of each training window for early stopping). Scored once on the 921 sessions of step A. Gate: loss at least 0.5% below R1 with t >= 3.0.

## Audit of the 26 Dec roughness build

R1, R2 and R3 were opened on 26 Dec by the implementer. An independent rewrite, from the base tables and without the package's code, must
reproduce: R1 against HAR +2.83%; R2 results-row loss cut +28.85%; R3 -0.04%; calibration figures. Tolerance: 0.3 points for R1, 1.5 points for
R2. Leakage tests are repeated on the real data.

## Multiplicity

Benjamini-Hochberg at q = 0.10 over every sealed test opened under these documents: R1, R2, R3, C1, and H30 and H31 if their holdouts open.
