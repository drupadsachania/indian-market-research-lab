# Literature review: the "top 10" list, verified and mapped to IMRL

Reviewed 2026-11-08. The ranking was supplied by the user; it is a curation, not a measured
ranking (it mixes 1950s foundations with 2025–26 preprints). Each item was checked, and each is
judged against what this lab can actually use: **Indian end-of-day public data, no intraday or
order-book feed, 16 GB RAM, no GPU, research not trading.**

## Verification

| # | Item | Status |
|---|---|---|
| 1 | Markowitz, "Portfolio Selection", *J. Finance* 1952 | standard citation |
| 2 | Black & Scholes, *J. Political Economy* 1973 | standard citation |
| 3 | Fama & French, "Common Risk Factors…", *J. Financial Economics* 1993 | standard citation |
| 4 | Engle, "Autoregressive Conditional Heteroscedasticity…", *Econometrica* 1982 | standard citation |
| 5 | Avellaneda & Lee, *Quantitative Finance* 10(7):761–782, 2010 | verified (RePEc). Results below from the published abstract |
| 6 | Cont, "Empirical properties of asset returns…", *Quantitative Finance* 2001 | standard citation |
| 7 | Bouchaud, Farmer & Lillo, "How markets slowly digest changes in supply and demand", 2009 (chapter in *Handbook of Financial Markets: Dynamics and Evolution*) | standard citation |
| 8 | Wiese, Knobloch, Korn & Kretschmer, "Quant GANs", *Quantitative Finance* 2020 | standard citation, not re-fetched |
| 9 | Sato, Fujiwara & Kanazawa, arXiv:2502.17906 | **verified**: q-fin.TR, v1 Feb 2025, v5 Nov 2026. **Preprint, no journal reference listed** |
| 10 | "Foundation Models Learn Market Regimes" | **title does not exist as given.** Closest match: F. Acero, "What Do Foundation Models for Market Microstructure Learn? A Controlled Study with Synthetic Limit Order Books", arXiv:2610.20104 (Oct 2026, cs.LG, accepted at ACM ICAIF 2026). The list's description matches it. Single author, v1 |

## What each one means for this lab

**Verdicts: CORE** = shapes the lab now · **USE LATER** = a later phase · **REFERENCE** = read,
don't build · **OUT OF SCOPE** = needs data or compute the lab doesn't have.

### 1. Markowitz (1952): CORE, Phase 8
Optimal weights depend on expected returns, variances and covariances. The lesson that matters
most in practice is its weakness: optimisers amplify estimation error in the means. In this lab
that motivates the minimum-variance portfolio (which needs no means at all), shrinkage
covariance (see gaps below) and Black-Litterman (already implemented and verified).

### 2. Black & Scholes (1973): USE LATER, derivatives research
Risk-neutral pricing. Use here: back out **implied volatility** from NSE F&O bhavcopy settlement
prices, using Black-76 on futures for index options, which are European-style. Compare it with
India VIX and with realised volatility. Research only. It needs the F&O bhavcopy source (not yet
probed). The exercise style of Indian *stock* options must be confirmed from NSE before modelling.

### 3. Fama & French (1993): CORE, and data exists for India
Size and value (later momentum) factors explain much of the cross-section of returns.
**IIM Ahmedabad publishes Indian Fama-French and momentum factors** (Agarwalla, Jacob & Varma):
market premium, SMB, HML and WML, at daily, monthly and yearly frequency, as CSV, in a
survivorship-bias-adjusted version, from Oct 1993. The latest file listed is 2025-12. It is built
from CMIE Prowess, with three planned releases a year. No licence is stated, but citation is
requested (W.P. 2013-09-05). The page warns values may change if CMIE revises history, so this
must be stored **by vintage**, which our `observations` table already supports.
Uses: factor regressions of mutual-fund NAV returns (does a fund add anything beyond factor
exposure?), sector factor exposures, and factor-neutral residuals for item 5.

### 4. Engle (1982) ARCH → GARCH: CORE, Phases 3 and 8
Volatility clusters and is forecastable even when returns aren't. Uses: conditional volatility for
regime labels, risk-engine forecasts, and volatility-scaled backtests. GARCH estimation is not in
statsmodels; the standard Python package is `arch`, a **new dependency to approve** when Phase 3
needs it. A simple EWMA (RiskMetrics-style) variance needs no dependency and comes first.

### 5. Avellaneda & Lee (2010): USE LATER, pairs/stat-arb research (Phase 4+)
Model each stock's return as factor exposure plus a mean-reverting residual (Ornstein-Uhlenbeck),
and trade the standardised residual (the "s-score"). Factors come from PCA or from regressing on
sector ETFs. Reported: PCA strategies averaged a Sharpe ratio of about 1.44 over 1997–2007 but
only about 0.9 over 2003–2007. Sector-ETF strategies reached 1.1, and 1.51 over 2003–2007 when
volume was added. The decay is itself the lesson: results must be split by period.
India adaptation: use NSE **sectoral indices** as factors (few liquid sector ETFs) or PCA on
liquid stocks, and residualise against the IIMA factors. Retail cash-market shorts must be closed
the same day, so any multi-day short leg needs single-stock futures (F&O universe only) or stock
lending. Model that, not frictionless shorting.

### 6. Cont (2001), stylized facts: CORE, first thing to build after data lands
Heavy tails, almost no linear autocorrelation in returns, strong autocorrelation in absolute
returns (volatility clustering), the leverage effect, and tails that thin as the horizon lengthens.
Two uses here:
1. **Phase 3 baseline report** on NSE indices: kurtosis, autocorrelation of returns vs absolute
   returns, and the leverage correlation, each with window and sample size. This is both the lab's
   first real research output and a data-quality check, since broken data tends to violate these facts.
2. **Acceptance test for any Monte Carlo generator.** Simulated paths must reproduce these facts
   before they're trusted for risk numbers.

### 7. Bouchaud, Farmer & Lillo (2009): REFERENCE
Order flow is persistent because large orders are split, impact grows roughly with the square root
of size, and prices stay close to unpredictable anyway. It needs trade and order data. The only
EOD-usable takeaway: **cost models should grow with trade size relative to daily volume**, not stay
flat. That matters for the portfolio lab's liquidity checks on small and mid caps.

### 8. Wiese et al. (2020), Quant GANs: OUT OF SCOPE for now
Generative networks that reproduce the stylized facts in synthetic series. It conflicts with three
of the lab's rules: ML before baselines, GPU-scale training, and the "don't look advanced" rule.
A stationary block bootstrap delivers most of the same value (realistic synthetic paths for stress
tests) cheaply. Revisit only if bootstrap paths fail the Cont tests in a documented way.

### 9. Sato, Fujiwara & Kanazawa (2025, preprint): REFERENCE
An exactly solvable model showing prices can remain diffusive under the square-root law even with
predictable order flow. Theory, about intraday microstructure. Useful background for why
"order flow is predictable" doesn't imply "prices are predictable". Nothing to build.

### 10. Acero (2026, preprint), foundation models on LOB streams: OUT OF SCOPE
Next-token training on order-book messages behaves like Bayesian inference over market regimes in
controlled simulations. Real-data transfer depends on how well the simulator covers real order flow.
It needs order-book messages (not public for NSE, and paid) and GPU training. One transferable
idea: **regimes are latent and should be inferred probabilistically, not hard-labelled.** That
supports a hidden Markov model approach (see gaps) over threshold rules later on.

## Gaps: what the list lacks that this lab needs most
These are standard references from my own knowledge, not re-fetched this session.
* **Backtest overfitting / multiple testing**: White (2000) Reality Check; Hansen (2005) SPA;
  Bailey & López de Prado (2014) Deflated Sharpe Ratio; Harvey, Liu & Zhu (2016) "…and the
  Cross-Section of Expected Returns". *The* defence for a lab that will test many patterns.
* **Covariance shrinkage**: Ledoit & Wolf (2004). Sample covariance over hundreds of stocks is
  unusable in optimisers, and shrinkage is cheap.
* **Momentum**: Jegadeesh & Titman (1993); Carhart (1997). The IIMA library already includes WML.
* **Regimes**: Hamilton (1989) Markov switching (the spec's HMM idea).
* **GARCH**: Bollerslev (1986), the form actually used, rather than Engle's original ARCH.
* **Pairs trading**: Gatev, Goetzmann & Rouwenhorst (2006); Do & Faff (2010) on decay.
* **Black & Litterman (1992)**: already studied (docs/research/black_litterman_notes.md).

## Effect on the build plan
1. Add **IIMA factor library** to the source registry (probe its CSVs; store by vintage).
2. Phase 3 starts with the **stylized-facts baseline** (item 6) and EWMA volatility (item 4),
   before correlations or patterns.
3. The backtest engine ships with **multiple-testing corrections** (gaps) from day one.
4. Microstructure and generative ML (items 7–10) stay as reading, not code.
