# Black-Litterman model: study notes

Compiled 2026-11-08 from the Wikipedia article, the two GitHub repos
([dmjz/BLP](https://github.com/dmjz/BLP),
[omartinsky/BlackLitterman](https://github.com/omartinsky/BlackLitterman)), the author's blog
post for the second repo, Idzorek's *Step-by-Step Guide* (2004 draft) and Meucci's *Original Model
and Extensions* (2010), all read in full, plus PyPortfolioOpt's source. Every number marked
✔ is reproduced by `verify_bl.py` (49/49 checks pass) using `bl.py`, a NumPy-only implementation.

Not obtained: He & Litterman's 1999 paper (its only copies are on Scribd) and Walters' *The
Black-Litterman Model in Detail* (SSRN blocks scripted access; the Internet Archive was offline).
Their content enters here only through Idzorek, Meucci and indirect checks: the He-Litterman
inputs below reproduce that paper's equilibrium returns exactly.

---

## 1. The problem it solves

Mean-variance optimisation (Markowitz) needs expected returns, and its answer is hypersensitive
to them. Covariances can be estimated tolerably; means cannot. Feed an optimiser historical means
and you get absurd, concentrated, long-short portfolios (Michaud's "error maximisation"; Best &
Grauer show a small change in one mean can push half the assets out of the portfolio).

Idzorek's 8-asset data makes it concrete ✔:

| Return estimate fed to unconstrained MVO | Resulting weights |
|---|---|
| 60-month historical excess returns | US Bonds **+1144%**, Intl Bonds −105%, Intl Dev Eq −104% … |
| CAPM returns vs a global index (99.8% correlated with the equilibrium returns) | weights only **66%** correlated with market weights |
| Implied equilibrium returns Π | exactly the market weights |

The paper prints its inputs rounded (means to 0.01%, covariances to 6 dp). Inputs consistent with
that rounding put the US Bonds weight anywhere in 1143–1150% ✔.

**Black and Litterman's fix:** don't ask for expected returns at all. Start from the returns
that make the *market portfolio* optimal (an equilibrium "neutral" prior), and ask the manager only
for **views** (where they disagree, and how confident they are). Blend the two with Bayes' rule.
The output is a full expected-return vector that tilts away from the market **only along the
views**.

History: Black & Litterman, Goldman Sachs Fixed Income Research (1990); *Journal of Fixed Income*
(1991, "Asset Allocation: Combining Investor Views with Market Equilibrium"); *Financial Analysts
Journal* (1992, "Global Portfolio Optimization", which also covers currencies and Black's universal
hedging). He & Litterman (1999, GS) gave the intuition; Satchell & Scowcroft (2000) the Bayesian
derivation; Idzorek (2004) the practitioner guide and the 0–100% confidence method; Meucci (2008,
2010) the generalisations.

> Wikipedia nit: the article's lead describes the equilibrium as "assets will perform in the future
> as they have in the past" (sourced to WallStreetMojo). That is backwards. BL's prior deliberately
> ignores historical means, as the article's own Background section says.

## 2. The model in five lines

All returns are **excess** returns, in **one** unit (annual *or* monthly).

```
1. Reverse optimisation   Π  = δ Σ w_mkt            δ = (E[r_m] − r_f) / σ_m²
2. Prior on the mean      μ  ~ N(Π, τΣ)
3. Views                  Pμ = Q + ε,   ε ~ N(0, Ω)  (K views on N assets: P is K×N)
4. Posterior              μ_BL = Π + τΣP'(PτΣP' + Ω)⁻¹(Q − PΠ)
                               = [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹ [(τΣ)⁻¹Π + P'Ω⁻¹Q]
                          M    = [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹ = τΣ − τΣP'(PτΣP' + Ω)⁻¹PτΣ
                          Σ_BL = Σ + M               (covariance of returns, not of the mean)
5. Allocation             w*   = (δ Σ_BL)⁻¹ μ_BL     or feed (μ_BL, Σ_BL) to a constrained optimiser
```

Three equivalent readings of step 4, all checked numerically ✔:

* **Bayes**: normal prior × normal likelihood → a precision-weighted average.
* **Theil mixed estimation**: stack the prior as N pseudo-observations Π = μ + noise(τΣ) and
  the views as K observations Q = Pμ + noise(Ω), then run GLS. This is how Black & Litterman
  originally framed it.
* **Shrinkage**: the posterior is a shrinkage of the views toward the equilibrium (Meucci).

The "gain" form (first line of 4) only inverts a K×K matrix and works with Ω = 0 (certainty). The
precision form needs Ω invertible. Prefer the gain form in code.

Meucci's caveat: it is "Bayesian" only loosely. Nothing is updated with data. The prior is a
theoretical construct and the "observations" are opinions.

## 3. The intuition (He & Litterman, verified on their 7-country example)

Inputs: Australia, Canada, France, Germany, Japan, UK, USA; δ = 2.5, τ = 0.05; Ω = diag(P τΣ P').
They reproduce the paper's equilibrium returns to every printed digit ✔.
View 1: Germany beats cap-weighted France+UK by 5%. View 2: Canada beats the US by 3%.

| % | w_eq | Π | μ_BL (1 view) | w* (1 view) | μ_BL (2 views) | w* (2 views) |
|---|---:|---:|---:|---:|---:|---:|
| Australia | 1.6 | 3.9 | 4.3 | 1.5 | 4.4 | 1.5 |
| Canada | 2.2 | 6.9 | 7.6 | 2.1 | 8.7 | **41.9** |
| France | 5.2 | 8.4 | 9.3 | −3.9 | 9.5 | −3.4 |
| Germany | 5.5 | 9.0 | 11.0 | 35.4 | 11.2 | **33.6** |
| Japan | 11.6 | 4.3 | 4.5 | 11.0 | 4.6 | 11.0 |
| UK | 12.4 | 6.8 | 7.0 | −9.5 | 7.0 | −8.2 |
| USA | 61.5 | 7.6 | 8.1 | 58.6 | 7.5 | 18.8 |

What the table shows (all ✔):

1. **Optimum = scaled market portfolio + view portfolios.**
   `w* = (w_eq + P'Λ) / (1+τ)`, and I derived
   `Λ = A⁻¹ (Q/δ − PΣw_eq/(1+τ))` with `A = Ω/τ + PΣP'/(1+τ)`. Here Λ = 0.317 (one view) and
   (0.298, 0.418) (two views). Adding a correlated view changes the weight on the first one.
2. **Only assets named in a view move** (unconstrained). Australia and Japan sit at exactly
   w_eq/(1+τ) = 1.524% and 11.048%. Every *return* moves, though, through correlations.
3. **Views are judged against equilibrium, not against zero.** Idzorek's View 2 ("Intl Bonds beat
   US Bonds by 0.25%") is *bearish* on Intl Bonds because the equilibrium spread is already 0.59%:
   the model moves +10.5pp *into* US Bonds ✔. His View 3 (growth beats value by 2% vs an
   equilibrium 2.47%) tilts *toward value* ✔.
4. **The posterior spread is a weighted average of prior spread and view.** With He-Litterman's
   Ω a single view lands **exactly halfway** ✔. With the full matrix Ω = τPΣP', *every* view
   lands exactly halfway ✔.
5. **Constraints break the clean picture.** Once you add long-only or budget constraints, the
   recommendation is to take μ_BL into a constrained optimiser (Wikipedia, He & Litterman,
   Idzorek). Assets with no view then move too (see §7, omartinsky).

## 4. The parameters, and where the arguments are

### δ (risk aversion; "λ" in Idzorek, omartinsky)
* δ = market risk premium / market variance. Idzorek: 3% / 0.00979 ≈ 3.07. He & Litterman: 2.5.
* It only scales Π (and the unconstrained weights). Use a **long-run** premium. Backing it out of
  a short sample of realised returns (omartinsky: 2 years → δ = 4.67, implied excess returns of
  8–20%/yr) re-imports exactly the historical noise BL was built to avoid.
* Meucci writes utility as w'π − λw'Σw, so π = 2λΣw with λ ≈ 1.2. That is the same thing with a
  factor 2.

### τ (uncertainty of the prior mean)
* Folklore values: 0.025–0.05 (Idzorek's example uses 0.025, He & Litterman 0.05); 0.01–0.05
  calibrated to tracking error (Lee); ≈ 1/T, the standard error of a sample mean (Blamont &
  Firoozye, Meucci); 1 (often, per Satchell & Scowcroft); Meucci's own example uses 0.4.
* **With Ω ∝ τ (He-Litterman's default), τ cancels from μ_BL completely** ✔. τ = 0.001,
  0.025 and 15 give identical returns, and 0.025 vs 1 identical returns in the omartinsky case. It
  survives only in the canonical covariance Σ + M, which scales weights by 1/(1+τ).
* So debates about τ are mostly debates about Ω/τ, the confidence ratio.

### Ω (uncertainty of the views): the hardest input
| Recipe | Ω | Effect |
|---|---|---|
| He & Litterman | diag(τ P Σ P') | each view alone gets equal weight with the prior (halfway) |
| full He-Litterman | τ P Σ P' | all views exactly halfway (omartinsky uses this) |
| Idzorek (0–100% confidence c) | ω_k = τ p_k Σ p_k' (1 − c_k)/c_k | c → 1 certainty, c → 0 ignore |
| Meucci | (1/c) P Σ P', optionally diag(u)·PΣP'·diag(u)/c | one global confidence c |
| BLP repo | tauv · diag(P Σ P') | weight on an isolated view = τ/(τ + tauv) |

* **Idzorek's method in closed form.** He proposed solving a least-squares problem per view: find
  ω_k so the tilt equals c_k × the tilt at 100% confidence. For one view the tilt is always a
  multiple of p_k', so the fit is exact. The answer is the closed form above (Walters 2014;
  PyPortfolioOpt uses it). My golden-section implementation of Idzorek's numerical procedure
  matches it to 6e-14 ✔. Example (25/50/65%): Ω = diag(0.002127, 0.000141, 0.000466) vs He-Litterman
  diag(0.000709, 0.000141, 0.000866).
* **Its limitation.** Confidences are calibrated one view at a time. Combined, the views interact
  through Σ. In Idzorek's example the achieved tilts overshoot every per-view target (Intl Dev
  Eq +1.87pp vs a +1.29pp target) ✔.
* Qualitative views (Meucci): Q_k = (PΠ)_k + η_k·sqrt((PΣP')_kk), with η ∈ {−2, −1, +1, +2} for
  very bearish … very bullish.
* Other practitioner recipes (Idzorek, Bevan & Winkelmann): back out an analyst's information
  coefficient; cap the ex-ante information ratio around 2.

### P (pick matrix)
* Absolute view: a single 1. Relative view: the row sums to 0 (long mini-portfolio minus short
  mini-portfolio).
* Inside a relative view, weight legs by **market cap** (Idzorek's 0.9/0.1 large/small; He &
  Litterman's 0.295/0.705 France/UK) or **equally** (Satchell & Scowcroft: 0.5/0.5). Equal weighting makes small asset
  classes swing as much as big ones, which means more tracking error.
* Absolute views break the budget: Idzorek's weights sum to 103.63% ✔ because View 1 adds
  unhedged Intl Dev Equity. Investors held to 100% should drop absolute views or renormalise.

## 5. Conventions that silently change the numbers

| | posterior return covariance used for weights | no views gives | τ matters? |
|---|---|---|---|
| **Canonical** (BL 1992, He & Litterman, Meucci §2, BLP repo) | Σ + M | w_mkt/(1+τ) ✔ | yes, via M |
| **Alternative** (Idzorek, omartinsky, PyPortfolioOpt `bl_weights`) | Σ | w_mkt exactly ✔ | no, if Ω ∝ τ |
| **Meucci market formulation** (views on returns X, not on μ) | Σ − ΣP'(PΣP'+Ω)⁻¹PΣ | N(Π, Σ) ✔ | τ does not exist |

Meucci's market version is μ = Π + ΣP'(PΣP' + Ω)⁻¹(Q − PΠ). It fixes two oddities of the
canonical model ✔:
* no confidence (Ω → ∞) gives back N(Π, Σ), not an inflated (1+τ)Σ;
* full confidence (Ω → 0) gives the scenario-analysis conditional distribution, where view
  portfolios become riskless. Canonical BL at Ω = 0 still assigns them their full variance pΣp'.

Two more subtleties:
* Idzorek's Figure 1 (reused in the BLP readme) labels the posterior covariance
  [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹. That is **M, the uncertainty of the mean**, not the covariance of
  returns. Optimising with M alone would be a serious error. Use Σ + M (canonical) or Σ (alternative).
* A "neutral" view (Q = PΠ) changes nothing in the alternative model ✔. In the canonical model
  it still gets Λ ≈ 0.0068 ✔, because it lowers the estimation risk on that view portfolio.

## 6. Verified reproduction of Idzorek's worked example

Inputs: Table 5 covariance, market weights, 3% premium (δ = 3.0658), τ = 0.025, three views.
My point estimates match every published table to within one unit in the last printed digit,
and every published number lies inside the range implied by his rounded inputs ✔:

| asset | w_mkt | Π | E[R] | ŵ | w(100%) |
|---|---:|---:|---:|---:|---:|
| US Bonds | 19.34 | 0.08 | 0.07 | 29.88 | 43.82 |
| Intl Bonds | 26.13 | 0.67 | 0.50 | 15.59 | 1.65 |
| US Large Growth | 12.09 | 6.41 | 6.50 | 9.35 | 3.81 |
| US Large Value | 12.09 | 4.08 | 4.32 | 14.82 | 20.37 |
| US Small Growth | 1.34 | 7.43 | 7.59 | 1.04 | 0.42 |
| US Small Value | 1.34 | 3.70 | 3.94 | 1.65 | 2.26 |
| Intl Dev Equity | 24.18 | 4.80 | 4.93 | 27.81 | 35.21 |
| Intl EM Equity | 3.49 | 6.60 | 6.84 | 3.49 | 3.49 |

(Published values shown.) Implied confidences 32.94/43.06/33.02%; BL portfolio return 3.101%,
sd 10.058%, β 1.01256, IR 0.0699 ✔. One quirk: his Table 8 measures the portfolio on E[R] but the
benchmark on Π (3.000%). Using w_mkt'E[R] = 3.038% instead does not reproduce the table.

## 7. The two repos

### dmjz/BLP (Python module + example script, 2018–2020)
**What it does.** `Model.fromPriorData(...)` → Π = δΣw; Ω = `tauv`·diag(PΣP'); canonical posterior
(μ_BL and Σ + M); then **maximises the Sharpe ratio** with SLSQP subject to Σw = 1, shorting
allowed. δ only enters through Π, because the tangency portfolio is δ-free. My closed-form
version reproduces `example_output.csv`: posterior returns to 1e-17, and their weights give their
17-digit Sharpe ratios exactly ✔.

**Findings**
* **The readme's printed results come from the buggy version.** They were written 2018-10-28.
  The fix landed 2018-11-09 (commit 403cd87: it restores the missing τ in the posterior-returns
  bracket and makes Ω diagonal). The pre-fix
  formulas reproduce the readme's returns, covariance and Sharpe exactly ✔. The CSV is
  correct; the readme is not.
* **Doesn't run on current NumPy.** It uses `np.asscalar`, which current NumPy (2.x; checked on
  2.4.6) no longer has. The readme also references a `requirements.txt` that isn't in the repo.
* **Unit mismatch in the example.** The data are monthly (324 months, Π ≈ 0.5–0.7%/month) but
  the views are 1.5% and 3% **per month** (~18% and ~36%/yr). Hence the leveraged long/short
  outputs (1.40 / −1.18, and 3.35 / −2.93 for model 3). Sharpe ratios are monthly too.
* SLSQP stops early. Weights are off by up to 3e-3 vs the exact tangency (which has a marginally
  higher Sharpe) ✔. The closed form is Σ_BL⁻¹μ_BL normalised to sum to 1.
* Reading `tauv`: τ/(τ + tauv) is the weight an isolated view gets. Model 1 = 50%, models 2–3 ≈ 91%.

### omartinsky/BlackLitterman (2013 notebook; blog "Portfolio Optimization II: Black-Litterman")
**What it does.** 9 large US stocks, 500 daily closes to 2013-07-01, caps as of that date;
historical MVO frontier; reverse optimisation; BL with τ = 0.025 and **full** Ω = τPCP'; long-only
tangency. Views: MSFT beats GE by 2%, AAPL trails JNJ by 2%.

**Findings**
* **The committed notebook never shows a BL portfolio.** The last cell computes `Pi_adj` and then
  calls `optimize_frontier(Pi + rf, …)` and displays `res2.W`, so you see the market weights again ✔.
  The blog's BL weights (AAPL 3.3%, MSFT 22.6%, JNJ 21.9%, GE 0%, …) are reproduced *exactly* by
  optimising `Pi_adj` ✔. So the 2013 numbers came from working code. The repo's single commit
  (2020, "moved from" QuantAndFinancial) contains the bug; I can't tell when it crept in.
* **The blog's π and π′ tables are total returns** (π + 1.5% r_f), though its text defines π as
  excess returns ✔.
* **δ = 4.67 comes from 2 years of realised market return (15.8%)**, which makes "equilibrium"
  returns of 8–20%/yr in excess of cash.
* With full Ω = τPCP', **τ cancels and both views land exactly halfway** ✔. The MSFT−GE spread
  goes from −2.74% (prior) to −0.37%, so MSFT still *trails* GE in the posterior. The blog's
  "16.1% − 15.7% = 0.4%" is that same gap read the other way.
* **Constraints at work.** Unconstrained, GE goes to −2.2% and every asset not named in a view
  keeps its exact market weight ✔. Long-only clamps GE to 0 and re-spreads the budget (XOM
  16.0 → 15.3%, CVX 9.2 → 8.8%, …).
* Minor: geometric annualisation of means but arithmetic annualisation of covariance. The frontier
  uses a penalty instead of an equality constraint (approximate).

## 8. PyPortfolioOpt conventions (source read 2026-11-08, master branch)
* `BlackLittermanModel(cov, pi=…, P/Q or absolute_views, omega="default"|"idzorek"|array,
  tau=0.05, risk_aversion=1)`; τ must lie in (0, 1].
* `omega="default"` is He-Litterman diag(τPΣP'). `"idzorek"` is the closed form above; a 0%
  confidence becomes ω = 1e6.
* `bl_returns()` uses the gain form. `bl_cov()` returns Σ + M (canonical).
* `bl_weights()` = (δΣ)⁻¹μ_BL using the **prior** Σ, then **normalised to sum to 1**. So δ has no
  effect on the weights, and a negative raw sum would flip signs. `portfolio_performance()` then
  evaluates with Σ + M.
* `market_implied_prior_returns(..., risk_free_rate)` **adds** r_f to Π, making it a total return.
  `market_implied_risk_aversion(prices)` is a historical estimate. `pi="equal"` gives 1/N per asset.
* Edge-case bug: if Σ is singular, `bl_weights()` falls back to `lstsq(self._A, b)`. But
  `self._A` is the K×K matrix PτΣP' + Ω, not δΣ, so the fallback can't work unless K = N.

## 9. Extensions (map, mostly via Meucci and Idzorek)
* Views on covariances/volatilities: Qian & Gorman (2001). Ranking ("A > B > C") views: Almgren &
  Chriss (2006). Least-discrimination alternative: Pezier (2007). Stable (fat-tailed)
  distributions: Giacometti, Bertocchi, Rachev & Fabozzi (2007).
* Meucci: market formulation (2005/2010); Copula Opinion Pooling (2006, non-normal markets);
  **Entropy Pooling** (2008, "fully flexible views": arbitrary views on any features, non-normal,
  multiple users, reuses Monte-Carlo scenarios by reweighting them); views on risk factors (2009).
* Factor views: plain BL can't take views on factor premia directly. Jauk's write-up (linked from
  Wikipedia) uses Kolm & Ritter's factor-space extension for that, with an APT covariance Σ = D + XFX'.
* BL with zero prior mean was used early for *active* management (Meucci).
* Further reading I did not read this session: Walters, *The Black-Litterman Model in Detail*
  (SSRN 1314585); "A Generalized Black–Litterman Model" (Operations Research, doi
  10.1287/opre.2019.1893); "Dynamic Black-Litterman" (Operations Research, doi 10.1287/opre.2024.1010).

## 10. Practitioner checklist
1. One unit everywhere (annual *or* monthly), and **excess** returns for Π, Q and the optimiser.
2. δ from a long-run premium, not a short realised window.
3. Pick a convention (canonical Σ + M vs alternative Σ) and keep it end to end.
4. For every view, compare Q with PΠ first. That difference, not Q, sets the direction of the tilt.
5. Relative-view rows must sum to 0. Choose cap- vs equal-weighting of the legs deliberately.
6. Ω: start from He-Litterman; use Idzorek's confidences for intuition; re-check the *combined*
   tilts, because views interact.
7. Sanity tests: no views reproduces w_mkt (or w_mkt/(1+τ)); 100% confidence makes PΠ_BL = Q;
   assets in no view keep their weights (unconstrained).
8. With constraints, feed (μ_BL, Σ_BL) to a proper optimiser and expect non-view assets to move.
9. Use the gain form `Π + τΣP'(PτΣP'+Ω)⁻¹(Q−PΠ)` (stable, allows Ω = 0).

## Files
* `bl.py`: implementation (prior, Ω recipes, canonical / precision / Meucci posteriors, He-Litterman
  Λ, unconstrained, tangency and exact long-only tangency weights).
* `verify_bl.py`: reproduces Idzorek, He & Litterman, BLP and omartinsky, plus property tests:
  `python -I verify_bl.py <BLP checkout> <omartinsky checkout>`

## Sources
* Wikipedia, [Black–Litterman model](https://en.wikipedia.org/wiki/Black%E2%80%93Litterman_model)
* [dmjz/BLP](https://github.com/dmjz/BLP) · [omartinsky/BlackLitterman](https://github.com/omartinsky/BlackLitterman)
* O. Martinsky, [Portfolio Optimization II: Black-Litterman model](http://web.archive.org/web/20260116163915/https://www.quantandfinancial.com/2013/08/black-litterman.html) (2013, archived)
* T. Idzorek, [A Step-by-Step Guide to the Black-Litterman Model](https://www.cis.upenn.edu/~mkearns/finread/idzorek.pdf) (draft of 2004-07-20)
* A. Meucci, The Black-Litterman Approach: Original Model and Extensions ([SSRN 1117574](https://ssrn.com/abstract=1117574); read via [this mirror](https://cdn.interactiveadvisors.com/19092501/documents/third-party/ssrn-id1117574.pdf))
* [PyPortfolioOpt `black_litterman.py`](https://github.com/robertmartin8/PyPortfolioOpt/blob/master/pypfopt/black_litterman.py)
* J. Jauk, [Portfolio Construction using the Black-Litterman Model and Factors](https://jauk.io/portfolio-construction-using-the-black-litterman-model-and-factors/)
* Founding papers (cited via Wikidata, not read): Black & Litterman (1991) doi 10.3905/jfi.1991.408013;
  (1992) doi 10.2469/faj.v48.n5.28. He & Litterman (1999), [SSRN 334304](https://ssrn.com/abstract=334304).
