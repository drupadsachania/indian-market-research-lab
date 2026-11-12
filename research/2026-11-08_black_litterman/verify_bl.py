"""Reproduce published Black-Litterman numbers with imrl.portfolio.black_litterman and test the
model's properties (49 checks; see docs/research/black_litterman_notes.md).

Usage:  uv run python research/2026-11-08_black_litterman/verify_bl.py <dmjz/BLP checkout> <omartinsky/BlackLitterman checkout>
The repos are only READ as data (CSV files); none of their code is executed.
"""
import csv
import math
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np  # noqa: E402

from imrl.portfolio import black_litterman as bl  # noqa: E402

np.set_printoptions(precision=4, suppress=True, linewidth=140)
RESULTS = []


def check(name, computed, published, tol):
    computed, published = np.atleast_1d(np.asarray(computed, float)), np.atleast_1d(np.asarray(published, float))
    err = float(np.max(np.abs(computed - published)))
    ok = err <= tol
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max|diff| = {err:.3g} (tol {tol:g})")
    if not ok:
        print("         computed :", computed)
        print("         published:", published)
    return ok


def check_in_envelope(name, samples, published, half_unit):
    """PASS if every published (rounded) number is reachable from SOME inputs consistent with the
    paper's rounded inputs: published must lie in [min, max] of the Monte-Carlo outputs, widened by
    the published number's own rounding half-unit."""
    lo, hi = samples.min(axis=0), samples.max(axis=0)
    published = np.asarray(published, float)
    ok = bool(np.all((published >= lo - half_unit) & (published <= hi + half_unit)))
    RESULTS.append(ok)
    width = float(np.max(hi - lo))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: published inside input-rounding envelope (max width {width:.3g})")
    if not ok:
        print("         low      :", lo, "\n         high     :", hi, "\n         published:", published)
    return ok


def table(rows, cols, data, fmt="{:8.2f}"):
    print("    " + " " * 14 + "".join(f"{c:>12}" for c in cols))
    for r, vals in zip(rows, np.asarray(data).T):
        print("    " + f"{r:<14}" + "".join(f"{fmt.format(v):>12}" for v in vals))


def header(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


# ============================================================================ 1. Idzorek (2004)
header("1. Idzorek (2004), 'A step-by-step guide to the Black-Litterman model' - 8 asset classes")
ASSETS = ["US Bonds", "Intl Bonds", "US Lg Growth", "US Lg Value", "US Sm Growth", "US Sm Value", "Intl Dev Eq", "Intl EM Eq"]
W_MKT = np.array([19.34, 26.13, 12.09, 12.09, 1.34, 1.34, 24.18, 3.49]) / 100
S0 = np.array([  # Table 5: covariance matrix of excess returns
    [0.001005, 0.001328, -0.000579, -0.000675, 0.000121, 0.000128, -0.000445, -0.000437],
    [0.001328, 0.007277, -0.001307, -0.000610, -0.002237, -0.000989, 0.001442, -0.001535],
    [-0.000579, -0.001307, 0.059852, 0.027588, 0.063497, 0.023036, 0.032967, 0.048039],
    [-0.000675, -0.000610, 0.027588, 0.029609, 0.026572, 0.021465, 0.020697, 0.029854],
    [0.000121, -0.002237, 0.063497, 0.026572, 0.102488, 0.042744, 0.039943, 0.065994],
    [0.000128, -0.000989, 0.023036, 0.021465, 0.042744, 0.032056, 0.019881, 0.032235],
    [-0.000445, 0.001442, 0.032967, 0.020697, 0.039943, 0.019881, 0.028355, 0.035064],
    [-0.000437, -0.001535, 0.048039, 0.029854, 0.065994, 0.032235, 0.035064, 0.079958]])
assert np.allclose(S0, S0.T)
MU_HIST = np.array([3.15, 1.75, -6.39, -2.86, -6.75, -0.54, -6.75, -5.26]) / 100
MU_GSMI = np.array([0.02, 0.18, 5.57, 3.39, 6.59, 3.16, 3.92, 5.60]) / 100
P = np.array([[0, 0, 0, 0, 0, 0, 1, 0],          # View 1: Intl Dev Eq = 5.25% (absolute)
              [-1, 1, 0, 0, 0, 0, 0, 0],         # View 2: Intl Bonds - US Bonds = 0.25%
              [0, 0, 0.9, -0.9, 0.1, -0.1, 0, 0]], float)  # View 3: growth - value = 2% (cap-weighted)
Q = np.array([5.25, 0.25, 2.0]) / 100
TAU = 0.025
VIEW_ASSET = [6, 1, 2]  # an asset that belongs to each view, used to read off tilt ratios


def idzorek_pipeline(S, w_mkt, mu_hist=MU_HIST, mu_gsmi=MU_GSMI):
    var_m = w_mkt @ S @ w_mkt
    lam = 0.03 / var_m  # 3% market risk premium / market variance
    Pi = bl.implied_returns(lam, S, w_mkt)
    Om = bl.omega_he_litterman(P, S, TAU)
    mu, _, _ = bl.posterior(Pi, S, P, Q, Om, TAU)
    w_hat = bl.mv_weights(mu, S, lam)  # Idzorek optimises with Sigma (not Sigma + M)
    w100 = bl.mv_weights(bl.conditional_mean_full_confidence(Pi, S, P, Q), S, lam)
    conf = (w_hat - w_mkt)[VIEW_ASSET] / (w100 - w_mkt)[VIEW_ASSET]
    r_p, r_b = w_hat @ mu, w_mkt @ Pi  # NB Table 8: portfolio on E[R], benchmark on Pi (= 3.000%)
    v_p, beta = w_hat @ S @ w_hat, (w_hat @ S @ w_mkt) / var_m
    res_r, res_s = r_p - beta * r_b, math.sqrt(v_p - beta**2 * var_m)
    act_r, act_s = r_p - r_b, math.sqrt(res_s**2 + (beta - 1) ** 2 * var_m)
    return dict(lam=lam, var_m=var_m, Pi=Pi, Om=np.diag(Om), mu=mu, w_hat=w_hat, w100=w100, conf=conf,
                vv=bl.view_variances(P, S),
                w_hist=bl.mv_weights(mu_hist, S, lam), w_gsmi=bl.mv_weights(mu_gsmi, S, lam),
                t8_mkt=np.array([var_m, math.sqrt(var_m), r_b / math.sqrt(var_m)]),
                t8_bl=np.array([r_p, v_p, math.sqrt(v_p), beta, res_r, res_s, act_r, act_s,
                                r_p / math.sqrt(v_p), res_r / res_s]))


base = idzorek_pipeline(S0, W_MKT)
print(f"  lambda = 0.03 / {base['var_m']:.6f} = {base['lam']:.4f} (paper: 'approximately 3.07')")
print("  point estimates from the paper's rounded inputs (%):")
table(ASSETS, ["w_mkt", "Pi", "E[R]", "w_hat", "w_100%"],
      100 * np.vstack([W_MKT, base["Pi"], base["mu"], base["w_hat"], base["w100"]]))
print(f"    sum(w_hat) = {base['w_hat'].sum():.2%} (paper 103.63%: absolute view 1 adds unhedged Intl Dev Eq)")
check("implied returns reverse-optimise back to w_mkt exactly", bl.mv_weights(base["Pi"], S0, base["lam"]), W_MKT, 1e-12)

# Monte Carlo over input rounding: Sigma entries +-5e-7, weights +-5e-5 (renormalised), mu inputs +-5e-5
rng = np.random.default_rng(7)
draws = []
for _ in range(4000):
    E = np.triu(rng.uniform(-5e-7, 5e-7, (8, 8)))
    w = W_MKT + rng.uniform(-5e-5, 5e-5, 8)
    draws.append(idzorek_pipeline(S0 + E + np.triu(E, 1).T, w / w.sum(),
                                  MU_HIST + rng.uniform(-5e-5, 5e-5, 8), MU_GSMI + rng.uniform(-5e-5, 5e-5, 8)))
env = {k: np.array([d[k] for d in draws]) for k in draws[0]}
check_in_envelope("Table 1 Pi (%)", 100 * env["Pi"], [0.08, 0.67, 6.41, 4.08, 7.43, 3.70, 4.80, 6.60], 0.005)
check_in_envelope("Table 4 view variances (%)", 100 * env["vv"], [2.836, 0.563, 3.462], 0.0005)
check_in_envelope("Formula 8 Omega", env["Om"], [0.000709, 0.000141, 0.000866], 5e-7)
check_in_envelope("Table 6 E[R] (%)", 100 * env["mu"], [0.07, 0.50, 6.50, 4.32, 7.59, 3.94, 4.93, 6.84], 0.005)
check_in_envelope("Table 6 w_hat (%)", 100 * env["w_hat"], [29.88, 15.59, 9.35, 14.82, 1.04, 1.65, 27.81, 3.49], 0.005)
check_in_envelope("Table 7 w_100% (%)", 100 * env["w100"], [43.82, 1.65, 3.81, 20.37, 0.42, 2.26, 35.21, 3.49], 0.005)
check_in_envelope("Table 7 implied confidence v1,v2,v3 (%)", 100 * env["conf"], [32.94, 43.06, 33.02], 0.005)
check_in_envelope("Table 8 market var, sd, Sharpe", env["t8_mkt"], [0.00979, 0.09893, 0.3033],
                  np.array([5e-6, 5e-6, 5e-5]))
check_in_envelope("Table 8 BL ret,var,sd,beta,resid r/s,active r/s,Sharpe,IR", env["t8_bl"],
                  [0.03101, 0.01012, 0.10058, 1.01256, 0.00063, 0.00904, 0.00101, 0.00913, 0.3083, 0.0699],
                  np.array([5e-6, 5e-6, 5e-6, 5e-6, 5e-6, 5e-6, 5e-6, 5e-6, 5e-5, 5e-5]))
check_in_envelope("Table 2 w from CAPM-GSMI returns (%)", 100 * env["w_gsmi"],
                  [21.33, 5.19, 10.80, 10.82, 3.73, -0.49, 17.10, 2.14], 0.005)
check_in_envelope("Table 2 w from historical means (%)", 100 * env["w_hist"],
                  [1144.32, -104.59, 54.99, -5.29, -60.52, 81.47, -104.36, 14.59], 0.005)
lo, hi = 100 * env["w_hist"].min(0), 100 * env["w_hist"].max(0)
print(f"    MVO input sensitivity: rounding the inputs to 0.01% leaves the US Bonds weight anywhere in "
      f"[{lo[0]:.0f}%, {hi[0]:.0f}%]")
print(f"    corr(GSMI returns, Pi) = {np.corrcoef(MU_GSMI, base['Pi'])[0, 1]:.1%} (paper 99.8%), "
      f"yet corr(resulting weights, w_mkt) = {np.corrcoef(base['w_gsmi'], W_MKT)[0, 1]:.0%} (paper 66%)")

# Section 3.2: Idzorek's confidence method; closed form vs. his numerical least-squares procedure
Pi0, lam0 = base["Pi"], base["lam"]
CONF = np.array([0.25, 0.50, 0.65])


def isolated_full_tilt(k):
    p, q = P[k:k + 1], Q[k:k + 1]
    return bl.mv_weights(bl.conditional_mean_full_confidence(Pi0, S0, p, q), S0, lam0) - W_MKT


def idzorek_numeric_omega(k):
    p, q = P[k:k + 1], Q[k:k + 1]
    target = W_MKT + CONF[k] * isolated_full_tilt(k)

    def f(log_om):
        m, _, _ = bl.posterior(Pi0, S0, p, q, np.array([[math.exp(log_om)]]), TAU)
        return float(np.sum((target - bl.mv_weights(m, S0, lam0)) ** 2))
    a, b, g = math.log(1e-12), math.log(10.0), (math.sqrt(5) - 1) / 2  # golden-section search
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(300):
        if f(c) < f(d):
            b, d = d, c
            c = b - g * (b - a)
        else:
            a, c = c, d
            d = a + g * (b - a)
    return math.exp((a + b) / 2)


om_num = np.array([idzorek_numeric_omega(k) for k in range(3)])
om_closed = np.diag(bl.omega_idzorek(P, S0, TAU, CONF))
print(f"\n  Idzorek's method, confidences 25/50/65%: omega = {om_closed} (closed form)")
check("closed form (1-c)/c * tau p S p' == Idzorek's numerical calibration (ratio)", om_num / om_closed, np.ones(3), 1e-6)
mu_c, _, _ = bl.posterior(Pi0, S0, P, Q, np.diag(om_closed), TAU)
w_c = bl.mv_weights(mu_c, S0, lam0)
target_sum = sum(CONF[k] * isolated_full_tilt(k) for k in range(3))
print("    resulting E[R] (%):", np.round(100 * mu_c, 2), "\n    resulting w (%):   ", np.round(100 * w_c, 2))
print("    tilt achieved vs. sum of per-view targets (pp):", np.round(100 * (w_c - W_MKT), 2), "vs",
      np.round(100 * target_sum, 2))
print("    Table-7 style implied confidence after combining:",
      np.round(100 * (w_c - W_MKT)[VIEW_ASSET] / (base["w100"] - W_MKT)[VIEW_ASSET], 1), "% (asked 25/50/65)")

# ============================================================================ 2. He & Litterman (1999)
header("2. He & Litterman (1999) seven-country example (inputs as widely reproduced; original PDF not fetched)")
HL = ["Australia", "Canada", "France", "Germany", "Japan", "UK", "USA"]
corr = np.array([[1.000, 0.488, 0.478, 0.515, 0.439, 0.512, 0.491],
                 [0.488, 1.000, 0.664, 0.655, 0.310, 0.608, 0.779],
                 [0.478, 0.664, 1.000, 0.861, 0.355, 0.783, 0.668],
                 [0.515, 0.655, 0.861, 1.000, 0.354, 0.777, 0.653],
                 [0.439, 0.310, 0.355, 0.354, 1.000, 0.405, 0.306],
                 [0.512, 0.608, 0.783, 0.777, 0.405, 1.000, 0.652],
                 [0.491, 0.779, 0.668, 0.653, 0.306, 0.652, 1.000]])
sd = np.array([16.0, 20.3, 24.8, 27.1, 21.0, 20.0, 18.7]) / 100
Sh = corr * np.outer(sd, sd)
w_eq = np.array([1.6, 2.2, 5.2, 5.5, 11.6, 12.4, 61.5]) / 100
delta, tau_h = 2.5, 0.05
Pi_h = bl.implied_returns(delta, Sh, w_eq)
check("equilibrium returns Pi (%), validates the inputs", np.round(100 * Pi_h, 1), [3.9, 6.9, 8.4, 9.0, 4.3, 6.8, 7.6], 0.051)
Ph = np.array([[0, 0, -0.295, 1, 0, -0.705, 0],  # Germany vs cap-weighted France+UK: +5%
               [0, 1, 0, 0, 0, 0, -1]], float)     # Canada vs USA: +3%
Qh = np.array([0.05, 0.03])
cols, data = ["w_eq", "Pi"], [w_eq, Pi_h]
for label, rows in (("1 view", [0]), ("2 views", [0, 1])):
    p, q = Ph[rows], Qh[rows]
    Om_h = bl.omega_he_litterman(p, Sh, tau_h)
    mu_h, M_h, Spost_h = bl.posterior(Pi_h, Sh, p, q, Om_h, tau_h)
    w_star = bl.mv_weights(mu_h, Spost_h, delta)  # canonical: optimise with Sigma + M
    Lam = bl.he_litterman_lambda(p, q, Sh, Om_h, tau_h, delta, w_eq)
    cols += [f"mu {label}", f"w* {label}"]
    data += [mu_h, w_star]
    print(f"  {label}: Lambda = {np.round(Lam, 3)}")
    check(f"  {label}: w* = (w_eq + P'Lambda)/(1+tau) with the derived Lambda formula", w_star,
          (w_eq + p.T @ Lam) / (1 + tau_h), 1e-12)
    if len(rows) == 1:
        check("  1 view, omega = p(tau S)p': posterior view return is exactly halfway between prior and view",
              p @ mu_h, (p @ Pi_h + q) / 2, 1e-15)
table(HL, cols, 100 * np.vstack(data), fmt="{:7.1f}")
print("    (the 2-view weights match the figures usually quoted from the paper: CAN 41.9, GER 33.6, FRA -3.4, UK -8.2)")
print("    assets in no view (Australia, Japan) sit at exactly w_eq/(1+tau):",
      np.round(100 * w_star[[0, 4]], 3), "=", np.round(100 * w_eq[[0, 4]] / (1 + tau_h), 3))

# ============================================================================ 3. dmjz/BLP
header("3. dmjz/BLP: reproduce example_output.csv and the readme")
blp_dir, om_dir = sys.argv[1], sys.argv[2]
cols3 = ["US Equity", "Foreign EQ", "Emerging EQ"]
with open(os.path.join(blp_dir, "example_returndata.csv"), newline="") as fh:
    X = np.array([[float(r[c]) for c in cols3] for r in csv.DictReader(fh)])
Sb = np.cov(X, rowvar=False)  # pandas DataFrame.cov() also uses ddof=1
check("prior covariance == example_output.csv",
      Sb[0], [0.0018456618127699422, 0.0015985993931319764, 0.0020310012027971347], 1e-15)
wb = np.array([0.5, 0.4, 0.1])
Pib = bl.implied_returns(3.0, Sb, wb)
check("prior returns == example_output.csv", Pib, [0.005296112351752426, 0.006041460231117599, 0.00723321321179707], 1e-15)
print(f"    data are MONTHLY ({len(X)} months): Pi ~ {np.round(1200 * Pib, 1)}%/yr, but the views are 1.5% and 3% "
      f"per month (~18% and ~36%/yr)")
CSV = {  # model -> (tau, tauv, P, Q, posterior returns, SLSQP weights, (ret, sd, sharpe)) from example_output.csv
    1: (0.1, 0.1, [[1, 0, 0], [0, 1, -1]], [0.015, 0.03],
        [0.008409380129106142, 0.012111442370976302, -0.0015206556410353109],
        [0.779893887627122, 1.404566738759501, -1.1844606263866229],
        (0.025370910007197718, 0.06393843931000734, 0.39680214720578555)),
    2: (0.1, 0.01, [[1, 0, 0], [0, 1, -1]], [0.015, 0.03],
        [0.013508831201501184, 0.019653640508822238, -0.007193153624281214],
        [0.875987918922361, 1.4984601011866006, -1.3744480201089615],
        (0.051170384834044236, 0.06836021260660521, 0.7485404577150183)),
    3: (0.1, 0.01, [[1, -1, 0], [0, 0, 1]], [0.02, 0.015],
        [0.015864339391945002, -0.0021515650504243256, 0.01369284731285468],
        [3.350657691673423, -2.9285817531522667, 0.5779240614788436],
        (0.06737043088658566, 0.10778684742923515, 0.6250338746646811))}


def stats(w, mu, Sg):
    return np.array([w @ mu, math.sqrt(w @ Sg @ w), (w @ mu) / math.sqrt(w @ Sg @ w)])


for k, (t, tv, p, q, mu_pub, w_pub, st_pub) in CSV.items():
    p, q, w_pub = np.array(p, float), np.array(q), np.array(w_pub)
    Om_b = np.diag(tv * bl.view_variances(p, Sb))  # BLP: Omega = tauv * diag(P Sigma P')
    mu_b, _, Spost_b = bl.posterior(Pib, Sb, p, q, Om_b, t)
    w_exact = bl.tangency(mu_b, Spost_b)
    print(f"  model {k} (tau={t}, tauv={tv}):")
    check("    posterior returns", mu_b, mu_pub, 1e-15)
    check("    their weights under my posterior give their (ret, sd, Sharpe)", stats(w_pub, mu_b, Spost_b), st_pub, 1e-14)
    gain = stats(w_exact, mu_b, Spost_b)[2] - st_pub[2]
    print(f"    exact tangency {np.round(w_exact, 4)} vs SLSQP {np.round(w_pub, 4)}: Sharpe gain {gain:.1e} "
          f"({'>= 0, SLSQP stopped early' if gain >= 0 else 'NEGATIVE?!'})")
    RESULTS.append(gain >= 0)
# readme block was written 2018-10-28, BEFORE the 2018-11-09 fix -> test the pre-fix formulas
p, q, t = np.array([[1, 0, 0], [0, 1, -1]], float), np.array([0.015, 0.03]), 0.1
Om_full = 0.1 * p @ Sb @ p.T                     # pre-fix: full (non-diagonal) Omega
mu_old = Pib + t * Sb @ p.T @ np.linalg.solve(p @ Sb @ p.T + Om_full, q - p @ Pib)  # pre-fix: tau missing in bracket
_, _, Spost_old = bl.posterior(Pib, Sb, p, q, Om_full, t)
print("  readme.md 'model results' vs the PRE-fix code:")
check("    readme posterior returns", mu_old, [0.00617828, 0.00746541, 0.00582155], 6e-9)
check("    readme posterior covariance", Spost_old.ravel(),
      np.array([[0.00193794, 0.00167853, 0.00213255], [0.00167853, 0.00260806, 0.00256085],
                [0.00213255, 0.00256085, 0.00465072]]).ravel(), 6e-9)
check("    readme weights give readme (ret, sd, Sharpe)",
      stats(np.array([0.6264713805169178, 0.7083398924977391, -0.33481127301465685]), mu_old, Spost_old),
      (0.0072094451581498666, 0.044395302498840196, 0.16239207196162725), 1e-14)

# ============================================================================ 4. omartinsky/BlackLitterman
header("4. omartinsky/BlackLitterman: recompute the case study, expose the notebook bug")
SYMS = ["XOM", "AAPL", "MSFT", "JNJ", "GE", "GOOG", "CVX", "PG", "WFC"]
caps = np.array([403.02, 392.90, 283.60, 243.17, 236.79, 292.72, 231.03, 214.99, 218.79]) * 1e9
prices = []
for s in SYMS:
    with open(os.path.join(om_dir, "data", f"{s}.csv"), newline="") as fh:
        prices.append([float(r["close"]) for r in csv.DictReader(fh)][-500:])
rets = np.array(prices)[:, 1:] / np.array(prices)[:, :-1] - 1
R = (1 + rets.mean(axis=1)) ** 250 - 1  # notebook: geometric annualisation of the mean...
C = np.cov(rets) * 250                  # ...but arithmetic annualisation of the covariance
W = caps / caps.sum()
rf = 0.015
check("historical returns R == notebook output", R,
      [0.072993, 0.129536, 0.172047, 0.143764, 0.140385, 0.331958, 0.092131, 0.112222, 0.268935], 6e-7)
check("cov diagonal == notebook output", np.diag(C),
      [0.039015, 0.091844, 0.051014, 0.019456, 0.059233, 0.066899, 0.050857, 0.025152, 0.089826], 6e-7)
lmb = (W @ R - rf) / (W @ C @ W)
Pi_o = lmb * C @ W
print(f"  lambda = {lmb:.3f}, backed out of 2 years of realised market return ({W @ R:.1%}), not a long-run premium")
check("blog 'pi' column == Pi + rf (i.e. TOTAL returns, despite being labelled excess)", np.round(100 * (Pi_o + rf), 1),
      [15.6, 17.9, 15.2, 9.9, 17.9, 16.5, 17.3, 9.4, 21.8], 0.051)
Po = np.zeros((2, 9))
Po[0, SYMS.index("MSFT")], Po[0, SYMS.index("GE")] = 1, -1    # MSFT beats GE by 2%
Po[1, SYMS.index("AAPL")], Po[1, SYMS.index("JNJ")] = -1, 1   # AAPL lags JNJ by 2%
Qo, t_o = np.array([0.02, 0.02]), 0.025
Pi_adj, _, _ = bl.posterior(Pi_o, C, Po, Qo, t_o * Po @ C @ Po.T, t_o)  # notebook: FULL Omega = tau P C P'
check("blog 'pi prime' column == Pi_adj + rf", np.round(100 * (Pi_adj + rf), 1),
      [14.9, 13.1, 15.7, 10.1, 16.1, 15.2, 16.4, 9.2, 20.5], 0.051)
W_bl = bl.tangency_long_only(Pi_adj, C)
check("blog BL weights W' (%) == exact long-only max-Sharpe on Pi_adj", np.round(100 * W_bl, 1),
      [15.3, 3.3, 22.6, 21.9, 0.0, 11.6, 8.8, 8.4, 8.2], 0.051)
check("committed notebook optimises Pi (not Pi_adj): result is just W", bl.tangency_long_only(Pi_o, C), W, 1e-12)
W_free = bl.tangency(Pi_adj, C)
in_view = np.abs(Po).sum(axis=0) > 0
check("shorting allowed: assets in no view keep exact market weights", W_free[~in_view], W[~in_view], 1e-12)
print("    unconstrained BL weights (%):", dict(zip(SYMS, np.round(100 * W_free, 1).tolist())),
      "\n    -> GE wants to be short; the long-only bound binds, so the budget is re-spread over the other names")
spread_prior, spread_post = Po @ Pi_o, Po @ Pi_adj
check("full Omega = tau P C P' puts every view exactly halfway", spread_post, (spread_prior + Qo) / 2, 1e-12)
print(f"    MSFT-GE spread: prior {spread_prior[0]:+.2%}, view +2.00%, posterior {spread_post[0]:+.2%}"
      " (MSFT still trails GE; the blog reads it as +0.4%)")
Pi_adj_t1, _, _ = bl.posterior(Pi_o, C, Po, Qo, 1.0 * Po @ C @ Po.T, 1.0)
check("tau cancels from mu_BL when Omega is proportional to tau (tau=0.025 vs 1)", Pi_adj_t1, Pi_adj, 1e-12)

# ============================================================================ 5. properties
header("5. Structural properties (Idzorek data)")
Om0 = bl.omega_he_litterman(P, S0, TAU)
mu_a, M_a, _ = bl.posterior(Pi0, S0, P, Q, Om0, TAU)
mu_b2, M_b2, _ = bl.posterior_precision_form(Pi0, S0, P, Q, Om0, TAU)
check("gain form == precision (Bayes) form: mean and covariance", np.r_[mu_a, M_a.ravel()], np.r_[mu_b2, M_b2.ravel()], 1e-12)
Xg = np.vstack([np.eye(8), P])  # Theil mixed estimation: stack prior 'observations' and views, run GLS
Vg = np.block([[TAU * S0, np.zeros((8, 3))], [np.zeros((3, 8)), Om0]])
iV = np.linalg.inv(Vg)
check("GLS on stacked [Pi; Q] == BL posterior mean", np.linalg.solve(Xg.T @ iV @ Xg, Xg.T @ iV @ np.r_[Pi0, Q]), mu_a, 1e-12)
for t2 in (0.001, 15.0):
    m2, _, _ = bl.posterior(Pi0, S0, P, Q, bl.omega_he_litterman(P, S0, t2), t2)
    check(f"He-Litterman Omega: E[R] identical at tau={t2} (Idzorek's 0.025 -> 15 claim)", m2, mu_a, 1e-12)
m_nv, _, Sp_nv = bl.posterior(Pi0, S0, P, Q, np.eye(3) * 1e12, TAU)
check("no confidence: mu -> Pi; canonical weights -> w_mkt/(1+tau)",
      np.r_[m_nv, bl.mv_weights(m_nv, Sp_nv, lam0)], np.r_[Pi0, W_MKT / (1 + TAU)], 1e-7)
m_full, _, Sc0 = bl.posterior(Pi0, S0, P, Q, np.zeros((3, 3)), TAU)
check("full confidence (Omega=0): mu = Pi + S P'(P S P')^-1 (Q - P Pi) for any tau, views hold exactly",
      np.r_[m_full, P @ m_full], np.r_[bl.conditional_mean_full_confidence(Pi0, S0, P, Q), Q], 1e-12)
print(f"    canonical BL at Omega=0 still has view-portfolio variance diag(P(S+M)P') = {np.diag(P @ Sc0 @ P.T)}")
mm, Sm = bl.posterior_market(Pi0, S0, P, Q, np.eye(3) * 1e12)
check("Meucci market form, Omega -> inf: exactly N(Pi, Sigma), no (1+tau) inflation",
      np.r_[mm, Sm.ravel()], np.r_[Pi0, S0.ravel()], 1e-7)
_, Sm0 = bl.posterior_market(Pi0, S0, P, Q, np.zeros((3, 3)))
check("Meucci market form, Omega -> 0: view portfolios become riskless (scenario analysis)", P @ Sm0 @ P.T,
      np.zeros((3, 3)), 1e-15)
p1, q1 = P[[0]], P[[0]] @ Pi0  # a 'neutral' view equal to what the prior already implies
Om1 = bl.omega_he_litterman(p1, S0, TAU)
mn, _, _ = bl.posterior(Pi0, S0, p1, q1, Om1, TAU)
check("neutral view (Q = P Pi): mean unchanged and zero tilt in the alternative model",
      np.r_[mn, bl.mv_weights(mn, S0, lam0)], np.r_[Pi0, W_MKT], 1e-12)
print(f"    ...but canonical Lambda = {bl.he_litterman_lambda(p1, q1, S0, Om1, TAU, lam0, W_MKT)[0]:.4f} != 0: "
      "the view lowers estimation risk on its portfolio, so the canonical optimum holds more of it")

print("\n" + "=" * 100)
print(f"{sum(RESULTS)}/{len(RESULTS)} checks passed")
sys.exit(0 if all(RESULTS) else 1)
