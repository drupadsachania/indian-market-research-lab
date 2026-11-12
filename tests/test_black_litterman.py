"""Black-Litterman core against published numbers (Idzorek 2004) and its structural properties.
The full cross-check (49 checks, incl. both reference repos) is in docs/research/."""
import numpy as np
import pytest

from imrl.portfolio import black_litterman as bl

W_MKT = np.array([19.34, 26.13, 12.09, 12.09, 1.34, 1.34, 24.18, 3.49]) / 100
S = np.array([
    [0.001005, 0.001328, -0.000579, -0.000675, 0.000121, 0.000128, -0.000445, -0.000437],
    [0.001328, 0.007277, -0.001307, -0.000610, -0.002237, -0.000989, 0.001442, -0.001535],
    [-0.000579, -0.001307, 0.059852, 0.027588, 0.063497, 0.023036, 0.032967, 0.048039],
    [-0.000675, -0.000610, 0.027588, 0.029609, 0.026572, 0.021465, 0.020697, 0.029854],
    [0.000121, -0.002237, 0.063497, 0.026572, 0.102488, 0.042744, 0.039943, 0.065994],
    [0.000128, -0.000989, 0.023036, 0.021465, 0.042744, 0.032056, 0.019881, 0.032235],
    [-0.000445, 0.001442, 0.032967, 0.020697, 0.039943, 0.019881, 0.028355, 0.035064],
    [-0.000437, -0.001535, 0.048039, 0.029854, 0.065994, 0.032235, 0.035064, 0.079958]])
P = np.array([[0, 0, 0, 0, 0, 0, 1, 0], [-1, 1, 0, 0, 0, 0, 0, 0], [0, 0, .9, -.9, .1, -.1, 0, 0]], float)
Q = np.array([0.0525, 0.0025, 0.02])
TAU = 0.025
LAM = 0.03 / (W_MKT @ S @ W_MKT)
PI = bl.implied_returns(LAM, S, W_MKT)


def test_reverse_optimisation_recovers_market_weights():
    assert np.allclose(bl.mv_weights(PI, S, LAM), W_MKT, atol=1e-12)


def test_idzorek_published_tables():
    # published values are rounded to 0.01%; inputs are rounded too, so allow 1.5 units in the last digit
    mu, _, _ = bl.posterior(PI, S, P, Q, bl.omega_he_litterman(P, S, TAU), TAU)
    w = bl.mv_weights(mu, S, LAM)
    assert np.allclose(100 * PI, [0.08, 0.67, 6.41, 4.08, 7.43, 3.70, 4.80, 6.60], atol=0.015)
    assert np.allclose(100 * mu, [0.07, 0.50, 6.50, 4.32, 7.59, 3.94, 4.93, 6.84], atol=0.015)
    assert np.allclose(100 * w, [29.88, 15.59, 9.35, 14.82, 1.04, 1.65, 27.81, 3.49], atol=0.015)


def test_gain_and_precision_forms_agree():
    Om = bl.omega_he_litterman(P, S, TAU)
    a, Ma, _ = bl.posterior(PI, S, P, Q, Om, TAU)
    b, Mb, _ = bl.posterior_precision_form(PI, S, P, Q, Om, TAU)
    assert np.allclose(a, b, atol=1e-14) and np.allclose(Ma, Mb, atol=1e-14)


def test_tau_cancels_with_he_litterman_omega():
    m1, _, _ = bl.posterior(PI, S, P, Q, bl.omega_he_litterman(P, S, 0.025), 0.025)
    m2, _, _ = bl.posterior(PI, S, P, Q, bl.omega_he_litterman(P, S, 15.0), 15.0)
    assert np.allclose(m1, m2, atol=1e-14)


def test_confidence_limits():
    m0, _, _ = bl.posterior(PI, S, P, Q, np.eye(3) * 1e12, TAU)  # no confidence
    assert np.allclose(m0, PI, atol=1e-8)
    m1, _, _ = bl.posterior(PI, S, P, Q, np.zeros((3, 3)), TAU)   # full confidence
    assert np.allclose(P @ m1, Q, atol=1e-14)


def test_idzorek_confidence_closed_form():
    om = np.diag(bl.omega_idzorek(P, S, TAU, [0.25, 0.5, 0.65]))
    hl = np.diag(bl.omega_he_litterman(P, S, TAU))
    assert np.allclose(om, hl * np.array([3.0, 1.0, 0.35 / 0.65]))
    with pytest.raises(ValueError):
        bl.omega_idzorek(P, S, TAU, [0.0, 0.5, 0.5])


def test_he_litterman_decomposition_only_view_assets_move():
    Om = bl.omega_he_litterman(P[[1]], S, TAU)
    mu, _, Spost = bl.posterior(PI, S, P[[1]], Q[[1]], Om, TAU)
    w = bl.mv_weights(mu, Spost, LAM)
    lam_v = bl.he_litterman_lambda(P[[1]], Q[[1]], S, Om, TAU, LAM, W_MKT)
    assert np.allclose(w, (W_MKT + P[[1]].T @ lam_v) / (1 + TAU), atol=1e-14)
    untouched = [2, 3, 4, 5, 6, 7]
    assert np.allclose(w[untouched], W_MKT[untouched] / (1 + TAU), atol=1e-14)
