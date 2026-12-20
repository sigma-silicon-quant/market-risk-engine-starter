"""M3: delta-normal closed form, EWMA, Monte Carlo normal and Student-t."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from mre.engine import RiskEngine
from mre.var.historical import var_es_from_pnl
from mre.var.montecarlo import cholesky_psd, quantile_se, simulate_moves
from mre.var.parametric import covariance, delta_normal, ewma_weights

pytestmark = pytest.mark.m3

COV = np.array([[4e-4, 1e-4, -2e-6], [1e-4, 2.25e-4, 1e-6], [-2e-6, 1e-6, 4e-8]])
DELTA = np.array([3e6, -1e6, 5e8])


def test_delta_normal_closed_form() -> None:
    sigma = np.sqrt(DELTA @ COV @ DELTA)
    v, e = delta_normal(DELTA, COV, 0.99, 0.975)
    assert v == pytest.approx(norm.ppf(0.99) * sigma, rel=1e-12)
    assert e == pytest.approx(sigma * norm.pdf(norm.ppf(0.975)) / 0.025, rel=1e-12)


def test_es975_close_to_var99_under_normal() -> None:
    # the FRTB calibration: ES 97.5% ~ VaR 99% for a normal
    v, e = delta_normal(DELTA, COV, 0.99, 0.975)
    assert e / v == pytest.approx(2.338 / 2.326, rel=1e-3)


def test_ewma_weights_and_recursion() -> None:
    w = ewma_weights(500, 0.94)
    assert w.sum() == pytest.approx(1.0)
    assert w[-1] > w[-2] > w[0]
    rng = np.random.default_rng(0)
    x = rng.standard_normal((800, 2)) * 0.01
    c = covariance(x, "ewma", 0.94)
    # RiskMetrics recursion from a seed far in the past converges to the same matrix
    s = np.zeros((2, 2))
    for r in x:
        s = 0.94 * s + 0.06 * np.outer(r, r)
    np.testing.assert_allclose(c, s / (1 - 0.94**800), rtol=1e-10)


def test_equal_weight_is_zero_mean_second_moment() -> None:
    x = np.random.default_rng(1).standard_normal((300, 3))
    np.testing.assert_allclose(covariance(x, "equal"), x.T @ x / 300)


def test_mc_normal_converges_to_parametric_for_linear_book() -> None:
    v_cf, _ = delta_normal(DELTA, COV, 0.99, 0.975)
    x = simulate_moves(COV, 400_000, "normal", rng=7)
    pnl = x @ DELTA
    v, _ = var_es_from_pnl(pnl, 0.99, 0.975)
    assert abs(v - v_cf) < 3 * quantile_se(pnl, 0.99)


def test_student_t_has_target_covariance_and_fatter_tails() -> None:
    x = simulate_moves(COV, 400_000, "t", dof=5, rng=8)
    np.testing.assert_allclose(np.cov(x.T, bias=True), COV, rtol=0.05, atol=1e-9)
    n = simulate_moves(COV, 400_000, "normal", rng=8)
    pt, pn = x @ DELTA, n @ DELTA
    assert var_es_from_pnl(pt, 0.999, 0.999)[0] > 1.2 * var_es_from_pnl(pn, 0.999, 0.999)[0]
    assert var_es_from_pnl(pt, 0.95, 0.95)[0] < var_es_from_pnl(pn, 0.95, 0.95)[0]


def test_cholesky_handles_singular_covariance() -> None:
    a = np.array([[1.0, 1.0], [1.0, 1.0]]) * 1e-4
    l_ = cholesky_psd(a)
    np.testing.assert_allclose(l_ @ l_.T, a, atol=1e-12)


def test_mc_is_reproducible(engine: RiskEngine) -> None:
    a = engine.mc("normal", n=5_000, seed=11)
    b = engine.mc("normal", n=5_000, seed=11)
    assert a.var == b.var and a.es == b.es


def test_engine_parametric_matches_closed_form(engine: RiskEngine) -> None:
    d = engine.portfolio.delta_matrix().sum(axis=0)
    sigma = np.sqrt(d @ engine.cov() @ d)
    assert engine.parametric().var == pytest.approx(norm.ppf(0.99) * sigma, rel=1e-12)


@pytest.mark.slow
def test_engine_mc_normal_close_to_parametric(engine: RiskEngine) -> None:
    # full revaluation adds convexity (long option gamma), so allow a few percent
    mc = engine.mc("normal", n=100_000, seed=3)
    assert mc.var == pytest.approx(engine.parametric().var, rel=0.06)
