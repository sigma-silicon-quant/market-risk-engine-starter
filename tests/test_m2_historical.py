"""M2: HS VaR/ES conventions, known distributions, full reval vs sensitivities, 10-day."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm
from scipy.stats import t as student_t

from mre.engine import RiskEngine
from mre.var.historical import es_from_losses, var_es_from_pnl, var_from_losses

pytestmark = pytest.mark.m2


def test_quantile_convention_on_exact_example() -> None:
    losses = np.arange(1.0, 501.0)  # 1..500
    rng = np.random.default_rng(0)
    rng.shuffle(losses)
    assert var_from_losses(losses, 0.99) == 495.0  # 6th largest
    # worst 12.5: 500..489 plus half of 488
    expect = (sum(range(489, 501)) + 0.5 * 488) / 12.5
    assert es_from_losses(losses, 0.975) == pytest.approx(expect)


def test_pnl_sign_convention() -> None:
    pnl = -np.arange(1.0, 101.0)  # all losses
    v, e = var_es_from_pnl(pnl, 0.99, 0.975)
    assert v > 0 and e > 0


@pytest.mark.parametrize("alpha", [0.95, 0.99, 0.975])
def test_hs_matches_normal_quantile_and_es(alpha: float) -> None:
    n = 400_000
    x = np.random.default_rng(1).standard_normal(n)
    q = norm.ppf(alpha)
    se_q = np.sqrt(alpha * (1 - alpha) / n) / norm.pdf(q)
    assert abs(var_from_losses(x, alpha) - q) < 4 * se_q
    es = norm.pdf(q) / (1 - alpha)
    assert es_from_losses(x, alpha) == pytest.approx(es, rel=0.01)


def test_hs_matches_student_t_quantile() -> None:
    dof, n, alpha = 4.0, 400_000, 0.99
    x = student_t.rvs(dof, size=n, random_state=2)
    q = student_t.ppf(alpha, dof)
    se_q = np.sqrt(alpha * (1 - alpha) / n) / student_t.pdf(q, dof)
    assert abs(var_from_losses(x, alpha) - q) < 4 * se_q


def test_es_at_least_var_at_same_confidence() -> None:
    rng = np.random.default_rng(3)
    for n in (250, 500, 1000, 777):
        x = rng.standard_t(3, n)
        for a in (0.95, 0.975, 0.99):
            assert es_from_losses(x, a) >= var_from_losses(x, a)


def test_full_reval_equals_sensitivity_for_linear_book(engine: RiskEngine) -> None:
    mv = engine.moves()
    full = engine.position_pnl(mv)
    sens = engine.portfolio.sensitivity_pnl(mv, gamma=False)
    eq = [i for i, p in enumerate(engine.portfolio.ids) if p.endswith(("_long", "_short"))]
    np.testing.assert_allclose(sens[:, eq], full[:, eq], rtol=1e-12, atol=1e-6)


def test_delta_gamma_beats_delta_for_the_option(engine: RiskEngine) -> None:
    mv = engine.moves()
    j = engine.portfolio.ids.index("SPY_call")
    full = engine.position_pnl(mv)[:, j]
    e_d = engine.portfolio.sensitivity_pnl(mv, gamma=False)[:, j] - full
    e_dg = engine.portfolio.sensitivity_pnl(mv, gamma=True)[:, j] - full
    assert np.sqrt(np.mean(e_dg**2)) < 0.5 * np.sqrt(np.mean(e_d**2))
    # delta-only error grows with the size of the move (missing convexity)
    spy = np.abs(mv[:, engine.factors.index("SPY")])
    big, small = spy > np.quantile(spy, 0.9), spy < np.quantile(spy, 0.5)
    assert np.mean(np.abs(e_d[big])) > 5 * np.mean(np.abs(e_d[small]))


def test_rates_sensitivity_close_to_full_reval(engine: RiskEngine) -> None:
    mv = engine.moves()
    idx = [engine.portfolio.ids.index(p) for p in ("UST_10y", "IRS_5y_payfix")]
    full = engine.position_pnl(mv)[:, idx].sum(axis=1)
    sens = engine.portfolio.sensitivity_pnl(mv)[:, idx].sum(axis=1)
    assert np.max(np.abs(sens - full)) < 0.05 * np.max(np.abs(full))


def test_hs_result_on_fixture(engine: RiskEngine) -> None:
    r = engine.hs()
    assert r.n_scenarios == engine.settings.risk.window
    assert r.var > 0 and r.es > 0
    assert r.pnl is not None and r.pnl.shape == (engine.settings.risk.window,)


def test_overlapping_ten_day_scenario_count(engine: RiskEngine) -> None:
    r = engine.hs(horizon=10)
    assert r.n_scenarios == engine.settings.risk.window - 9


def test_sqrt_ten_vs_overlapping_on_iid_normal() -> None:
    # i.i.d. normal moves: overlapping 10-day quantile ~ sqrt(10) x 1-day
    rng = np.random.default_rng(4)
    x = rng.standard_normal(200_000)
    ten = np.convolve(x, np.ones(10), mode="valid")
    v1, v10 = var_from_losses(x, 0.99), var_from_losses(ten, 0.99)
    assert v10 / v1 == pytest.approx(np.sqrt(10), rel=0.03)


def test_sqrt_ten_understates_with_positive_autocorrelation() -> None:
    rng = np.random.default_rng(5)
    e = rng.standard_normal(200_000)
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, e.size):
        x[i] = 0.3 * x[i - 1] + e[i]
    ten = np.convolve(x, np.ones(10), mode="valid")
    assert var_from_losses(ten, 0.99) > 1.2 * np.sqrt(10) * var_from_losses(x, 0.99)
