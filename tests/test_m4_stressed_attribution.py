"""M4: stressed-window search and VaR attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mre.engine import RiskEngine
from mre.var.attribution import component_var, incremental_var_hs, standalone_var
from mre.var.historical import var_from_losses
from mre.var.stressed import find_stressed_window, rolling_var

pytestmark = pytest.mark.m4


def test_rolling_var_matches_direct() -> None:
    x = np.random.default_rng(0).standard_normal(400)
    rv = rolling_var(x, 100, 0.99)
    assert rv.size == 301
    for i in (0, 57, 300):
        assert rv[i] == var_from_losses(-x[i : i + 100], 0.99)


def test_stressed_window_found_on_regime_switch() -> None:
    rng = np.random.default_rng(1)
    pnl = rng.standard_normal(2000)
    pnl[1200:1450] *= 4.0  # a 250-day stress regime
    dates = pd.bdate_range("2010-01-01", periods=2000)
    s = find_stressed_window(pnl, dates, 250, 0.99, 0.975)
    start = dates.get_loc(s.start)
    assert abs(start - 1200) <= 40
    assert s.var > 3 * var_from_losses(-pnl[:1000], 0.99)


def test_engine_stressed_window_contains_2008_crisis(engine: RiskEngine) -> None:
    s = engine.stressed()
    assert s.start <= pd.Timestamp("2008-10-15") <= s.end
    assert s.var > engine.hs().var


def test_euler_components_sum_exactly(engine: RiskEngine) -> None:
    dm = engine.portfolio.delta_matrix()
    cov = engine.cov()
    comp = component_var(dm, cov, 0.99)
    total = engine.parametric().var
    assert abs(comp.sum() - total) < 1e-8 * total


def test_components_random_book() -> None:
    rng = np.random.default_rng(2)
    a = rng.standard_normal((6, 6))
    cov = a @ a.T * 1e-4
    dm = rng.standard_normal((5, 6)) * 1e5
    comp = component_var(dm, cov, 0.99)
    d = dm.sum(axis=0)
    assert comp.sum() == pytest.approx(2.3263478740 * np.sqrt(d @ cov @ d), rel=1e-9)


def test_hedge_has_negative_component_and_diversification() -> None:
    cov = np.array([[1e-4, 0.9e-4], [0.9e-4, 1e-4]])
    dm = np.array([[1e6, 0.0], [0.0, -0.5e6]])
    comp = component_var(dm, cov, 0.99)
    assert comp[0] > 0 > comp[1]
    assert standalone_var(dm, cov, 0.99).sum() > comp.sum()


def test_incremental_var_by_removal() -> None:
    rng = np.random.default_rng(3)
    p = rng.standard_normal((500, 3)) * [1.0, 2.0, 0.5]
    inc = incremental_var_hs(p, 0.99)
    base = var_from_losses(-p.sum(1), 0.99)
    assert inc[1] == pytest.approx(base - var_from_losses(-(p[:, 0] + p[:, 2]), 0.99))


def test_engine_attribution_shapes(engine: RiskEngine) -> None:
    a = engine.attribution()
    assert len(a.ids) == len(a.component) == len(a.incremental_hs) == len(engine.portfolio)
    assert np.max(np.abs(a.component)) < 0.5 * a.total_parametric  # no position dominates
