"""M1: data alignment, shift conventions, curve, pricers and valuation round-trips."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from mre.curve import Curve
from mre.data.align import align_sources
from mre.data.calendars import bond_days, equity_days
from mre.data.synthetic import generate_raw
from mre.engine import RiskEngine
from mre.pricers.black_scholes import bs_greeks, bs_price
from mre.pricers.bond import analytic_dv01, bond_cashflows, bond_price
from mre.pricers.schedule import remaining_schedule
from mre.pricers.swap import swap_par_rate, swap_pv
from mre.riskfactors import FactorSet, apply_moves, compute_moves

pytestmark = pytest.mark.m1


# ------------------------------------------------------------------ alignment
def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    eq_days = pd.to_datetime(
        [
            "2024-10-11",
            "2024-10-14",
            "2024-10-15",
            "2024-10-16",
            "2024-10-17",
            "2024-10-18",
            "2024-10-21",
            "2024-10-22",
        ]
    )
    eq = pd.DataFrame({"SPY": np.arange(8, dtype=float) + 100}, index=eq_days)
    # 2024-10-14 Columbus Day: no FRED value; 10-17..10-21 a 3-day outage (NaN)
    rt_days = pd.to_datetime(
        [
            "2024-10-11",
            "2024-10-15",
            "2024-10-16",
            "2024-10-17",
            "2024-10-18",
            "2024-10-21",
            "2024-10-22",
        ]
    )
    rt = pd.DataFrame({"DGS10": [4.10, 4.05, 4.00, np.nan, np.nan, np.nan, 4.20]}, index=rt_days)
    return eq, rt


def test_holiday_forward_filled_and_converted_to_decimal() -> None:
    eq, rt = _frames()
    lv, rep = align_sources(eq, rt, max_ffill=2)
    assert lv.loc["2024-10-14", "DGS10"] == pytest.approx(0.0410)  # carried from Friday
    assert lv.loc["2024-10-11", "DGS10"] == pytest.approx(0.0410)
    assert rep.n_rate_filled >= 1


def test_gap_longer_than_limit_is_dropped_not_filled() -> None:
    eq, rt = _frames()
    lv, rep = align_sources(eq, rt, max_ffill=2)
    assert pd.Timestamp("2024-10-17") in lv.index
    assert pd.Timestamp("2024-10-18") in lv.index
    assert pd.Timestamp("2024-10-21") not in lv.index  # third missing day
    assert rep.n_dropped == 1


def test_rate_only_days_dropped_and_equity_never_filled() -> None:
    eq, rt = _frames()
    rt.loc[pd.Timestamp("2024-10-19")] = [4.3]  # a Saturday-like rate-only day
    eq.loc["2024-10-16", "SPY"] = np.nan
    lv, _ = align_sources(eq, rt.sort_index(), max_ffill=2)
    assert pd.Timestamp("2024-10-19") not in lv.index
    assert pd.Timestamp("2024-10-16") not in lv.index


@pytest.mark.provided
def test_calendars_differ_where_they_should() -> None:
    eqd = equity_days(dt.date(2024, 1, 1), dt.date(2024, 12, 31))
    bd = bond_days(dt.date(2024, 1, 1), dt.date(2024, 12, 31))
    assert pd.Timestamp("2024-03-29") not in eqd and pd.Timestamp("2024-03-29") in bd  # Good Fri
    assert pd.Timestamp("2024-10-14") in eqd and pd.Timestamp("2024-10-14") not in bd  # Columbus


@pytest.mark.provided
def test_synthetic_generator_is_deterministic() -> None:
    a, b = generate_raw(dt.date(2020, 1, 1), dt.date(2020, 6, 30), seed=1)
    c, d = generate_raw(dt.date(2020, 1, 1), dt.date(2020, 6, 30), seed=1)
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b, d)


# ----------------------------------------------------------- shift conventions
@pytest.mark.provided
def test_shift_types() -> None:
    fs = FactorSet.default()
    shifts = {f.name: f.shift for f in fs.factors}
    assert shifts["SPY"] == "log" and shifts["VIX"] == "log" and shifts["DGS10"] == "absolute"


def test_moves_round_trip() -> None:
    fs = FactorSet.default()
    rng = np.random.default_rng(0)
    lv = np.abs(rng.normal(100, 5, (6, len(fs))))
    lv[:, fs.rate_idx] = rng.normal(0.03, 0.01, (6, len(fs.rate_idx)))  # can be any sign
    mv = compute_moves(lv, fs.log_mask)
    back = apply_moves(lv[0], mv[:1], fs.log_mask)[0]
    np.testing.assert_allclose(back, lv[1], rtol=1e-12, atol=1e-15)


def test_absolute_shift_works_through_zero_and_negative_rates() -> None:
    fs = FactorSet.default()
    st = np.ones(len(fs))
    st[fs.rate_idx] = 0.0005
    mv = np.zeros((1, len(fs)))
    mv[0, fs.rate_idx] = -0.0010
    out = apply_moves(st, mv, fs.log_mask)
    np.testing.assert_allclose(out[0, fs.rate_idx], -0.0005)


def test_overlapping_moves_sum_daily_moves() -> None:
    fs = FactorSet.default()
    rng = np.random.default_rng(1)
    lv = np.exp(rng.normal(0, 0.01, (30, len(fs))).cumsum(axis=0))
    d1 = compute_moves(lv, fs.log_mask, 1)
    d10 = compute_moves(lv, fs.log_mask, 10)
    assert d10.shape[0] == 20
    np.testing.assert_allclose(d10[0], d1[:10].sum(axis=0), rtol=1e-12)


# -------------------------------------------------------------------- curve
def test_par_bonds_reprice_to_one() -> None:
    par = np.array([0.04, 0.042, 0.045, 0.047, 0.05])
    c = Curve.from_par_yields(par)
    for t, y in zip((1, 2, 5, 10, 30), par, strict=True):
        times = np.arange(1, 2 * t + 1) * 0.5
        cf = np.full(times.size, y / 2)
        cf[-1] += 1
        assert bond_price(c, times, cf)[0] == pytest.approx(1.0, abs=1e-12)


def test_flat_par_curve_gives_flat_zeros() -> None:
    y = 0.05
    c = Curve.from_par_yields(np.full(5, y))
    # semi-annual par y = semi-annual zero y -> continuous 2 ln(1 + y/2)
    np.testing.assert_allclose(c.zeros, 2 * np.log1p(y / 2), atol=1e-12)


def test_curve_is_vectorised_over_scenarios() -> None:
    par = np.array([[0.04, 0.042, 0.045, 0.047, 0.05], [0.01, 0.012, 0.015, 0.02, 0.025]])
    both = Curve.from_par_yields(par)
    one = Curve.from_par_yields(par[1])
    np.testing.assert_allclose(both.zeros[1], one.zeros[0])


# -------------------------------------------------------------------- pricers
def test_bs_matches_textbook_value() -> None:
    # Hull: S=K=100, T=1, r=5%, q=0, vol=20% -> call 10.4506, put 5.5735
    assert float(bs_price(np.array(100.0), 100, 1.0, 0.05, 0.0, 0.2)) == pytest.approx(
        10.4506, abs=1e-4
    )
    assert float(bs_price(np.array(100.0), 100, 1.0, 0.05, 0.0, 0.2, call=False)) == pytest.approx(
        5.5735, abs=1e-4
    )


def test_bs_closed_form_and_greeks_by_finite_difference() -> None:
    s, k, t, r, q, v = 680.0, 700.0, 0.47, 0.035, 0.013, 0.18
    d1 = (np.log(s / k) + (r - q + 0.5 * v * v) * t) / (v * np.sqrt(t))
    d2 = d1 - v * np.sqrt(t)
    cf = s * np.exp(-q * t) * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)
    assert float(bs_price(np.array(s), k, t, r, q, v)) == pytest.approx(cf, rel=1e-12)
    g = bs_greeks(np.array(s), k, t, r, q, np.array(v))
    h = 0.01

    def p(s_: float, v_: float = v) -> float:
        return float(bs_price(np.array(s_), k, t, r, q, v_))

    assert float(g.delta) == pytest.approx((p(s + h) - p(s - h)) / (2 * h), rel=1e-6)
    assert float(g.gamma) == pytest.approx((p(s + h) - 2 * p(s) + p(s - h)) / h**2, rel=1e-4)
    assert float(g.vega) == pytest.approx((p(s, v + 1e-5) - p(s, v - 1e-5)) / 2e-5, rel=1e-6)


def test_bond_dv01_bump_matches_analytic() -> None:
    c = Curve.from_par_yields(np.array([0.034, 0.035, 0.036, 0.037, 0.039]))
    t, cf = bond_cashflows(dt.date(2025, 12, 31), dt.date(2035, 11, 15), 0.0425, 1e7)
    bump = (bond_price(c.shifted(1e-4), t, cf) - bond_price(c.shifted(-1e-4), t, cf))[0] / 2
    assert bump == pytest.approx(analytic_dv01(c, t, cf)[0], rel=1e-6)
    assert bump < 0


def test_swap_at_par_is_worth_zero_and_pay_fixed_gains_when_rates_rise() -> None:
    c = Curve.from_par_yields(np.array([0.034, 0.035, 0.036, 0.037, 0.039]))
    t = remaining_schedule(dt.date(2025, 12, 31), dt.date(2030, 12, 31), 6)
    k = float(swap_par_rate(c, t)[0])
    assert swap_pv(c, t, k, 1e7)[0] == pytest.approx(0.0, abs=1e-6)
    assert swap_pv(c.shifted(1e-4), t, k, 1e7)[0] > 0
    assert swap_pv(c, t, k, 1e7, pay_fixed=False)[0] == pytest.approx(0.0, abs=1e-6)


def test_swap_dv01_bump_matches_analytic() -> None:
    c = Curve.from_par_yields(np.array([0.034, 0.035, 0.036, 0.037, 0.039]))
    t = remaining_schedule(dt.date(2025, 12, 31), dt.date(2030, 12, 31), 6)
    k, n = 0.036, 1e7
    bump = (swap_pv(c.shifted(1e-4), t, k, n) - swap_pv(c.shifted(-1e-4), t, k, n))[0] / 2
    df = c.discount(t)[0]
    ana = n * (t[-1] * df[-1] + k * np.sum(0.5 * t * df)) * 1e-4
    assert bump == pytest.approx(ana, rel=1e-6)


# ----------------------------------------------------------------- portfolio
def test_valuation_round_trip_on_fixture(engine: RiskEngine) -> None:
    pf = engine.portfolio
    v0 = pf.values(engine.state[None, :])[0]
    notional = {p.id: getattr(p, "notional", None) for p in engine.spec.positions}
    for pid, v in zip(pf.ids, v0, strict=True):
        if pid.endswith(("_long", "_short")):
            assert v == pytest.approx(notional[pid])
    assert v0[pf.ids.index("IRS_5y_payfix")] == pytest.approx(0.0, abs=1e-6)
    zero = np.zeros((1, len(engine.factors)))
    np.testing.assert_allclose(engine.position_pnl(zero), 0.0, atol=1e-8)
    mv = engine.moves()[:3]
    there = apply_moves(engine.state, mv, engine.log_mask)
    back = np.array(
        [apply_moves(s, -m[None, :], engine.log_mask)[0] for s, m in zip(there, mv, strict=True)]
    )
    np.testing.assert_allclose(pf.value(back), pf.value(engine.state[None, :])[0], rtol=1e-12)


def test_valuation_on_any_historical_date(engine: RiskEngine) -> None:
    i = engine.data.loc_index(dt.date(2020, 3, 16))
    v = engine.portfolio.values(engine.levels[i][None, :], engine.dates[i].date())
    assert np.all(np.isfinite(v))
