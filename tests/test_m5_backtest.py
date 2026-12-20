"""M5: Kupiec, Christoffersen, traffic light (exact values), Z2, and the rolling backtest."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mre import backtest as bt
from mre.engine import RiskEngine

pytestmark = pytest.mark.m5


@pytest.mark.parametrize(
    ("x", "n", "lr"),
    [
        (0, 250, 5.025167926750726),  # -2*250*ln(0.99)
        (2, 250, 0.10843521623679919),
        (5, 250, 1.956809788230622),
        (10, 250, 12.955491062356018),  # checked by hand: 2*(-41.986043 + 48.463783)
        (4, 500, 0.21687043247359838),
    ],
)
def test_kupiec_known_values(x: int, n: int, lr: float) -> None:
    r = bt.kupiec_pof(x, n, 0.01)
    assert r.lr == pytest.approx(lr, rel=1e-6)


def test_kupiec_formula_directly() -> None:
    x, n, p = 7, 250, 0.01
    ph = x / n
    lr = -2 * ((n - x) * math.log(1 - p) + x * math.log(p)) + 2 * (
        (n - x) * math.log(1 - ph) + x * math.log(ph)
    )
    r = bt.kupiec_pof(x, n, p)
    assert r.lr == pytest.approx(lr)
    assert r.p_value == pytest.approx(math.erfc(math.sqrt(lr / 2)))  # chi2(1) survival


@pytest.mark.parametrize(
    ("x", "zone"),
    [(0, "green"), (4, "green"), (5, "yellow"), (9, "yellow"), (10, "red"), (15, "red")],
)
def test_traffic_light_thresholds_exact(x: int, zone: str) -> None:
    assert bt.traffic_light(x, 250, 0.01) == zone


def test_plus_factor_table() -> None:
    assert [bt.plus_factor(x) for x in range(12)] == [
        0,
        0,
        0,
        0,
        0,
        0.40,
        0.50,
        0.65,
        0.75,
        0.85,
        1.0,
        1.0,
    ]


def test_christoffersen_hand_example() -> None:
    hits = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    n00, n01, n10, n11 = bt.transition_counts(hits)
    assert (n00, n01, n10, n11) == (4, 2, 2, 1)
    pi0, pi1, pi = 2 / 6, 1 / 3, 3 / 9
    ll0 = 6 * math.log(1 - pi) + 3 * math.log(pi)
    ll1 = 4 * math.log(1 - pi0) + 2 * math.log(pi0) + 2 * math.log(1 - pi1) + math.log(pi1)
    assert bt.christoffersen_independence(hits).lr == pytest.approx(-2 * (ll0 - ll1), abs=1e-12)


def test_clustered_exceptions_fail_independence_but_pass_pof() -> None:
    hits = np.zeros(250)
    hits[100 : 3 + 100] = 1  # 3 exceptions back to back: right count, wrong timing
    assert not bt.kupiec_pof(3, 250, 0.01).reject()
    assert bt.christoffersen_independence(hits).reject()


def test_conditional_coverage_is_sum() -> None:
    hits = np.zeros(250)
    hits[[10, 11, 50, 51, 52, 200]] = 1
    cc = bt.christoffersen_cc(hits, 0.01)
    pof = bt.kupiec_pof(int(hits[1:].sum()), 249, 0.01)
    assert cc.lr == pytest.approx(pof.lr + bt.christoffersen_independence(hits).lr)
    assert cc.dof == 2


def test_z2_zero_mean_under_null() -> None:
    rng = np.random.default_rng(0)
    scen = rng.standard_t(4, (250, 500))
    null = bt.z2_null_distribution(scen, 0.025, 4000, rng=1)
    # E[Z2] = 0 for a continuous distribution; with 500 discrete scenarios the 97.5% VaR is an
    # order statistic, P(L > VaR) = 12/500 rather than 12.5/500, which biases Z2 up by ~0.04.
    desc = np.sort(-scen, axis=1)[:, ::-1]
    top12, l13 = desc[:, :12].sum(axis=1), desc[:, 12]
    expected = float(np.mean(1 - top12 / (top12 + 0.5 * l13)))
    assert null.mean() == pytest.approx(expected, abs=0.01)


def test_z2_negative_when_es_too_low() -> None:
    losses = np.full(250, 0.0)
    losses[:10] = 3.0
    z = bt.acerbi_szekely_z2(losses, np.full(250, 2.0), np.full(250, 2.5), 0.025)
    assert z < 0


def test_engine_backtest_no_lookahead(engine: RiskEngine) -> None:
    run = engine.backtest(20)
    assert run.var.size == run.hpl.size == 20
    assert run.dates[-1] == engine.dates[engine.asof_idx]
    # first VaR uses only moves before its own date
    t = engine.asof_idx - 20
    pnl = engine.portfolio.value(
        np.vstack([engine.levels[t], engine.levels[t + 1]]), engine.dates[t].date()
    )
    assert run.hpl[0] == pytest.approx(pnl[1] - pnl[0])


def test_engine_backtest_summary_keys(engine: RiskEngine) -> None:
    s = engine.backtest_summary(engine.backtest(30))
    assert {"exceptions", "kupiec_p", "ind_p", "cc_p", "zone"} <= set(s)
