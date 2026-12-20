"""VaR backtesting: exceptions, Kupiec POF, Christoffersen, Basel traffic light, ES (Z2).

The P&L compared with VaR is **hypothetical P&L**: yesterday's static book revalued at today's
market, with no new trades, fees, intraday trading or reserves. Actual P&L does not exist for a
test book; and hypothetical P&L is the clean test of the *model*, because it changes only
through the market moves the VaR model is supposed to describe. Passage-of-time effects are
excluded from both VaR and hypothetical P&L so the two are like-for-like.

An **exception** (breach) is a day with ``loss > VaR``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mre.riskfactors import FloatArray

# Basel Committee (1996) supervisory framework: plus-factor by exceptions in 250 days at 99%
PLUS_FACTOR_250: dict[int, float] = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else x * math.log(y)


@dataclass(frozen=True)
class TestResult:
    lr: float
    p_value: float
    dof: int

    def reject(self, level: float = 0.05) -> bool:
        return self.p_value < level


def kupiec_pof(exceptions: int, n: int, p: float) -> TestResult:
    """Kupiec (1995) proportion-of-failures LR test of ``E[exception rate] = p``.

    ``LR = -2 ln[(1-p)^(n-x) p^x] + 2 ln[(1-x/n)^(n-x) (x/n)^x] ~ chi2(1)``.
    """
    raise NotImplementedError("Milestone M5: LR proportion-of-failures test, chi2(1)")


def transition_counts(hits: FloatArray) -> tuple[int, int, int, int]:
    """``(n00, n01, n10, n11)``: ``nij`` = days in state ``j`` after a day in state ``i``."""
    raise NotImplementedError("Milestone M5: n00, n01, n10, n11")


def christoffersen_independence(hits: FloatArray) -> TestResult:
    """Christoffersen (1998) LR test that an exception today does not change tomorrow's
    probability (first-order Markov alternative). ``~ chi2(1)``."""
    raise NotImplementedError("Milestone M5: Markov LR test, chi2(1)")


def christoffersen_cc(hits: FloatArray, p: float) -> TestResult:
    """Conditional coverage: ``LR_cc = LR_pof + LR_ind ~ chi2(2)``.

    Uses the POF statistic on the ``n - 1`` transitions so the two parts share a sample.
    """
    raise NotImplementedError("Milestone M5: LR_pof + LR_ind, chi2(2)")


def traffic_light(exceptions: int, n: int = 250, p: float = 0.01) -> str:
    """Basel zone from the binomial cumulative probability of seeing at most ``exceptions``.

    Green below 95%, yellow below 99.99%, red otherwise. For n = 250, p = 1% this gives exactly
    the Basel table: green 0-4, yellow 5-9, red 10 or more.
    """
    raise NotImplementedError("Milestone M5: zone from the binomial CDF (95% and 99.99% cut-offs)")


def plus_factor(exceptions: int) -> float:
    """Basel plus-factor (250 days, 99%): multiplier = 3 + plus-factor."""
    raise NotImplementedError("Milestone M5: Basel plus-factor table")


def acerbi_szekely_z2(
    losses: FloatArray, var: FloatArray, es: FloatArray, alpha_tail: float = 0.025
) -> float:
    """Acerbi-Szekely (2014) Z2 statistic with losses positive.

    ``Z2 = 1 - sum_t L_t 1{L_t > VaR_t} / (T alpha ES_t)``, with VaR and ES at the same
    ``1 - alpha_tail`` level. ``E[Z2] = 0`` when ES is right; negative means ES is too low.
    """
    raise NotImplementedError("Milestone M5: Z2 = 1 - sum L 1{L > VaR} / (T alpha ES)")


def z2_null_distribution(
    scenario_pnl: FloatArray,
    alpha_tail: float = 0.025,
    n_sims: int = 2000,
    rng: np.random.Generator | int | None = None,
) -> FloatArray:
    """Simulate Z2 under H0 by drawing each day's loss from that day's own HS distribution.

    ``scenario_pnl`` is ``(T, N)``: the N scenario P&Ls the model used on each of T days.
    """
    raise NotImplementedError("Milestone M5: simulate Z2 from each day's own scenarios")
