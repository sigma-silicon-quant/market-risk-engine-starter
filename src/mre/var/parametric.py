"""Delta-normal (variance-covariance) VaR and ES with equal-weight or EWMA covariance.

Assumptions: factor moves are jointly normal with **zero mean** over one day (the mean is
statistically indistinguishable from zero at daily frequency and estimating it adds noise), and
P&L is linear in the moves: ``P&L = d . x`` with ``d`` the delta vector in shift units (see
:meth:`mre.portfolio.Portfolio.delta_matrix`). Then ``sigma_P^2 = d' Sigma d`` and

* ``VaR_alpha = z_alpha sigma_P``
* ``ES_alpha = sigma_P phi(z_alpha) / (1 - alpha)``.

EWMA (RiskMetrics, lambda = 0.94): weights ``(1 - lambda) lambda^k`` on the move ``k`` days ago,
renormalised over the finite window. The effective memory is ``1 / (1 - lambda)`` = 17 days, so
it reacts to a volatility spike within days while the 500-day equal-weight estimate barely moves.
"""

from __future__ import annotations

from typing import Literal

from mre.riskfactors import FloatArray

CovMethod = Literal["equal", "ewma"]


def ewma_weights(n: int, lam: float) -> FloatArray:
    """Weights for ``n`` observations, oldest first, summing to one."""
    raise NotImplementedError("Milestone M3: (1 - lambda) lambda^k, oldest first, normalised")


def covariance(moves: FloatArray, method: CovMethod = "equal", lam: float = 0.94) -> FloatArray:
    """Zero-mean covariance of ``(n, F)`` moves (oldest first)."""
    raise NotImplementedError("Milestone M3: zero-mean weighted second moment")


def portfolio_sigma(delta: FloatArray, cov: FloatArray) -> float:
    """``sqrt(d' Sigma d)``; ``delta`` is the summed delta vector ``(F,)``."""
    raise NotImplementedError("Milestone M3: sqrt(d' Sigma d)")


def normal_var(sigma: float, alpha: float) -> float:
    raise NotImplementedError("Milestone M3: z_alpha sigma")


def normal_es(sigma: float, alpha: float) -> float:
    raise NotImplementedError("Milestone M3: sigma phi(z_alpha) / (1 - alpha)")


def delta_normal(
    delta: FloatArray, cov: FloatArray, alpha_var: float, alpha_es: float
) -> tuple[float, float]:
    """``(VaR, ES)`` for a linear Gaussian book."""
    raise NotImplementedError("Milestone M3: (VaR, ES) for a linear Gaussian book")
