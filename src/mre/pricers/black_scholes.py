"""Black-Scholes-Merton price and Greeks for European options (vectorised).

In this project the implied volatility is proxied by ``VIX / 100`` for every strike and expiry:
a flat-vol simplification. VIX is a 30-day variance-swap rate on the S&P 500, not the implied
vol of a 6-month ATM SPY option, so this ignores both skew and term structure. It is a stated
limitation, chosen so the option still carries vega risk to a real, observable factor.
"""

from __future__ import annotations

from dataclasses import dataclass

from mre.riskfactors import FloatArray


def _d1d2(
    s: FloatArray, k: float, t: float, r: FloatArray, q: float, sigma: FloatArray
) -> tuple[FloatArray, FloatArray]:
    raise NotImplementedError("Milestone M1: d1, d2 of Black-Scholes-Merton")


def bs_price(
    s: FloatArray,
    k: float,
    t: float,
    r: FloatArray | float,
    q: float,
    sigma: FloatArray | float,
    call: bool = True,
) -> FloatArray:
    """Black-Scholes-Merton price per unit of underlying."""
    raise NotImplementedError("Milestone M1: Black-Scholes-Merton price per unit")


@dataclass(frozen=True)
class Greeks:
    delta: FloatArray
    gamma: FloatArray
    vega: FloatArray  # per unit (1.00) of vol, not per vol point


def bs_greeks(
    s: FloatArray,
    k: float,
    t: float,
    r: FloatArray | float,
    q: float,
    sigma: FloatArray | float,
    call: bool = True,
) -> Greeks:
    """Analytic delta, gamma and vega per unit of underlying."""
    raise NotImplementedError("Milestone M1: analytic delta, gamma, vega")
