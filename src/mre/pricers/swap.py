"""Plain-vanilla fixed-for-floating interest rate swap, single curve (vectorised).

Single-curve simplification: the same Treasury-derived curve projects and discounts, and the
swap is valued as if each valuation date were a floating reset date, so the floating leg is worth
``N (1 - DF(T_n))``. The fixed leg pays ``K/2`` semi-annually on the remaining schedule. Project
03 builds the proper OIS-discounted, multi-curve version.
"""

from __future__ import annotations

from mre.curve import Curve
from mre.riskfactors import FloatArray


def _annuity(curve: Curve, times: FloatArray) -> FloatArray:
    raise NotImplementedError("Milestone M1: sum 0.5 DF(t_i)")


def swap_par_rate(curve: Curve, times: FloatArray) -> FloatArray:
    """Fixed rate that makes the swap worth zero: ``(1 - DF(T_n)) / annuity``."""
    raise NotImplementedError("Milestone M1: (1 - DF(T_n)) / annuity")


def swap_pv(
    curve: Curve, times: FloatArray, fixed_rate: float, notional: float, pay_fixed: bool = True
) -> FloatArray:
    """PV to us: pay-fixed = floating leg - fixed leg."""
    raise NotImplementedError(
        "Milestone M1: floating leg N(1 - DF(T_n)) minus fixed leg N K annuity (pay-fixed)"
    )
