"""Fixed-coupon bullet bond priced off a :class:`~mre.curve.Curve` (vectorised).

The price is the **dirty** (full) price per the bond's face: the sum of discounted remaining
cash flows. Market risk P&L is a change in full value, so clean/accrued splitting is irrelevant
for VaR (and it cancels in daily P&L except on coupon dates).
"""

from __future__ import annotations

import datetime as dt

from mre.curve import Curve
from mre.riskfactors import FloatArray


def bond_cashflows(
    asof: dt.date, maturity: dt.date, coupon: float, face: float = 1.0
) -> tuple[FloatArray, FloatArray]:
    """``(times, amounts)`` of remaining semi-annual coupons and the redemption."""
    raise NotImplementedError(
        "Milestone M1: semi-annual coupons on remaining_schedule plus redemption"
    )


def bond_price(curve: Curve, times: FloatArray, amounts: FloatArray) -> FloatArray:
    """Present value of the cash flows under each curve in the batch, shape ``(n,)``."""
    raise NotImplementedError("Milestone M1: sum of DF(t_i) x CF_i for every curve")


def analytic_dv01(curve: Curve, times: FloatArray, amounts: FloatArray) -> FloatArray:
    """dV per +1 bp parallel shift of continuously compounded zeros: ``-sum t CF DF * 1e-4``."""
    raise NotImplementedError("Milestone M1: -sum t CF DF x 1e-4")
