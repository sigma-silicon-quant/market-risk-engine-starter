"""Vectorised pricers: every function prices ``n`` market scenarios at once."""

from mre.pricers.black_scholes import bs_greeks, bs_price
from mre.pricers.bond import bond_cashflows, bond_price
from mre.pricers.swap import swap_par_rate, swap_pv

__all__ = [
    "bond_cashflows",
    "bond_price",
    "bs_greeks",
    "bs_price",
    "swap_par_rate",
    "swap_pv",
]
