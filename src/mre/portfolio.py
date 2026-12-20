"""Portfolio: positions resolved at the as-of date, full revaluation and sensitivities.

A :class:`Portfolio` is built from a :class:`~mre.config.PortfolioSpec` and the as-of market
state. USD notionals become quantities (``notional / spot``), relative strikes become absolute
strikes, and a ``"par"`` swap rate becomes the as-of par rate. From then on the book is
**static**: the same quantities are revalued in every scenario and on every backtest date.

Valuation is vectorised: ``values(states, date)`` takes ``(n, F)`` market states and returns
``(n, P)`` position values. ``date`` sets times to cash flows and expiry; risk scenarios always
use the as-of date (instantaneous shocks, no ageing).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from mre.config import (
    PortfolioSpec,
)
from mre.curve import Curve
from mre.pricers.schedule import year_fraction
from mre.riskfactors import FactorSet, FloatArray

BP = 1e-4


@dataclass(frozen=True)
class _Equity:
    id: str
    idx: int
    qty: float

    def value(self, states: FloatArray, curve: Curve, date: dt.date) -> FloatArray:
        raise NotImplementedError("Milestone M1: qty x price")


@dataclass(frozen=True)
class _Option:
    id: str
    idx_s: int
    idx_vol: int
    qty: float
    strike: float
    expiry: dt.date
    q: float
    call: bool

    def tau(self, date: dt.date) -> float:
        return max(year_fraction(date, self.expiry), 0.0)

    def value(self, states: FloatArray, curve: Curve, date: dt.date) -> FloatArray:
        raise NotImplementedError(
            "Milestone M1: qty x Black-Scholes with vol = VIX/100 and r from the curve"
        )


@dataclass(frozen=True)
class _Bond:
    id: str
    face: float
    coupon: float
    maturity: dt.date

    def value(self, states: FloatArray, curve: Curve, date: dt.date) -> FloatArray:
        raise NotImplementedError("Milestone M1: price the remaining cash flows on the curve")


@dataclass(frozen=True)
class _Swap:
    id: str
    notional: float
    fixed_rate: float
    maturity: dt.date
    pay_fixed: bool

    def value(self, states: FloatArray, curve: Curve, date: dt.date) -> FloatArray:
        raise NotImplementedError("Milestone M1: single-curve swap PV")


_Inst = _Equity | _Option | _Bond | _Swap


class Portfolio:
    """A static book of resolved positions over a :class:`~mre.riskfactors.FactorSet`."""

    spec: PortfolioSpec
    factors: FactorSet
    asof: dt.date
    asof_state: FloatArray
    _rate_idx: list[int]
    _insts: list[_Inst]

    def __init__(
        self, spec: PortfolioSpec, factors: FactorSet, asof_state: FloatArray, asof: dt.date
    ) -> None:
        raise NotImplementedError(
            "Milestone M1: resolve quantities, strikes and par rates at as-of"
        )

    # ------------------------------------------------------------------ basics
    @property
    def ids(self) -> list[str]:
        return [i.id for i in self._insts]

    def __len__(self) -> int:
        return len(self._insts)

    def instrument(self, pid: str) -> _Inst:
        return self._insts[self.ids.index(pid)]

    def curve(self, states: FloatArray) -> Curve:
        return Curve.from_par_yields(states[:, self._rate_idx])

    def subset(self, keep: list[str]) -> Portfolio:
        """The same resolved book restricted to ``keep`` (quantities unchanged)."""
        new = object.__new__(Portfolio)
        new.__dict__.update(self.__dict__)
        new._insts = [i for i in self._insts if i.id in keep]
        return new

    # -------------------------------------------------------------- valuation
    def values(self, states: FloatArray, date: dt.date | None = None) -> FloatArray:
        """Position values ``(n, P)`` for market states ``(n, F)`` on ``date`` (default as-of)."""
        raise NotImplementedError(
            "Milestone M1: build one curve per state, value every instrument -> (n, P)"
        )

    def value(self, states: FloatArray, date: dt.date | None = None) -> FloatArray:
        """Portfolio value ``(n,)``."""
        raise NotImplementedError("Milestone M1: sum of values over positions")

    # ---------------------------------------------------------- sensitivities
    def key_rate_dv01(
        self, state: FloatArray | None = None, date: dt.date | None = None
    ) -> FloatArray:
        """dV per +1 bp in each par-yield pillar, central difference, shape ``(P, n_rates)``."""
        raise NotImplementedError(
            "Milestone M1: central +/-1bp bump of each par-yield pillar -> (P, n_rates)"
        )

    def dv01(self, state: FloatArray | None = None, date: dt.date | None = None) -> FloatArray:
        """dV per +1 bp parallel shift of all par yields, central difference, shape ``(P,)``."""
        raise NotImplementedError(
            "Milestone M1: central +/-1bp parallel bump of all par yields -> (P,)"
        )

    def _option_greeks(
        self, inst: _Option, state: FloatArray, date: dt.date
    ) -> tuple[float, float, float]:
        raise NotImplementedError("Milestone M2: delta, gamma, vega of one option at a state")

    def delta_matrix(
        self, state: FloatArray | None = None, date: dt.date | None = None
    ) -> FloatArray:
        """First-order sensitivities ``(P, F)`` to factor *moves* in their shift units.

        Log factors: dV/d(ln x) = x dV/dx. Absolute (rate) factors: dV/dy (per unit decimal,
        i.e. key-rate DV01 x 1e4). ``P&L ~= D @ move`` to first order.
        """
        raise NotImplementedError(
            "Milestone M3: first-order sensitivities to factor moves in shift units -> (P, F)"
        )

    def sensitivity_pnl(
        self,
        moves: FloatArray,
        state: FloatArray | None = None,
        date: dt.date | None = None,
        gamma: bool = True,
    ) -> FloatArray:
        """Sensitivity-based P&L ``(n, P)`` for factor moves ``(n, F)``.

        Equities: ``qty * dS`` with ``dS = S (e^x - 1)`` (exact for a linear position).
        Option: ``qty (delta dS + 1/2 gamma dS^2 + vega d sigma)`` plus its key-rate DV01 term
        (``gamma=False`` drops the gamma term). Rates: ``sum_k KRDV01_k dy_k / 1bp``.
        """
        raise NotImplementedError(
            "Milestone M2: delta / delta-gamma-vega / key-rate DV01 P&L -> (n, P)"
        )
