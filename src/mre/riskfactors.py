"""Risk factors, their shift conventions, and how historical moves are applied.

Factors and shift types (stated once, used everywhere):

=========================  ==========  =====================================================
Factor                     Shift       Why
=========================  ==========  =====================================================
Equity / ETF prices        log         Prices are positive and moves scale with the level;
                                       a log return applied to today's price keeps it > 0.
VIX                        log         Same reasoning: vol is positive and its moves scale
                                       with its level (a 5-point move at VIX 80 is not the
                                       same event as at VIX 12).
Treasury par yields        absolute    Rate moves in bp are roughly level-independent at low
                                       rates and yields can be at or below zero, where a
                                       relative shift is undefined or explodes.
=========================  ==========  =====================================================

Yields are stored in **decimal** (4.25% = 0.0425); an absolute move of 1 bp is 1e-4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
ShiftType = Literal["log", "absolute"]

EQUITY_TICKERS: tuple[str, ...] = ("AAPL", "MSFT", "JPM", "XOM", "SPY")
VOL_FACTOR = "VIX"
RATE_FACTORS: tuple[str, ...] = ("DGS1", "DGS2", "DGS5", "DGS10", "DGS30")
RATE_TENORS: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 30.0)


@dataclass(frozen=True)
class RiskFactor:
    name: str
    kind: Literal["equity", "vol", "rate"]
    shift: ShiftType


@dataclass(frozen=True)
class FactorSet:
    """Ordered set of risk factors; market states are arrays ``(..., n_factors)`` in this order."""

    factors: tuple[RiskFactor, ...]

    @classmethod
    def default(cls, tickers: tuple[str, ...] = EQUITY_TICKERS) -> FactorSet:
        f = [RiskFactor(t, "equity", "log") for t in tickers]
        f.append(RiskFactor(VOL_FACTOR, "vol", "log"))
        f += [RiskFactor(r, "rate", "absolute") for r in RATE_FACTORS]
        return cls(tuple(f))

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.factors]

    def __len__(self) -> int:
        return len(self.factors)

    def index(self, name: str) -> int:
        return self.names.index(name)

    @property
    def log_mask(self) -> npt.NDArray[np.bool_]:
        return np.array([f.shift == "log" for f in self.factors])

    @property
    def rate_idx(self) -> list[int]:
        return [i for i, f in enumerate(self.factors) if f.kind == "rate"]


def compute_moves(
    levels: FloatArray, log_mask: npt.NDArray[np.bool_], horizon: int = 1
) -> FloatArray:
    """Factor moves over ``horizon`` days from a ``(T, F)`` array of levels.

    Log factors: ``ln(x_{t+h} / x_t)``. Absolute factors: ``x_{t+h} - x_t``. With ``horizon > 1``
    the windows overlap (one move per starting day), giving ``T - h`` rows.
    """
    raise NotImplementedError(
        "Milestone M1: log moves ln(x_{t+h}/x_t) for log factors, x_{t+h}-x_t for absolute ones"
    )


def apply_moves(
    state: FloatArray, moves: FloatArray, log_mask: npt.NDArray[np.bool_]
) -> FloatArray:
    """Shock a base state ``(F,)`` by moves ``(n, F)``; returns ``(n, F)`` states."""
    raise NotImplementedError(
        "Milestone M1: shock today's state: multiply by exp(move) for log factors, add for absolute"
    )
