"""Stressed VaR: the worst ``W``-day window of history for the *current* book.

Basel 2.5 stressed VaR is today's portfolio revalued under moves from a continuous 12-month
period of significant stress. The period is chosen for the current book, not for the market in
general: a book short rates volatility and a book long equities have different worst years.

Search: revalue today's book under *every* daily move in the history (one full revaluation per
day), then compute VaR on every rolling window of ``W`` moves and take the window with the
largest VaR. Cost: one revaluation per historical day plus a rolling order statistic, so the
full 19-year search takes well under a second.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from mre.riskfactors import FloatArray


@dataclass(frozen=True)
class StressedWindow:
    start: pd.Timestamp  # date of the first move's end level
    end: pd.Timestamp
    var: float
    es: float
    rolling_var: pd.Series  # VaR of the window ending on each date


def rolling_var(pnl: FloatArray, window: int, alpha: float) -> FloatArray:
    """VaR of every window of ``window`` consecutive P&L values, ``(n - window + 1,)``."""
    raise NotImplementedError("Milestone M4: VaR of every window (order statistic per window)")


def find_stressed_window(
    pnl: FloatArray, move_dates: pd.DatetimeIndex, window: int, alpha_var: float, alpha_es: float
) -> StressedWindow:
    """Window of ``window`` daily moves maximising VaR. ``move_dates[i]`` is the end date of
    move ``i``."""
    raise NotImplementedError("Milestone M4: argmax of the rolling VaR, with dates, VaR and ES")
