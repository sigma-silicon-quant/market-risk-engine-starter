"""Align equity/VIX closes (yfinance) and Treasury par yields (FRED) on one calendar.

Rules, and why:

1. **The equity calendar is the master.** VaR scenarios are daily P&L of the book, and the book
   is marked when the equity market is open. FRED dates on which equities are closed (Good
   Friday) are dropped: the yield change over that day is folded into the next equity day's move.
2. **Yields are forward-filled for at most ``max_ffill`` consecutive days.** When the bond market
   is closed and equities are open (Columbus Day, Veterans Day) there is no new Treasury price,
   so carrying the last yield forward (a zero move) is the economically right value. A longer
   gap is a data problem, not a holiday, so the row stays missing and is dropped rather than
   manufacturing a run of zero moves.
3. **Equity closes are never filled.** A missing equity close on an equity trading day is a
   data error; the row is dropped.

FRED reports yields in percent; they are converted to decimal here.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class AlignmentReport:
    n_equity_days: int
    n_rate_days: int
    n_aligned: int
    n_rate_filled: int
    n_dropped: int


def align_sources(
    equity: pd.DataFrame, rates: pd.DataFrame, max_ffill: int = 2
) -> tuple[pd.DataFrame, AlignmentReport]:
    """Return ``(levels, report)``: one row per aligned business day, yields in decimal.

    Args:
        equity: closes indexed by date (equity calendar), one column per ticker plus ``VIX``.
        rates: FRED par yields in percent indexed by date (bond calendar); NaN where missing.
        max_ffill: longest run of consecutive equity days on which a yield may be carried forward.
    """
    raise NotImplementedError(
        "Milestone M1: equity calendar, ffill yields <= max_ffill, % -> decimal"
    )
