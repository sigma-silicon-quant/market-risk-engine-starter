"""Historical scenario generation.

A historical scenario is *today's* market state shocked by a factor move observed in the past
(log return for equities and VIX, absolute change for yields): it asks "what would today's book
lose if that day happened again?". Windows are counted in daily moves: a 500-day window uses the
500 one-day moves ending at the as-of date (501 levels).

Ten-day moves can be built two ways, both provided:

* ``horizon=10`` with ``overlapping=True``: one 10-day move per starting day (sum of ten daily
  log/absolute moves). 500 daily moves give 491 overlapping 10-day scenarios, which share
  days and are strongly autocorrelated: the effective sample is ~50 independent observations.
* the square-root-of-time rule applied to 1-day VaR (in :mod:`mre.engine`), which assumes i.i.d.
  moves with no autocorrelation and no volatility clustering.
"""

from __future__ import annotations

import numpy as np

from mre.riskfactors import FloatArray


def window_moves(
    levels: FloatArray,
    end: int,
    window: int,
    log_mask: np.ndarray,
    horizon: int = 1,
) -> FloatArray:
    """Moves over ``horizon`` days from the ``window + 1`` levels ending at row ``end``.

    Returns ``window - horizon + 1`` rows (overlapping when ``horizon > 1``), oldest first.
    """
    raise NotImplementedError("Milestone M2: moves from the window + 1 levels ending at row end")


def scenario_states(state: FloatArray, moves: FloatArray, log_mask: np.ndarray) -> FloatArray:
    """Today's state shocked by each move: ``(n, F)``."""
    raise NotImplementedError("Milestone M2: apply each historical move to today's state")


def ewma_vol(moves: FloatArray, lam: float = 0.94, seed_n: int = 30) -> FloatArray:
    """One-step-ahead EWMA volatility forecasts ``(T + 1, F)`` for moves ``(T, F)``.

    Row ``t`` uses moves ``0 .. t-1`` only (no look-ahead); row ``T`` is the forecast for the day
    after the last move. Initialised with the zero-mean RMS of the first ``seed_n`` moves.
    """
    raise NotImplementedError("Milestone M5: one-step-ahead EWMA vol forecasts, no look-ahead")


def vol_weighted_moves(
    all_moves: FloatArray, end: int, window: int, lam: float = 0.94
) -> FloatArray:
    """Hull-White volatility-weighted moves for the window ending with move ``end - 1``.

    Each historical move is rescaled by ``sigma_today / sigma_then`` per factor, where
    ``sigma_then`` is the EWMA forecast made the day before that move and ``sigma_today`` the
    forecast for tomorrow. ``all_moves`` is the full daily move history (row ``i`` = move from
    level ``i`` to ``i + 1``); EWMA is run over all history up to ``end`` for a stable start.
    """
    raise NotImplementedError(
        "Milestone M5: Hull-White: rescale each move by sigma_today / sigma_then"
    )
