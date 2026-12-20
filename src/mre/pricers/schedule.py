"""Coupon schedules and year fractions (ACT/365.25, stated simplification)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from mre.riskfactors import FloatArray

DAYS_PER_YEAR = 365.25


def year_fraction(start: dt.date, end: dt.date) -> float:
    return (pd.Timestamp(end) - pd.Timestamp(start)).days / DAYS_PER_YEAR


def remaining_schedule(asof: dt.date, maturity: dt.date, months: int = 6) -> FloatArray:
    """Times (years from ``asof``) of the payment dates after ``asof``, rolled back from maturity
    in steps of ``months`` (unadjusted dates)."""
    mat = pd.Timestamp(maturity)
    a = pd.Timestamp(asof)
    dates = []
    k = 0
    while True:
        d = mat - pd.DateOffset(months=months * k)
        if d <= a:
            break
        dates.append(d)
        k += 1
    if not dates:
        return np.zeros(0)
    return np.array(sorted((d - a).days / DAYS_PER_YEAR for d in dates))
