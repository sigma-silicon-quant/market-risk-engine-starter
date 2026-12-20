"""Business-day calendars for the two sources.

* Equity (NYSE-style): weekdays minus New Year, MLK, Presidents, Good Friday, Memorial,
  Juneteenth (from 2022), Independence, Labor, Thanksgiving, Christmas.
* Bond market (FRED H.15 publication days): the US federal calendar, which also closes on
  Columbus Day and Veterans Day but, unlike equities, *publishes* on Good Friday.

These are close approximations, used for the synthetic fixture; real data carries its own dates.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USFederalHolidayCalendar,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
)


class _EquityCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("USIndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def equity_days(start: dt.date, end: dt.date) -> pd.DatetimeIndex:
    hol = _EquityCalendar().holidays(start, end)
    return pd.bdate_range(start, end).difference(hol)


def bond_days(start: dt.date, end: dt.date) -> pd.DatetimeIndex:
    hol = USFederalHolidayCalendar().holidays(start, end)
    return pd.bdate_range(start, end).difference(hol)
