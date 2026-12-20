"""Synthetic market data with realistic features, for tests, CI, Docker and the starter.

No vendor data is committed to the repositories (licensing). This generator produces the same
*shape* of data the downloaders produce (equity/VIX closes on the equity calendar, FRED-style
par yields in percent on the bond calendar, with gaps), from a fixed seed, so the whole pipeline
including date alignment runs offline and reproducibly.

Features built in, because the methods need them to be tested meaningfully:

* a one-factor equity model (market + idiosyncratic) with GJR-GARCH(1,1) volatility
  clustering (with a leverage effect) and Student-t(4) innovations, so returns are fat-tailed
  and exceedances cluster;
* stress episodes on fixed dates (late 2008, a 2011 drawdown, March 2020, an April 2025 shock)
  where volatility multiplies and drift turns negative, so stressed-window search has a target;
* VIX tied to the market's conditional volatility, with log-moves negatively correlated with
  the market;
* a Treasury curve (1y, 2y, 5y, 10y, 30y) that follows a smooth anchor path for the 1y and 10y
  yields, plus mean-reverting level/slope/curvature deviations whose level shock is positively
  correlated with equities (flight to quality).

The numbers are not market history and must never be presented as such.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from mre.data.calendars import bond_days, equity_days
from mre.riskfactors import EQUITY_TICKERS, RATE_FACTORS, RATE_TENORS

SEED = 20070103

# (start, end, vol multiplier, daily market drift during the episode)
STRESS_EPISODES: tuple[tuple[str, str, float, float], ...] = (
    ("2008-09-15", "2008-11-21", 4.2, -0.0045),
    ("2008-11-22", "2009-03-09", 2.8, -0.0012),
    ("2010-05-06", "2010-06-30", 1.6, -0.0010),
    ("2011-08-01", "2011-10-14", 1.9, -0.0012),
    ("2015-08-20", "2015-09-30", 1.6, -0.0012),
    ("2018-02-02", "2018-02-28", 1.7, -0.0010),
    ("2018-12-03", "2018-12-24", 1.5, -0.0025),
    ("2020-02-24", "2020-03-23", 5.0, -0.0120),
    ("2020-03-24", "2020-05-29", 2.6, 0.0030),
    ("2022-01-03", "2022-10-31", 1.3, -0.0010),
    ("2025-04-02", "2025-04-08", 3.2, -0.0180),
    ("2025-04-09", "2025-05-02", 2.0, 0.0030),
)
# (start, end, rate vol multiplier)
RATE_EPISODES: tuple[tuple[str, str, float], ...] = (
    ("2008-09-15", "2009-03-31", 1.8),
    ("2020-03-02", "2020-04-15", 2.2),
    ("2022-01-03", "2023-05-31", 1.8),
    ("2025-04-02", "2025-04-30", 1.6),
)
# anchor paths (date, 1y %, 10y %)
_ANCHORS: tuple[tuple[str, float, float], ...] = (
    ("2007-01-03", 5.00, 4.70),
    ("2007-08-01", 4.90, 4.90),
    ("2008-06-30", 2.40, 4.00),
    ("2008-12-31", 0.40, 2.40),
    ("2010-04-01", 0.45, 3.85),
    ("2012-07-25", 0.18, 1.45),
    ("2013-12-31", 0.12, 3.00),
    ("2015-12-31", 0.60, 2.25),
    ("2016-07-08", 0.45, 1.40),
    ("2018-11-08", 2.70, 3.20),
    ("2019-12-31", 1.60, 1.90),
    ("2020-03-09", 0.40, 0.55),
    ("2020-08-04", 0.12, 0.55),
    ("2021-12-31", 0.40, 1.50),
    ("2022-10-24", 4.60, 4.20),
    ("2023-07-31", 5.40, 4.00),
    ("2023-10-19", 5.45, 4.95),
    ("2024-09-16", 3.90, 3.65),
    ("2025-01-13", 4.25, 4.75),
    ("2025-12-31", 3.55, 4.15),
)
_BETA = np.array([1.15, 1.05, 1.25, 0.80, 1.00])
_IDIO_VOL = np.array([0.0115, 0.0095, 0.0105, 0.0105, 0.0010])
_IDIO_DRIFT = np.array([0.00025, 0.00010, -0.00012, -0.00030, 0.0])
_START_PRICE = np.array([11.5, 22.0, 33.0, 52.0, 112.0])
_CURVE_SHAPE = np.array([0.0, 0.28, 0.70, 1.0, 1.22])  # weight of (10y - 1y) at each tenor


def _student_t(rng: np.random.Generator, dof: float, size: tuple[int, ...] | int) -> np.ndarray:
    """Student-t draws scaled to unit variance, clipped at 6 sd (no 15-sigma days)."""
    out: np.ndarray = np.clip(rng.standard_t(dof, size) * np.sqrt((dof - 2.0) / dof), -6.0, 6.0)
    return out


def _episode_vector(
    days: pd.DatetimeIndex, episodes: tuple[tuple[str, str, float, float], ...]
) -> tuple[np.ndarray, np.ndarray]:
    mult = np.ones(len(days))
    drift = np.zeros(len(days))
    for a, b, m, d in episodes:
        sel = (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))
        mult[sel] = m
        drift[sel] = d
    return mult, drift


def generate_raw(
    start: dt.date = dt.date(2007, 1, 3),
    end: dt.date = dt.date(2025, 12, 31),
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(equity, rates)`` raw frames with the same schema as the downloaders.

    ``equity``: closes for the five tickers and ``VIX`` on the equity calendar.
    ``rates``: FRED-style par yields in **percent** on the bond calendar, with NaN gaps.
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)  # latent daily process on all weekdays
    n = len(days)

    # --- equity: GARCH(1,1) market factor with regime multipliers -------------------------
    raw_mult, drift = _episode_vector(days, STRESS_EPISODES)
    # regimes switch on over a few days rather than overnight (no artificial VIX jumps)
    mult = np.empty(n)
    m_prev = 1.0
    for t in range(n):
        m_prev = 0.75 * m_prev + 0.25 * raw_mult[t]
        mult[t] = m_prev
    # GJR-GARCH(1,1): down moves raise volatility more than up moves (leverage effect)
    omega, alpha, gamma, beta_g = 4.5e-6, 0.02, 0.08, 0.88
    long_var = omega / (1 - alpha - 0.5 * gamma - beta_g)  # (0.87%)^2 daily
    z_m = _student_t(rng, 4.0, n)
    h = np.empty(n)
    mret = np.empty(n)
    h_prev, e_prev = long_var, 0.0
    for t in range(n):
        h[t] = omega + (alpha + gamma * (e_prev < 0)) * e_prev**2 + beta_g * h_prev
        e = np.sqrt(h[t]) * mult[t] * z_m[t]
        mret[t] = 0.00038 + drift[t] + e
        h_prev, e_prev = h[t], e / mult[t]
    sig_m = np.sqrt(h) * mult

    k = len(EQUITY_TICKERS)
    z_i = _student_t(rng, 5.0, (n, k))
    idio_scale = np.sqrt(mult)[:, None]  # idiosyncratic vol rises less than market vol
    rets = mret[:, None] * _BETA[None, :] + _IDIO_DRIFT + _IDIO_VOL * idio_scale * z_i
    prices = _START_PRICE * np.exp(np.cumsum(rets, axis=0))

    # --- VIX: implied ~ 1.25 x conditional vol + 2, AR(1) noise anti-correlated with the market ---
    # VIX prices expected vol over the next month: a smoothed version of conditional vol
    sig_bar = np.empty(n)
    v_prev = sig_m[0] ** 2
    for t in range(n):
        v_prev = 0.85 * v_prev + 0.15 * sig_m[t] ** 2
        sig_bar[t] = np.sqrt(v_prev)
    target = np.log(100 * np.sqrt(252) * sig_bar * 1.25 + 2.0)
    u = np.zeros(n)
    zv = rng.standard_normal(n)
    for t in range(1, n):
        u[t] = 0.93 * u[t - 1] + 0.040 * (-0.75 * z_m[t] + 0.66 * zv[t])
    vix = np.exp(target + u)

    # --- rates: anchor path + mean-reverting level/slope/curvature ---------------------------
    ad = pd.to_datetime([a[0] for a in _ANCHORS])
    x = (days - days[0]).days.to_numpy(dtype=float)
    xa = (ad - days[0]).days.to_numpy(dtype=float)
    y1 = np.interp(x, xa, [a[1] for a in _ANCHORS])
    y10 = np.interp(x, xa, [a[2] for a in _ANCHORS])
    anchor = y1[:, None] + (y10 - y1)[:, None] * _CURVE_SHAPE[None, :]
    anchor[:, 4] += 0.15  # 30y term premium over the extrapolated shape
    rmult = np.ones(n)
    for a, b, m in RATE_EPISODES:
        rmult[(days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))] = m
    zr = rng.standard_normal((n, 3))
    zl = 0.35 * z_m / np.sqrt(1.0) + np.sqrt(1 - 0.35**2) * zr[:, 0]  # flight to quality
    vols = np.array([0.050, 0.030, 0.020])  # % per day: level, slope, curvature
    kappa = 0.015
    dev = np.zeros((n, 3))
    for t in range(1, n):
        shock = vols * rmult[t] * np.array([zl[t], zr[t, 1], zr[t, 2]])
        dev[t] = (1 - kappa) * dev[t - 1] + shock
    level_load = np.ones(5)
    slope_load = np.array([-1.0, -0.6, 0.0, 0.5, 0.7])
    curv_load = np.array([0.3, -0.2, -0.6, -0.1, 0.4])
    # short end moves less when it is pinned near zero
    short_damp = np.clip(anchor[:, :1] / 1.0, 0.15, 1.0) ** np.array([1.0, 0.6, 0.2, 0.0, 0.0])
    yields = anchor + short_damp * (
        dev[:, :1] * level_load + dev[:, 1:2] * slope_load + dev[:, 2:3] * curv_load
    )
    yields = np.maximum(yields, 0.01)

    latent = pd.DataFrame(
        np.column_stack([prices, vix, yields]),
        index=days,
        columns=[*EQUITY_TICKERS, "VIX", *RATE_FACTORS],
    )
    eq = latent.loc[latent.index.isin(equity_days(start, end)), [*EQUITY_TICKERS, "VIX"]]
    rt = latent.loc[latent.index.isin(bond_days(start, end)), list(RATE_FACTORS)].copy()
    rt = rt.round(2)  # FRED publishes two decimals
    # sporadic missing FRED values ("." in the CSV) and one 3-day outage
    miss = rng.choice(len(rt), size=6, replace=False)
    rt.iloc[miss] = np.nan
    outage = rt.index.get_indexer(pd.to_datetime(["2016-03-08", "2016-03-09", "2016-03-10"]))
    rt.iloc[outage[outage >= 0]] = np.nan
    eq.index.name = rt.index.name = "date"
    return eq.round(4), rt


TENORS = RATE_TENORS
