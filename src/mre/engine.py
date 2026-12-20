"""RiskEngine: one object that ties data, the book and every risk method together.

Scripts, the README numbers and the API all go through this class, so there is one
implementation of each convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
import pandas as pd

from mre import backtest as bt
from mre.config import BondPosition, PortfolioSpec, Settings, load_portfolio, load_settings
from mre.data.store import MarketData, load_market_data
from mre.portfolio import Portfolio
from mre.riskfactors import FloatArray, compute_moves
from mre.scenarios import scenario_states, window_moves
from mre.var.historical import RiskResult
from mre.var.montecarlo import Dist
from mre.var.parametric import CovMethod, covariance
from mre.var.stressed import StressedWindow

Method = Literal["hs", "hs_sensitivity", "parametric", "parametric_ewma", "mc_normal", "mc_t"]


@dataclass(frozen=True)
class Attribution:
    ids: list[str]
    component: FloatArray
    standalone: FloatArray
    marginal_per_mm: FloatArray
    incremental_hs: FloatArray
    total_parametric: float
    total_hs: float


@dataclass(frozen=True)
class BacktestRun:
    dates: pd.DatetimeIndex  # P&L dates (t + 1)
    var: FloatArray
    es: FloatArray  # ES at the same 99% level, for the ES backtest
    es975: FloatArray
    hpl: FloatArray
    scenario_pnl: FloatArray  # (D, window)
    alpha: float
    label: str

    @property
    def losses(self) -> FloatArray:
        out: FloatArray = -self.hpl
        return out

    @property
    def hits(self) -> FloatArray:
        out: FloatArray = (self.losses > self.var).astype(float)
        return out

    @property
    def n_exceptions(self) -> int:
        return int(self.hits.sum())


class RiskEngine:
    """Market data + static book + settings."""

    def __init__(
        self,
        settings: Settings | None = None,
        spec: PortfolioSpec | None = None,
        data: MarketData | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.spec = spec or load_portfolio()
        s = self.settings
        self.data = data or load_market_data(
            s.data.source, s.data.start, s.asof_date, s.data.max_ffill_days
        )
        self.factors = self.data.factors
        self.log_mask = self.factors.log_mask
        self.levels = self.data.values
        self.dates = self.data.dates
        self.asof = s.asof_date
        self.asof_idx = self.data.loc_index(self.asof)
        self.state = self.levels[self.asof_idx]
        self.portfolio = Portfolio(self.spec, self.factors, self.state, self.asof)
        self.base_values = self.portfolio.values(self.state[None, :])[0]

    # ----------------------------------------------------------------- helpers
    def with_portfolio(self, spec: PortfolioSpec) -> RiskEngine:
        return RiskEngine(self.settings, spec, self.data)

    @property
    def risk(self) -> Settings:
        return self.settings

    @cached_property
    def all_moves(self) -> FloatArray:
        """Every daily move up to the as-of date; row ``i`` is level ``i`` -> ``i + 1``."""
        return compute_moves(self.levels[: self.asof_idx + 1], self.log_mask, 1)

    @property
    def move_dates(self) -> pd.DatetimeIndex:
        return self.dates[1 : self.asof_idx + 1]

    def moves(self, horizon: int = 1, window: int | None = None) -> FloatArray:
        w = window or self.settings.risk.window
        return window_moves(self.levels, self.asof_idx, w, self.log_mask, horizon)

    def position_pnl(self, moves: FloatArray) -> FloatArray:
        """Full-revaluation P&L by position ``(n, P)`` for moves applied to the as-of state."""
        st = scenario_states(self.state, moves, self.log_mask)
        out: FloatArray = self.portfolio.values(st) - self.base_values
        return out

    def pnl(self, moves: FloatArray) -> FloatArray:
        out: FloatArray = self.position_pnl(moves).sum(axis=1)
        return out

    def cov(self, method: CovMethod = "equal") -> FloatArray:
        return covariance(self.moves(), method, self.settings.risk.ewma_lambda)

    # ------------------------------------------------------------------- VaR
    def hs(
        self,
        alpha_var: float | None = None,
        alpha_es: float | None = None,
        horizon: int = 1,
    ) -> RiskResult:
        """Full-revaluation historical simulation; ``horizon > 1`` uses overlapping moves."""
        raise NotImplementedError(
            "Milestone M2: full-revaluation HS on the window (overlapping moves if horizon > 1)"
        )

    def hs_sensitivity(self, gamma: bool = True) -> RiskResult:
        raise NotImplementedError("Milestone M2: HS on sensitivity-based P&L")

    def parametric(
        self,
        method: CovMethod = "equal",
        alpha_var: float | None = None,
        alpha_es: float | None = None,
        horizon: int = 1,
    ) -> RiskResult:
        raise NotImplementedError("Milestone M3: delta-normal with equal-weight or EWMA covariance")

    def mc(
        self,
        dist: Dist = "normal",
        n: int | None = None,
        seed: int | None = None,
        alpha_var: float | None = None,
        alpha_es: float | None = None,
        horizon: int = 1,
        cov_method: CovMethod = "equal",
    ) -> RiskResult:
        raise NotImplementedError("Milestone M3: simulate moves, full revaluation, VaR/ES")

    def compute(
        self,
        method: Method,
        alpha_var: float | None = None,
        alpha_es: float | None = None,
        horizon: int = 1,
        n: int | None = None,
    ) -> RiskResult:
        """Dispatch by method name (used by the API)."""
        if method == "hs":
            return self.hs(alpha_var, alpha_es, horizon)
        if method == "parametric":
            return self.parametric("equal", alpha_var, alpha_es, horizon)
        if method == "parametric_ewma":
            return self.parametric("ewma", alpha_var, alpha_es, horizon)
        if method == "mc_normal":
            return self.mc("normal", n, None, alpha_var, alpha_es, horizon)
        if method == "mc_t":
            return self.mc("t", n, None, alpha_var, alpha_es, horizon)
        if method == "hs_sensitivity":
            return self.hs_sensitivity()
        raise ValueError(f"unknown method {method!r}")

    def ten_day(self) -> dict[str, float]:
        """10-day 99% VaR: sqrt(10) x 1-day HS vs HS on overlapping 10-day moves."""
        raise NotImplementedError("Milestone M2: sqrt(10) x 1-day vs overlapping 10-day HS")

    # --------------------------------------------------------- stressed VaR
    def stressed(self, window: int | None = None) -> StressedWindow:
        raise NotImplementedError(
            "Milestone M4: revalue today's book under every historical move, search windows"
        )

    # ----------------------------------------------------------- attribution
    def notionals(self) -> FloatArray:
        """Absolute notional per position (face for bonds), for marginal VaR per 1m."""
        out = []
        for p in self.spec.positions:
            n = p.face if isinstance(p, BondPosition) else p.notional
            out.append(abs(float(n)))
        return np.array(out)

    def attribution(self) -> Attribution:
        raise NotImplementedError(
            "Milestone M4: component, standalone, marginal per 1m, incremental HS"
        )

    # -------------------------------------------------------------- backtest
    def backtest(self, days: int = 250, vol_weighted: bool = False) -> BacktestRun:
        """Rolling 1-day HS VaR vs hypothetical P&L over the last ``days`` days to the as-of."""
        raise NotImplementedError("Milestone M5: rolling HS VaR vs hypothetical P&L, no look-ahead")

    @staticmethod
    def backtest_summary(run: BacktestRun) -> dict[str, float | int | str]:
        p = 1.0 - run.alpha
        n = run.hits.size
        x = run.n_exceptions
        pof = bt.kupiec_pof(x, n, p)
        ind = bt.christoffersen_independence(run.hits)
        cc = bt.christoffersen_cc(run.hits, p)
        n00, n01, n10, n11 = bt.transition_counts(run.hits)
        zone = bt.traffic_light(x, n, p)
        x250 = int(run.hits[-250:].sum())
        return {
            "model": run.label,
            "days": n,
            "exceptions": x,
            "expected": n * p,
            "kupiec_lr": pof.lr,
            "kupiec_p": pof.p_value,
            "ind_lr": ind.lr,
            "ind_p": ind.p_value,
            "cc_lr": cc.lr,
            "cc_p": cc.p_value,
            "n11": n11,
            "zone": zone,
            "exceptions_last_250": x250,
            "zone_last_250": bt.traffic_light(x250, 250, p),
            "plus_factor_last_250": bt.plus_factor(x250),
        }


def default_engine() -> RiskEngine:
    return RiskEngine()
