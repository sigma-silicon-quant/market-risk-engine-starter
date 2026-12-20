"""Configuration: engine settings and the portfolio, both loaded from YAML.

The position models are pydantic v2 models so the same schema validates the YAML book and the
``POST /portfolio`` API payload.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _find_root() -> Path:
    """Project root: ``$MRE_HOME`` if set, else the source checkout, else the working directory."""
    env = os.environ.get("MRE_HOME")
    if env:
        return Path(env)
    checkout = Path(__file__).resolve().parents[2]
    return checkout if (checkout / "config").is_dir() else Path.cwd()


ROOT = _find_root()
CONFIG_DIR = ROOT / "config"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EquityPosition(_Frozen):
    """Cash equity or ETF. ``notional`` is the signed USD value at the as-of date."""

    id: str
    type: Literal["equity"] = "equity"
    ticker: str
    notional: float


class EuropeanOptionPosition(_Frozen):
    """European option on an equity factor, priced with Black-Scholes, vol = VIX / 100.

    ``notional`` is the signed USD value of the underlying controlled (quantity times as-of
    spot); ``strike_moneyness`` is the strike as a fraction of the as-of spot.
    """

    id: str
    type: Literal["european_option"] = "european_option"
    underlying: str
    option_type: Literal["call", "put"] = "call"
    notional: float
    strike_moneyness: float = Field(gt=0)
    expiry: dt.date
    dividend_yield: float = 0.0


class BondPosition(_Frozen):
    """Fixed-coupon bullet bond, semi-annual coupons, priced off the par-yield curve."""

    id: str
    type: Literal["bond"] = "bond"
    face: float
    coupon: float = Field(ge=0, lt=1)
    maturity: dt.date


class SwapPosition(_Frozen):
    """Plain-vanilla fixed-for-floating swap, single-curve, semi-annual fixed leg.

    ``fixed_rate`` may be ``"par"``: the par rate at the as-of date, so the swap starts at zero PV.
    """

    id: str
    type: Literal["swap"] = "swap"
    notional: float = Field(gt=0)
    fixed_rate: float | Literal["par"]
    maturity: dt.date
    pay_fixed: bool = True


Position = Annotated[
    EquityPosition | EuropeanOptionPosition | BondPosition | SwapPosition,
    Field(discriminator="type"),
]


class PortfolioSpec(_Frozen):
    name: str = "portfolio"
    positions: list[Position] = Field(min_length=1)

    @field_validator("positions")
    @classmethod
    def _unique_ids(cls, v: list[Position]) -> list[Position]:
        ids = [p.id for p in v]
        if len(ids) != len(set(ids)):
            raise ValueError("position ids must be unique")
        return v


class DataSettings(_Frozen):
    source: Literal["synthetic", "market"] = "synthetic"
    start: dt.date = dt.date(2007, 1, 3)
    max_ffill_days: int = Field(default=2, ge=0, le=5)


class RiskSettings(_Frozen):
    confidence_var: float = Field(default=0.99, gt=0.5, lt=1)
    confidence_es: float = Field(default=0.975, gt=0.5, lt=1)
    window: int = Field(default=500, ge=50)
    horizon: int = Field(default=1, ge=1)
    stressed_window: int = Field(default=250, ge=50)
    ewma_lambda: float = Field(default=0.94, gt=0, lt=1)
    mc_scenarios: int = Field(default=20_000, ge=1_000)
    mc_student_t_dof: float = Field(default=5.0, gt=2)
    seed: int = 20251231


class BacktestSettings(_Frozen):
    days: list[int] = [250, 500]
    confidence: float = 0.99


class Settings(_Frozen):
    asof_date: dt.date
    data: DataSettings = DataSettings()
    risk: RiskSettings = RiskSettings()
    backtest: BacktestSettings = BacktestSettings()


def load_settings(path: Path | None = None) -> Settings:
    """Load ``config/settings.yaml`` (or ``path``)."""
    p = path or CONFIG_DIR / "settings.yaml"
    return Settings.model_validate(yaml.safe_load(p.read_text()))


def load_portfolio(path: Path | None = None) -> PortfolioSpec:
    """Load ``config/portfolio.yaml`` (or ``path``)."""
    p = path or CONFIG_DIR / "portfolio.yaml"
    return PortfolioSpec.model_validate(yaml.safe_load(p.read_text()))
