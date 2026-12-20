"""Response and request models for the API (pydantic v2)."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field

from mre.config import PortfolioSpec

ApiMethod = Literal["hs", "parametric", "parametric_ewma", "mc_normal", "mc_t"]


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    asof: dt.date
    data_source: str
    n_positions: int


class RiskMeasure(BaseModel):
    """One VaR or ES number. Losses are positive USD."""

    measure: Literal["VaR", "ES"]
    method: str
    value: float = Field(description="Loss in USD (positive = loss)")
    confidence: float
    horizon_days: int
    n_scenarios: int
    asof: dt.date
    currency: Literal["USD"] = "USD"
    notes: str


class PositionAttribution(BaseModel):
    id: str
    standalone_var: float
    component_var: float
    share: float
    marginal_var_per_1m: float
    incremental_var_hs: float


class AttributionResponse(BaseModel):
    asof: dt.date
    confidence: float
    total_parametric_var: float
    total_hs_var: float
    positions: list[PositionAttribution]


class Exception_(BaseModel):
    date: dt.date
    loss: float
    var: float


class BacktestResponse(BaseModel):
    model: str
    days: int
    confidence: float
    exceptions: int
    expected_exceptions: float
    kupiec_lr: float
    kupiec_p_value: float
    christoffersen_ind_lr: float
    christoffersen_ind_p_value: float
    conditional_coverage_lr: float
    conditional_coverage_p_value: float
    zone: Literal["green", "yellow", "red"]
    exception_dates: list[Exception_]


class PortfolioRequest(BaseModel):
    portfolio: PortfolioSpec
    confidence_var: float = Field(default=0.99, gt=0.5, lt=1)
    confidence_es: float = Field(default=0.975, gt=0.5, lt=1)
    methods: list[ApiMethod] = ["hs", "parametric"]


class PositionValue(BaseModel):
    id: str
    value: float


class PortfolioResponse(BaseModel):
    asof: dt.date
    total_value: float
    positions: list[PositionValue]
    results: list[RiskMeasure]
