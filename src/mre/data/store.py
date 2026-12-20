"""Load aligned market data from the committed synthetic fixture or the local market cache."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mre.config import ROOT
from mre.data.align import AlignmentReport, align_sources
from mre.riskfactors import FactorSet, FloatArray

FIXTURE_DIR = ROOT / "data" / "fixture"
CACHE_DIR = ROOT / "data" / "cache"


@dataclass(frozen=True)
class MarketData:
    """Aligned factor levels ``(T, F)`` in ``factors`` order, with their dates."""

    levels: pd.DataFrame
    factors: FactorSet
    source: str
    alignment: AlignmentReport

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.levels.index)

    @property
    def values(self) -> FloatArray:
        return self.levels.to_numpy(dtype=np.float64)

    def loc_index(self, date: dt.date | pd.Timestamp) -> int:
        """Row index of ``date`` (must be an aligned business day)."""
        i = self.dates.get_indexer(pd.DatetimeIndex([pd.Timestamp(date)]))[0]
        if i < 0:
            raise KeyError(f"{date} is not an aligned business day in the data")
        return int(i)

    def truncate(self, end: dt.date | pd.Timestamp) -> MarketData:
        """Data up to and including ``end`` (no look-ahead)."""
        lv = self.levels.loc[: pd.Timestamp(end)]
        return MarketData(lv, self.factors, self.source, self.alignment)


def _read_raw(source: str, directory: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = directory or (FIXTURE_DIR if source == "synthetic" else CACHE_DIR)
    prefix = "synthetic_" if source == "synthetic" else ""
    p_eq, p_rt = d / f"{prefix}equity.parquet", d / f"{prefix}rates.parquet"
    if not p_eq.exists() or not p_rt.exists():
        hint = (
            "run `python scripts/make_fixture.py`"
            if source == "synthetic"
            else "run `python scripts/download_data.py`"
        )
        raise FileNotFoundError(f"missing {p_eq} / {p_rt}: {hint}")
    return pd.read_parquet(p_eq), pd.read_parquet(p_rt)


def load_market_data(
    source: str = "synthetic",
    start: dt.date | None = None,
    end: dt.date | None = None,
    max_ffill: int = 2,
    directory: Path | None = None,
    factors: FactorSet | None = None,
) -> MarketData:
    """Read the raw frames for ``source``, align them, and return :class:`MarketData`."""
    eq, rt = _read_raw(source, directory)
    fs = factors or FactorSet.default()
    levels, rep = align_sources(eq, rt, max_ffill=max_ffill)
    levels = levels[fs.names]
    if start is not None:
        levels = levels.loc[pd.Timestamp(start) :]
    if end is not None:
        levels = levels.loc[: pd.Timestamp(end)]
    return MarketData(levels, fs, source, rep)
