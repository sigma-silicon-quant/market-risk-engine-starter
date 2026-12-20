"""Market data: download and cache (yfinance, FRED), the synthetic fixture, and alignment."""

from mre.data.align import align_sources
from mre.data.store import MarketData, load_market_data

__all__ = ["MarketData", "align_sources", "load_market_data"]
