"""Download equity/VIX closes (yfinance) and Treasury par yields (FRED) into ``data/cache/``.

Vendor data is cached locally as parquet and is **never committed** (``data/cache/`` is in
``.gitignore``): Yahoo's terms do not allow redistribution, and a repository is redistribution.

Equities use split- and dividend-adjusted closes (``auto_adjust=True``) so that daily log
returns are total returns. FRED series DGS1..DGS30 are constant-maturity par yields in percent
(bond-equivalent, semi-annual compounding); FRED writes "." for days without a value.
"""

from __future__ import annotations

import datetime as dt
import io
import urllib.request
from pathlib import Path

import pandas as pd

from mre.riskfactors import EQUITY_TICKERS, RATE_FACTORS

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}&coed={end}"


def fetch_fred(series: str, start: dt.date, end: dt.date, timeout: float = 30.0) -> pd.Series:
    """One FRED series as a float Series in percent, NaN where FRED has '.'."""
    url = FRED_URL.format(series=series, start=start.isoformat(), end=end.isoformat())
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - fixed https host
        raw = resp.read().decode()
    df = pd.read_csv(io.StringIO(raw), na_values=["."])
    date_col = df.columns[0]  # "observation_date" (current) or "DATE" (older format)
    s = pd.Series(
        pd.to_numeric(df[series], errors="coerce").to_numpy(),
        index=pd.to_datetime(df[date_col]),
        name=series,
    )
    s.index.name = "date"
    return s


def fetch_yahoo(tickers: list[str], start: dt.date, end: dt.date) -> pd.DataFrame:
    """Adjusted closes for ``tickers`` plus ``^VIX`` (renamed ``VIX``)."""
    import yfinance as yf  # optional dependency: pip install -e ".[data]"

    syms = [*tickers, "^VIX"]
    raw = yf.download(
        syms,
        start=start.isoformat(),
        end=(end + dt.timedelta(days=1)).isoformat(),
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    close = raw["Close"][syms].rename(columns={"^VIX": "VIX"})
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "date"
    out: pd.DataFrame = close.dropna(how="all")
    return out


def download_all(cache_dir: Path, start: dt.date, end: dt.date) -> tuple[Path, Path]:
    """Download both sources and write ``equity.parquet`` and ``rates.parquet``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    eq = fetch_yahoo(list(EQUITY_TICKERS), start, end)
    rt = pd.concat([fetch_fred(s, start, end) for s in RATE_FACTORS], axis=1)
    p_eq, p_rt = cache_dir / "equity.parquet", cache_dir / "rates.parquet"
    eq.to_parquet(p_eq)
    rt.to_parquet(p_rt)
    return p_eq, p_rt
