"""Download market data into data/cache/ (git-ignored; never commit it).

pip install -e ".[data]"
python scripts/download_data.py            # 2007-01-03 to the as-of date in settings.yaml
# then set data.source: market in config/settings.yaml and run scripts/run_all.py
"""

from __future__ import annotations

import argparse
import datetime as dt

from _common import ROOT

from mre.config import load_settings
from mre.data.align import align_sources
from mre.data.download import download_all


def main() -> None:
    s = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=dt.date.fromisoformat, default=s.data.start)
    ap.add_argument("--end", type=dt.date.fromisoformat, default=s.asof_date)
    a = ap.parse_args()
    p_eq, p_rt = download_all(ROOT / "data" / "cache", a.start, a.end)
    import pandas as pd

    _, rep = align_sources(pd.read_parquet(p_eq), pd.read_parquet(p_rt), s.data.max_ffill_days)
    print(f"cached {p_eq.name}, {p_rt.name}: {rep}")


if __name__ == "__main__":
    main()
