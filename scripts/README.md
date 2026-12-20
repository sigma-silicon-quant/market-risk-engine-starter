# Scripts to write

Every number in your README should come from a script here that reproduces it. Write one
script per report and save its outputs to `reports/`. `_common.py` (provided) has the chart
style, a Markdown table helper and the report header.

| Script | Produces |
|---|---|
| `m1_data_pricing.py` | alignment counts, as-of factor levels, bootstrapped curve, book valuation, DV01 and option checks |
| `m2_historical.py` | HS VaR/ES; full reval vs delta vs delta-gamma; option scatter; loss histogram; 10-day table |
| `m3_parametric_mc.py` | method comparison table; EWMA vs equal-weight VaR through time; MC convergence; VaR by confidence level |
| `m4_stressed_attribution.py` | stressed window, rolling VaR plot; component/standalone/marginal/incremental table and bar chart |
| `m5_backtest.py` | test table for 250/500 days; traffic light; exception list; Z2; exceedance plot |
| `run_all.py` | runs everything above |

Provided: `make_fixture.py` (regenerates `data/fixture/`) and `download_data.py` (yfinance +
FRED into the git-ignored `data/cache/`).

Fix the seed in every script so the numbers in your README never drift.
