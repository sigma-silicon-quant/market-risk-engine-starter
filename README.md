# market-risk-engine-starter

Starter template for **Project 04 of "Quant projects that get you hired": a market risk engine**.
You will build what a bank's market risk function runs overnight, scaled down but
methodologically correct: historical, parametric and Monte Carlo **VaR and Expected
Shortfall** with full revaluation, stressed VaR, attribution, regulatory-style **backtesting**,
and a **FastAPI** service in Docker.

Click **Use this template** to create your own repository, then work through
[`MILESTONES.md`](MILESTONES.md).

## What's in the box

- The package layout and public API (`src/mre/`), with every function you need to write
  raising `NotImplementedError("Milestone Mx: ...")` and a docstring stating its contract.
- About 85 tests grouped by milestone (`pytest -m m1` ... `-m m6`).
- A **synthetic market fixture** (`data/fixture/`): 19 years of equities, VIX and Treasury par
  yields with fat tails, volatility clustering and stress episodes, so everything runs offline.
- Provided and working: config loading (`config/`, pydantic models), the fixture generator,
  calendars, data loading, the yfinance/FRED downloader, chart helpers, and a FastAPI skeleton
  with `/health`.

## The test book (`config/portfolio.yaml`)

Four equities (three long, one short), a long index ETF, a long European call on the ETF
(Black-Scholes, vol = VIX/100), a long 10y Treasury-style bond and a 5y pay-fixed swap, both off a
curve bootstrapped from FRED par yields.

## Quick start

```bash
pip install -e ".[dev]"
pytest -m "not pending"      # only provided tests run until you complete milestones
pytest -m m1                 # run one milestone's tests while you build it
```

Real data (optional): `pip install -e ".[data]"`, `python scripts/download_data.py`, then set
`data.source: market` in `config/settings.yaml`. Downloaded data goes to `data/cache/`, which is
git-ignored: vendor data must not be committed to a public repository.

## What you'll build

| Milestone | What | Tests |
|---|---|---|
| M1 | Data alignment, risk factors and shifts, curve bootstrap, BS/bond/swap pricers, portfolio valuation | `tests/test_m1_data_pricing.py` |
| M2 | Full-revaluation historical VaR/ES; sensitivity-based P&L; 10-day by sqrt(10) vs overlapping | `tests/test_m2_historical.py` |
| M3 | Delta-normal VaR (equal weight, EWMA); Monte Carlo normal and Student-t | `tests/test_m3_parametric_mc.py` |
| M4 | Stressed VaR window search; component, marginal and incremental VaR | `tests/test_m4_stressed_attribution.py` |
| M5 | Backtesting: Kupiec, Christoffersen, Basel traffic light, ES backtest | `tests/test_m5_backtest.py` |
| M6 | FastAPI service, Docker, CI, README | `tests/test_m6_api.py` |

The CI workflow runs ruff, black, mypy (strict) and the tests for every milestone you have listed
in `[tool.mre] completed_milestones` in `pyproject.toml`. Add a milestone when it passes
locally, and CI then holds you to it.

## Rules of the road

- Python 3.11+, no C++. numpy, scipy, pandas, pyarrow, matplotlib, fastapi, pydantic v2, pytest.
- State every convention: loss sign, shift type per factor, horizon, confidence, window,
  quantile definition, scaling method.
- Deterministic: fixed seeds, fixed as-of date; every number in your README comes from a script.
- If a backtest comes out yellow or red, keep it and explain it. That is interview material.

---

Want the full Tailwise Risk build pack - methodology guide, the 20 interview questions a market risk panel
will ask on this project with model answers, common mistakes, and an interview-ready checklist? → https://topmate.io/darshan_ahire
