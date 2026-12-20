# Milestones

Build in order. Keep the tests green before you move on and commit at least once per
milestone. After each milestone, write down what you built, your test results, and every number
you will quote in your README. When a milestone passes locally, add it to
`[tool.mre] completed_milestones` in `pyproject.toml` so CI holds you to it.

Conventions you must state in code and README: losses are positive; equity and VIX moves are log
returns; Treasury yield moves are absolute (decimal, 1 bp = 1e-4); 1-day horizon; VaR 99%, ES
97.5%; 500-day window; scenarios are instantaneous (no ageing of the book).

## M1 - Data, risk factors, pricing

**Build**
- `data/align.py: align_sources`: equity calendar is the master, yields forward-filled for at
  most `max_ffill` consecutive days, FRED percent converted to decimal, everything else dropped.
- `riskfactors.compute_moves` / `apply_moves` with the shift type of each factor.
- `curve.Curve`: bootstrap from FRED par yields (semi-annual coupons), linear zeros between
  nodes.
- `pricers/`: Black-Scholes price and Greeks; bond cash flows, price and analytic DV01; swap par
  rate and PV (single curve).
- `portfolio.Portfolio`: resolve USD notionals at the as-of date, value any `(n, F)` batch of
  states on any date, key-rate DV01 and parallel DV01.

**Acceptance criteria**
- Holiday on the bond calendar is forward-filled; a gap longer than the limit is dropped; rate-
  only days are dropped; equity closes are never filled.
- Par bonds at every pillar reprice to 1 within 1e-12.
- Bond and swap DV01 by central bump match the analytic DV01 within 1e-6 relative.
- Black-Scholes matches the closed form; Greeks match finite differences.
- Valuation round-trips on the fixture: zero move gives zero P&L; a move and its inverse
  restore the value; the book values on any historical date.

`pytest -m m1`

## M2 - Historical simulation VaR and ES

**Build**
- `scenarios.window_moves`, `scenario_states`.
- `var/historical.py`: VaR as an order statistic and ES as the mean of the worst `N(1-alpha)`
  losses; write down your convention.
- `Portfolio.sensitivity_pnl` (delta, delta-gamma-vega for the option, key-rate DV01 for rates)
  and `RiskEngine.hs`, `hs_sensitivity`, `ten_day`.
- Script: full reval vs sensitivity scatter for the option; where do they diverge?

**Acceptance criteria**
- HS VaR and ES on large normal and Student-t samples match the analytic values within
  sampling tolerance; exact values on a hand-made example.
- ES >= VaR at matching confidence.
- Full revaluation equals sensitivity P&L for the linear (cash equity) positions.
- Overlapping 10-day VaR is close to sqrt(10) x 1-day on i.i.d. data, and above it with
  positive autocorrelation.

## M3 - Parametric and Monte Carlo VaR

**Build**
- `var/parametric.py`: equal-weight and EWMA (lambda 0.94) zero-mean covariance; delta-normal
  VaR and ES.
- `Portfolio.delta_matrix` in factor-move units.
- `var/montecarlo.py`: multivariate normal and Student-t moves via Cholesky, Student-t rescaled
  to the same covariance; full revaluation; standard error of an MC quantile.
- Results table: HS / parametric / EWMA / MC-normal / MC-t, VaR 99% and ES 97.5%, with a
  paragraph explaining the differences.

**Acceptance criteria**
- Parametric VaR equals `z sqrt(d' Sigma d)` exactly; ES equals the normal closed form.
- EWMA weights match the RiskMetrics recursion.
- MC-normal on a linear book converges to the closed form within 3 standard errors.
- The Student-t simulation has the target covariance and fatter far tails.

## M4 - Stressed VaR and attribution

**Build**
- `var/stressed.py`: rolling VaR over every 250-day window of the full history for *today's*
  book; pick the worst; report its dates.
- `var/attribution.py`: Euler component VaR, standalone VaR, incremental VaR by removal (HS).
- Bar chart of component VaR.

**Acceptance criteria**
- Components sum to total parametric VaR within 1e-8 relative.
- On a synthetic regime-switch series the search finds the stressed regime.
- On the fixture the stressed window contains the 2008 crisis.
- A hedge has a negative component.

## M5 - Backtesting

**Build**
- `RiskEngine.backtest`: rolling 1-day 99% HS VaR over the last 250 and 500 days, using data up
  to each date only, vs hypothetical P&L of the static book.
- `backtest.py`: Kupiec POF, Christoffersen independence and conditional coverage, Basel
  traffic light (binomial cut-offs) and plus-factor, Acerbi-Szekely Z2.
- Exceedance plot: P&L vs -VaR with exceptions marked.
- Optional (M5b): volatility-weighted (Hull-White) HS, and its effect on the backtest.

**Acceptance criteria**
- Kupiec LR matches hand-computed values; traffic-light thresholds are exactly green 0-4,
  yellow 5-9, red 10+ at 99% over 250 days.
- Clustered exceptions fail independence while passing POF.
- No look-ahead in the rolling backtest.

## M6 - Serve it

**Build**
- FastAPI: `GET /health`, `/var`, `/es`, `/attribution`, `/backtest`, `POST /portfolio`
  (pydantic validation), documented response models, OpenAPI at `/docs`.
- Dockerfile: slim image, non-root user; `docker run` instructions in your README.
- GitHub Actions: lint, tests, Docker build (uncomment the job in `ci.yml`).
- README: architecture diagram, headline results table, backtest plot, run instructions,
  methodology choices with justification, limitations, what you'd do next.

**Acceptance criteria**
- Every endpoint tested with `TestClient` on the fixture, no network.
- Bad parameters return 422; duplicate position ids and unknown tickers are rejected.
- Components from `/attribution` sum to the total.
