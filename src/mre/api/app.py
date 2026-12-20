"""FastAPI app skeleton. Run with ``uvicorn mre.api.app:app`` (docs at ``/docs``).

Provided: the app object and ``GET /health``. Milestone 6 adds, using the models in
:mod:`mre.api.models` and the :class:`mre.engine.RiskEngine`:

* ``GET /var?method=hs|parametric|parametric_ewma|mc_normal|mc_t&confidence=0.99&horizon=1``
* ``GET /es?...``
* ``GET /attribution``
* ``GET /backtest?days=250``
* ``POST /portfolio`` (validate a JSON book with :class:`mre.config.PortfolioSpec`,
  reprice it, return VaR/ES)

Build the engine once at start-up (FastAPI ``lifespan``), never per request, and reject bad
query parameters with 422 before they reach the engine.
"""

from __future__ import annotations

import os

from fastapi import FastAPI

from mre import __version__
from mre.api.models import Health
from mre.config import load_portfolio, load_settings

app = FastAPI(
    title="Market Risk Engine",
    version=__version__,
    description="VaR and ES for a static multi-asset test book. Losses are positive USD numbers.",
)


@app.get("/health", response_model=Health)
def health() -> Health:
    s = load_settings()
    return Health(
        version=__version__,
        asof=s.asof_date,
        data_source=os.environ.get("MRE_DATA_SOURCE", s.data.source),
        n_positions=len(load_portfolio().positions),
    )
