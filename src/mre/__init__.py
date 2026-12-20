"""Market risk engine: VaR and ES by historical simulation, parametric and Monte Carlo methods,
stressed VaR, attribution and backtesting for a small multi-asset book.

Conventions used everywhere in the package (see ``README.md``):

* P&L is positive for a gain. **Losses are positive** numbers: ``loss = -pnl``.
* VaR and ES are reported as positive USD amounts of loss.
* Equity and VIX moves are **log** returns; Treasury par-yield moves are **absolute** changes
  in decimal (1 bp = 1e-4).
* The horizon is 1 business day unless stated; scenarios are applied instantaneously to the
  as-of market state, with no ageing of the book (no theta, no carry).
"""

__version__ = "0.1.0"
