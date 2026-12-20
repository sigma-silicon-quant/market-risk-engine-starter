"""VaR and ES estimators: historical, parametric, Monte Carlo, stressed, and attribution."""

from mre.var.historical import es_from_losses, var_from_losses

__all__ = ["es_from_losses", "var_from_losses"]
