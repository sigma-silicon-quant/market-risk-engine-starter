"""Historical-simulation VaR and ES from a sample of scenario P&L.

Quantile convention (stated, since every HS number depends on it):

* ``losses = -pnl``. VaR at confidence ``alpha`` is the empirical **lower alpha-quantile** of the
  loss distribution, ``VaR = inf{l : F_N(l) >= alpha}``, i.e. the ``ceil(N alpha)``-th smallest
  loss. With N = 500 and alpha = 99% that is the 495th smallest loss = the **6th largest**. No
  interpolation between order statistics.
* ES at confidence ``alpha`` is the average of the worst ``m = N (1 - alpha)`` losses, with a
  fractional weight on the next one when ``m`` is not an integer (Acerbi-Tasche). With N = 500
  and alpha = 97.5%, m = 12.5: the 12 worst losses plus half of the 13th, divided by 12.5.
  This estimator is coherent and satisfies ES_alpha >= VaR_alpha at the same alpha.
"""

from __future__ import annotations

from dataclasses import dataclass

from mre.riskfactors import FloatArray

_EPS = 1e-9


def var_from_losses(losses: FloatArray, alpha: float) -> float:
    """Empirical VaR: the ``ceil(N alpha)``-th smallest loss."""
    raise NotImplementedError("Milestone M2: the ceil(N alpha)-th smallest loss")


def es_from_losses(losses: FloatArray, alpha: float) -> float:
    """Empirical ES: mean of the worst ``N (1 - alpha)`` losses with a fractional last weight."""
    raise NotImplementedError(
        "Milestone M2: mean of worst N(1-alpha) losses, fractional last weight"
    )


def var_es_from_pnl(pnl: FloatArray, alpha_var: float, alpha_es: float) -> tuple[float, float]:
    """``(VaR, ES)`` of a P&L sample (gains positive)."""
    raise NotImplementedError("Milestone M2: losses = -pnl")


@dataclass(frozen=True)
class RiskResult:
    """One VaR/ES estimate with what produced it."""

    method: str
    var: float
    es: float
    alpha_var: float
    alpha_es: float
    horizon: int
    n_scenarios: int
    pnl: FloatArray | None = None  # portfolio P&L per scenario, when kept

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "method": self.method,
            "var": self.var,
            "es": self.es,
            "alpha_var": self.alpha_var,
            "alpha_es": self.alpha_es,
            "horizon": self.horizon,
            "n_scenarios": self.n_scenarios,
        }
