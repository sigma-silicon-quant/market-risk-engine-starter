"""VaR attribution: component (Euler), marginal and incremental VaR.

* **Component VaR** (parametric, Euler): VaR is homogeneous of degree one in position sizes, so
  ``VaR = sum_p w_p dVaR/dw_p``. With ``d_p`` the delta vector of position ``p`` and ``d`` the
  book total, ``C_p = z_alpha d_p' Sigma d / sigma_P``. The components sum to VaR exactly (up to
  floating point); a negative component is a hedge.
* **Marginal VaR**: ``dVaR/dw_p`` per unit of position scale. Reported per USD 1m of position
  notional (``C_p / notional_p * 1e6``): "how much VaR does one more million of this add?"
* **Incremental VaR** (HS, full revaluation): ``VaR(book) - VaR(book without p)``. It is the
  number a desk head wants for a "should we unwind this?" decision, and it does not sum to VaR.
"""

from __future__ import annotations

from mre.riskfactors import FloatArray


def component_var(delta_matrix: FloatArray, cov: FloatArray, alpha: float) -> FloatArray:
    """Euler components ``(P,)``; ``delta_matrix`` is ``(P, F)``."""
    raise NotImplementedError("Milestone M4: Euler: z d_p' Sigma d / sigma_P")


def standalone_var(delta_matrix: FloatArray, cov: FloatArray, alpha: float) -> FloatArray:
    """Parametric VaR of each position on its own, ``(P,)``."""
    raise NotImplementedError("Milestone M4: parametric VaR of each position alone")


def incremental_var_hs(position_pnl: FloatArray, alpha: float) -> FloatArray:
    """HS incremental VaR ``(P,)`` from scenario P&L by position ``(n, P)``."""
    raise NotImplementedError("Milestone M4: VaR(book) - VaR(book without p)")
