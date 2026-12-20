"""Monte Carlo VaR and ES: simulate factor moves, revalue the book in full.

Factor moves are drawn with zero mean and covariance ``Sigma`` (estimated from the HS window)
through its Cholesky factor ``L``:

* **normal**: ``x = L z``, ``z ~ N(0, I)``;
* **Student-t**: ``x = sqrt((nu - 2)/nu) L z / sqrt(W / nu)``, ``W ~ chi2(nu)``, a multivariate t
  rescaled so that its covariance is exactly ``Sigma``. With one shared ``W`` per scenario all
  factors are scaled together, which also creates tail dependence (joint crashes) that the
  normal copula lacks. ``nu = 5`` is fixed (stated); per-factor kurtosis in the data suggests
  4-6.

Because the t is rescaled to the same covariance, any difference to MC-normal is pure tail shape:
the t puts more mass near zero *and* in the tails, so its 95% VaR is *below* the normal one, the
two cross around 97-98%, and above that the t is higher and the gap widens with confidence.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np

from mre.riskfactors import FloatArray

Dist = Literal["normal", "t"]


def cholesky_psd(cov: FloatArray, jitter: float = 1e-14) -> FloatArray:
    """Cholesky factor, adding a tiny diagonal jitter if ``cov`` is only semi-definite."""
    raise NotImplementedError("Milestone M3: Cholesky with a small diagonal jitter fallback")


def simulate_moves(
    cov: FloatArray,
    n: int,
    dist: Dist = "normal",
    dof: float = 5.0,
    rng: np.random.Generator | int | None = None,
) -> FloatArray:
    """``(n, F)`` zero-mean factor moves with covariance ``cov``."""
    raise NotImplementedError("Milestone M3: L z for normal; rescaled multivariate t for 't'")


def mc_var_es(
    pnl_fn: Callable[[FloatArray], FloatArray],
    cov: FloatArray,
    n: int,
    alpha_var: float,
    alpha_es: float,
    dist: Dist = "normal",
    dof: float = 5.0,
    rng: np.random.Generator | int | None = None,
) -> tuple[float, float, FloatArray]:
    """``(VaR, ES, pnl)`` with ``pnl_fn`` mapping moves ``(n, F)`` to portfolio P&L ``(n,)``."""
    raise NotImplementedError("Milestone M3: simulate, revalue with pnl_fn, take VaR/ES")


def quantile_se(pnl: FloatArray, alpha: float) -> float:
    """Asymptotic standard error of an empirical alpha-quantile: sqrt(a(1-a)/n) / f(q),
    with the loss density f estimated by a Gaussian kernel at the quantile."""
    raise NotImplementedError("Milestone M3: sqrt(a(1-a)/n) / f(q), density by kernel")
