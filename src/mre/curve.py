"""Discount curve from Treasury constant-maturity par yields (single curve).

Construction (stated, because every number downstream depends on it):

1. FRED CMT yields at 1, 2, 5, 10, 30 years are **par yields with semi-annual coupons**.
2. Par yields are interpolated **linearly in maturity** onto a semi-annual grid
   ``0.5, 1.0, ..., 30.0`` (flat below 1y). Linear interpolation of par yields is the usual
   convention for the CMT curve itself.
3. Discount factors are **bootstrapped** exactly on that grid: a par bond with coupon ``c_j``
   maturing at ``t_j`` prices at 1, so
   ``DF_j = (1 - c_j/2 * sum_{i<j} DF_i) / (1 + c_j/2)``.
4. Between grid points, **continuously compounded zero rates are interpolated linearly**;
   flat extrapolation outside ``[0.5, 30]``.

Everything is vectorised over scenarios: par yields ``(n, 5)`` give ``n`` curves at once.

Simplifications: one curve for discounting and forwarding (Project 03 builds a proper
OIS-discounted multi-curve), no day-count or calendar detail inside the curve (times are
ACT/365.25 year fractions), no smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mre.riskfactors import RATE_TENORS, FloatArray

GRID = np.arange(1, 61) * 0.5  # 0.5y .. 30y


@dataclass(frozen=True)
class Curve:
    """A batch of ``n`` zero curves on :data:`GRID`; ``zeros`` has shape ``(n, 60)``."""

    zeros: FloatArray

    @classmethod
    def from_par_yields(cls, par: FloatArray, tenors: tuple[float, ...] = RATE_TENORS) -> Curve:
        """Bootstrap from par yields in decimal, shape ``(n, k)`` or ``(k,)``."""
        raise NotImplementedError("Milestone M1: par yields on the grid, bootstrap DFs, zeros")

    @property
    def n(self) -> int:
        return int(self.zeros.shape[0])

    def zero_rate(self, t: FloatArray) -> FloatArray:
        """Continuously compounded zero rates at times ``t`` (years), shape ``(n, len(t))``."""
        raise NotImplementedError(
            "Milestone M1: linear interpolation of zeros on GRID, flat outside"
        )

    def discount(self, t: FloatArray) -> FloatArray:
        """Discount factors ``exp(-z(t) t)`` at times ``t``, shape ``(n, len(t))``."""
        raise NotImplementedError("Milestone M1: exp(-z(t) t)")

    def shifted(self, dz: float) -> Curve:
        """Parallel shift of the zero curve by ``dz`` (decimal); used for analytic-style DV01."""
        return Curve(self.zeros + dz)


def _interp_rows(p: FloatArray, t: FloatArray) -> FloatArray:
    """Row-wise linear interpolation of ``p`` (n, k) at :data:`GRID` with flat ends, vectorised."""
    raise NotImplementedError("Milestone M1: row-wise linear interpolation with flat ends")
