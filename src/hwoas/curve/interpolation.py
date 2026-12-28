"""Interpolation of TR(0,T) = T * R(0,T) = -ln P(0,T).

T <= cutoff: linear B-spline (degree 1) in TR on the knots up to the cutoff
             (piecewise-constant forwards, right-continuous at knots).
T >  cutoff: cubic B-spline in TR on the knots from the cutoff onward,
             clamped to the last linear slope at the cutoff, natural (TR'' = 0) at the last knot.
Extrapolation: flat zero rate before the first knot, flat forward after the last.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from hwoas.numerics.bspline import BSpline

DEFAULT_CUTOFF = 3.0


class TRInterpolator:
    """Continuous TR(0,T) = -ln P(0,T) through given knots.

    Parameters
    ----------
    T_knots : array of float
        Maturities in years, positive and strictly increasing.
    TR_knots : array of float
        TR at each maturity, from the bootstrap.
    cutoff : float or None, default 3.0
        Knot where linear interpolation switches to the spline.
        None means linear everywhere.

    Examples
    --------
    >>> curve = TRInterpolator(T_knots, TR_knots, cutoff=3.0)
    >>> curve.tr(2.85)        # TR at 2.85 years
    >>> curve.forward(15.0)   # forward rate at 15 years
    """

    def __init__(self, T_knots: ArrayLike, TR_knots: ArrayLike, cutoff: float | None = DEFAULT_CUTOFF) -> None:
        T = np.asarray(T_knots, dtype=float)
        TR = np.asarray(TR_knots, dtype=float)

        if T.ndim != 1 or T.shape != TR.shape:
            raise ValueError("T_knots and TR_knots must be 1-D arrays of the same length")
        if len(T) < 2:
            raise ValueError("Need at least 2 knots")
        if T[0] <= 0 or np.any(np.diff(T) <= 0):
            raise ValueError("T_knots must be positive and strictly increasing")

        self.T = T
        self.TR = TR
        self.cutoff = cutoff
        self._i_cut = len(T) - 1  # last knot handled by the linear part
        self._spline: BSpline | None = None

        if cutoff is not None and cutoff < T[-1]:
            hits = np.flatnonzero(np.isclose(T, cutoff, rtol=0.0, atol=1e-9))
            if len(hits) == 0:
                raise ValueError(f"cutoff {cutoff} must be one of the knots")
            if hits[0] == 0:
                raise ValueError("cutoff must not be the first knot")
            self._i_cut = int(hits[0])
            self._spline = self._build_spline(self._i_cut)

        k = self._i_cut + 1
        self._linear = BSpline(T[:k], TR[:k], degree=1)

        # forward rate at the last knot, kept constant beyond it
        self._end_slope = float(self._slope_inside(np.array([T[-1]]))[0])

    def tr(self, t: ArrayLike) -> np.ndarray:
        """TR(0,t) = -ln P(0,t)."""
        t = np.asarray(t, dtype=float)
        T0, Tn = self.T[0], self.T[-1]
        out = self._tr_inside(np.clip(t, T0, Tn))
        out = np.where(t < T0, t * self.TR[0] / T0, out)
        out = np.where(t > Tn, self.TR[-1] + self._end_slope * (t - Tn), out)
        return out

    def forward(self, t: ArrayLike) -> np.ndarray:
        """Instantaneous forward f(0,t) = dTR/dt, exact (no finite differences).

        On the linear part a knot belongs to the segment on its right, so the
        piecewise-constant forward is right-continuous.
        """
        t = np.asarray(t, dtype=float)
        T0, Tn = self.T[0], self.T[-1]
        out = self._slope_inside(np.clip(t, T0, Tn))
        out = np.where(t < T0, self.TR[0] / T0, out)
        out = np.where(t > Tn, self._end_slope, out)
        return out

    def tr_weights(self, t: ArrayLike) -> np.ndarray:
        """Sensitivity of TR(0,t) to each knot value: W[a, j] = dTR(t_a) / dTR_j.

        TR is linear in the knot values (the clamped slope at the cutoff is itself a
        linear combination of knots), so W is exact: column j is the interpolant
        through the unit vector e_j.
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        n = len(self.T)
        W = np.empty((len(t), n))
        for j in range(n):
            e = np.zeros(n)
            e[j] = 1.0
            W[:, j] = type(self)(self.T, e, self.cutoff).tr(t)
        return W

    def _build_spline(self, i: int) -> BSpline:
        """Spline through knots i..n: clamped to the last linear slope, natural at the end."""
        T, TR = self.T, self.TR
        slope_left = (TR[i] - TR[i - 1]) / (T[i] - T[i - 1])
        return BSpline(T[i:], TR[i:], slope_left, degree=3)

    def _tr_inside(self, t: np.ndarray) -> np.ndarray:
        lin = self._linear(t)
        if self._spline is None:
            return lin
        return np.where(t > self.T[self._i_cut], self._spline(t), lin)

    def _slope_inside(self, t: np.ndarray) -> np.ndarray:
        lin = self._linear(t, 1)
        if self._spline is None:
            return lin
        return np.where(t >= self.T[self._i_cut], self._spline(t, 1), lin)
