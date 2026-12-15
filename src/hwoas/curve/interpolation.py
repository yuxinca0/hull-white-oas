"""Interpolation of TR(0,T) = T * R(0,T) = -ln P(0,T).

T <= cutoff: linear in TR (piecewise-constant forwards).
T >  cutoff: cubic spline in TR on the knots from the cutoff onward,
             clamped to the last linear slope at the cutoff, natural (TR'' = 0) at the last knot.
Extrapolation: flat zero rate before the first knot, flat forward after the last.
"""

import numpy as np
from scipy.interpolate import CubicSpline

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

    def __init__(self, T_knots, TR_knots, cutoff: float | None = DEFAULT_CUTOFF):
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
        self._spline: CubicSpline | None = None

        if cutoff is not None and cutoff < T[-1]:
            hits = np.flatnonzero(np.isclose(T, cutoff, rtol=0.0, atol=1e-9))
            if len(hits) == 0:
                raise ValueError(f"cutoff {cutoff} must be one of the knots")
            if hits[0] == 0:
                raise ValueError("cutoff must not be the first knot")
            self._i_cut = int(hits[0])
            self._spline = self._build_spline(self._i_cut)

        # forward rate at the last knot, kept constant beyond it
        self._end_slope = float(self._slope_inside(np.array([T[-1]]))[0])

    def tr(self, t):
        """TR(0,t) = -ln P(0,t)."""
        t = np.asarray(t, dtype=float)
        T0, Tn = self.T[0], self.T[-1]
        out = self._tr_inside(np.clip(t, T0, Tn))
        out = np.where(t < T0, t * self.TR[0] / T0, out)
        out = np.where(t > Tn, self.TR[-1] + self._end_slope * (t - Tn), out)
        return out

    def forward(self, t):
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

    def _build_spline(self, i: int) -> CubicSpline:
        """Spline through knots i..n: clamped to the last linear slope, natural at the end."""
        T, TR = self.T, self.TR
        slope_left = (TR[i] - TR[i - 1]) / (T[i] - T[i - 1])
        return CubicSpline(T[i:], TR[i:], bc_type=((1, slope_left), (2, 0.0)))

    def _tr_inside(self, t):
        k = self._i_cut + 1
        lin = np.interp(t, self.T[:k], self.TR[:k])
        if self._spline is None:
            return lin
        return np.where(t > self.T[self._i_cut], self._spline(t), lin)

    def _slope_inside(self, t):
        k = self._i_cut + 1
        T, TR = self.T[:k], self.TR[:k]
        slopes = np.diff(TR) / np.diff(T)
        seg = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(slopes) - 1)
        lin = slopes[seg]
        if self._spline is None:
            return lin
        return np.where(t >= self.T[self._i_cut], self._spline(t, 1), lin)
