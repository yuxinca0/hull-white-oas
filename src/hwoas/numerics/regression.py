"""Linear least squares."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from hwoas.numerics.linalg import lu_factor, lu_solve


def fit_line(x: ArrayLike, y: ArrayLike) -> tuple[float, float]:
    """Least-squares line y = b0 + b1 x.

    Solves the normal equations X'X b = X'y by LU, with X = [1, x - mean(x)]; centring x makes X'X
    diagonal up to rounding. The intercept is returned for the uncentred x.

    Returns
    -------
    b0, b1 : float

    Raises
    ------
    ValueError
        If x and y differ in length, there are fewer than 2 points, or all x are equal.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2:
        raise ValueError("x and y must be 1-D arrays of the same length, at least 2")
    if x.max() == x.min():
        raise ValueError("all x are equal")
    m = x.mean()
    X = np.column_stack([np.ones_like(x), x - m])
    b = lu_solve(lu_factor(X.T @ X), X.T @ y)
    return float(b[0] - b[1] * m), float(b[1])
