"""B-spline interpolation of degree 1 or 3, with basis functions from the Cox-de Boor recursion.

Degree 1 (linear spline):
    Knot vector (x_0, x_0, x_1, ..., x_{n-1}, x_n, x_n), giving n + 1 hat functions B_{i,1}
    with B_{i,1}(x_j) = 1 if i = j and 0 otherwise. The coefficients are the data values,
    c_i = y_i, so no linear system is solved. s is piecewise linear and s' is piecewise
    constant, right-continuous at interior knots.

Degree 3 (cubic spline), clamped at the left end and natural at the right end:
    Knot vector: the data points with each end repeated four times,
        (x_0, x_0, x_0, x_0, x_1, ..., x_{n-1}, x_n, x_n, x_n, x_n),
    giving n + 3 cubic basis functions B_{i,3}. The n + 3 coefficients solve

        s(x_0) = y_0,  s'(x_0) = left_slope,  s(x_j) = y_j (j = 1..n-1),  s''(x_n) = 0,  s(x_n) = y_n,

    and in this row order the system is tridiagonal.

In both cases s(x) = sum_i c_i B_{i,k}(x).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from hwoas.numerics.linalg import solve_tridiagonal

DEGREES = (1, 3)


def basis(t: ArrayLike, knots: ArrayLike, k: int = 3, nu: int = 0) -> np.ndarray:
    """nu-th derivative of the degree-k B-spline basis functions at points t.

    Returns an array of shape (len(t), len(knots) - k - 1); row r holds
    B^(nu)_{i,k}(t_r) for every i. Terms with a zero denominator are 0.
    A point equal to the last knot belongs to the last non-empty interval.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    knots = np.asarray(knots, dtype=float)
    if nu > k:
        return np.zeros((len(t), len(knots) - k - 1))

    if k == 0:
        lo, hi = knots[:-1], knots[1:]
        B = ((t[:, None] >= lo) & (t[:, None] < hi)).astype(float)
        B[t == knots[-1], np.flatnonzero(lo < hi)[-1]] = 1.0
        return B

    prev = basis(t, knots, k - 1, nu - 1 if nu > 0 else 0)
    left = knots[k:-1] - knots[: -k - 1]     # t_{i+k} - t_i
    right = knots[k + 1:] - knots[1:-k]      # t_{i+k+1} - t_{i+1}

    if nu > 0:  # B'_{i,k} = k [B_{i,k-1} / (t_{i+k} - t_i) - B_{i+1,k-1} / (t_{i+k+1} - t_{i+1})]
        w_left = k * _safe_inverse(left)
        w_right = k * _safe_inverse(right)
        return prev[:, :-1] * w_left - prev[:, 1:] * w_right

    # Cox-de Boor: B_{i,k} = (t - t_i)/(t_{i+k} - t_i) B_{i,k-1} + (t_{i+k+1} - t)/(t_{i+k+1} - t_{i+1}) B_{i+1,k-1}
    w_left = (t[:, None] - knots[: -k - 1]) * _safe_inverse(left)
    w_right = (knots[k + 1:] - t[:, None]) * _safe_inverse(right)
    return w_left * prev[:, :-1] + w_right * prev[:, 1:]


def _safe_inverse(d: np.ndarray) -> np.ndarray:
    return np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)


class BSpline:
    """B-spline through (x, y): linear (degree 1) or cubic (degree 3).

    Parameters
    ----------
    x : array of float
        Data points, strictly increasing, at least 2.
    y : array of float
        Values at x.
    left_slope : float or None
        First derivative at x_0. Required for degree 3; must be None for degree 1.
    degree : {1, 3}, default 3
        1: linear spline, c_i = y_i.
        3: cubic spline with s'(x_0) = left_slope and s''(x_n) = 0.

    Attributes
    ----------
    degree : int
    knots : array of float, length n + 1 + 2 * degree
    coefficients : array of float, length n + degree
    """

    def __init__(self, x: ArrayLike, y: ArrayLike, left_slope: float | None = None, degree: int = 3) -> None:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 1 or x.shape != y.shape:
            raise ValueError("x and y must be 1-D arrays of the same length")
        if len(x) < 2:
            raise ValueError("Need at least 2 points")
        if np.any(np.diff(x) <= 0):
            raise ValueError("x must be strictly increasing")
        if degree not in DEGREES:
            raise ValueError(f"degree must be one of {DEGREES}")
        if degree == 3 and left_slope is None:
            raise ValueError("degree 3 needs left_slope")
        if degree == 1 and left_slope is not None:
            raise ValueError("left_slope applies only to degree 3")

        self.x = x
        self.degree = degree
        self.knots = np.r_[[x[0]] * degree, x, [x[-1]] * degree]

        if degree == 1:
            self.coefficients = y.copy()
            return

        A = np.vstack([
            basis(x[0], self.knots),
            basis(x[0], self.knots, nu=1),
            basis(x[1:-1], self.knots),
            basis(x[-1], self.knots, nu=2),
            basis(x[-1], self.knots),
        ])
        rhs = np.r_[y[0], left_slope, y[1:-1], 0.0, y[-1]]
        self.coefficients = solve_tridiagonal(np.diag(A, -1), np.diag(A), np.diag(A, 1), rhs)

    def __call__(self, t: ArrayLike, nu: int = 0) -> np.ndarray:
        """s(t), or its nu-th derivative; nan outside [x_0, x_n]."""
        t = np.asarray(t, dtype=float)
        flat = t.ravel()
        out = basis(flat, self.knots, k=self.degree, nu=nu) @ self.coefficients
        out[(flat < self.x[0]) | (flat > self.x[-1])] = np.nan
        return out.reshape(t.shape)
