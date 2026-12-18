"""Tests for hwoas.numerics.bspline.

Data: the 2026-11-23 Treasury par yields, with y = T * par yield used as function
values: the 1M-3Y tenors for the linear spline, the 3Y-30Y tenors for the cubic spline. The bootstrap is not built yet, so these are
not the curve's TR knots; the tests check the spline, not the market curve.

Benchmarks, cubic: SciPy (make_interp_spline, CubicSpline, BSpline) and a direct
solve of the 4n x 4n piecewise-cubic system (FixedIncome2025 notes, 5.25).
Benchmarks, linear: numpy.interp and the Newton form of the degree-1 interpolating
polynomial on each interval (numerical analysis notes, 10/01).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import interpolate

from hwoas.numerics.bspline import BSpline, basis

DATA = Path(__file__).resolve().parents[1] / "data" / "processed" / "par_yields_2026-11-23.csv"
_df = pd.read_csv(DATA)
_T = _df["tenor_years"].to_numpy()
_Y = _T * _df["par_yield"].to_numpy()
_I = int(np.flatnonzero(np.isclose(_T, 3.0))[0])

X, Y = _T[_I:], _Y[_I:]                                    # 3, 5, 7, 10, 20, 30Y
SLOPE = (_Y[_I] - _Y[_I - 1]) / (_T[_I] - _T[_I - 1])     # 2Y-3Y linear slope
GRID = np.linspace(X[0], X[-1], 541)


@pytest.fixture
def spline():
    return BSpline(X, Y, SLOPE)


def dense_piecewise_cubic(x, y, left_slope):
    """Solve for a_i, b_i, c_i, d_i of s_i(u) = a u^3 + b u^2 + c u + d, u = x - x_i."""
    n = len(x) - 1
    h = np.diff(x)
    A, rhs = np.zeros((4 * n, 4 * n)), np.zeros(4 * n)
    row = 0

    def put(coefs, value):
        nonlocal row
        for col, v in coefs:
            A[row, col] = v
        rhs[row] = value
        row += 1

    for i in range(n):
        j = 4 * i
        put([(j + 3, 1.0)], y[i])                                                  # s_i(x_i)
        put([(j, h[i] ** 3), (j + 1, h[i] ** 2), (j + 2, h[i]), (j + 3, 1.0)], y[i + 1])  # s_i(x_{i+1})
    for i in range(n - 1):
        j, k = 4 * i, 4 * (i + 1)
        put([(j, 3 * h[i] ** 2), (j + 1, 2 * h[i]), (j + 2, 1.0), (k + 2, -1.0)], 0.0)   # s'
        put([(j, 6 * h[i]), (j + 1, 2.0), (k + 1, -2.0)], 0.0)                          # s''
    put([(2, 1.0)], left_slope)                                                 # s'(x_0)
    put([(4 * n - 4, 6 * h[-1]), (4 * n - 3, 2.0)], 0.0)                         # s''(x_n) = 0
    coef = np.linalg.solve(A, rhs).reshape(n, 4)

    def evaluate(t):
        i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, n - 1)
        u = t - x[i]
        a, b, c, d = coef[i].T
        return ((a * u + b) * u + c) * u + d

    return evaluate


def test_knots_and_coefficients_match_scipy(spline):
    ref = interpolate.make_interp_spline(X, Y, k=3, bc_type=([(1, SLOPE)], [(2, 0.0)]))
    assert np.array_equal(spline.knots, ref.t)
    assert np.allclose(spline.coefficients, ref.c, rtol=0, atol=1e-12)


@pytest.mark.parametrize("nu", [0, 1, 2])
def test_basis_matches_scipy(spline, nu):
    B = basis(GRID, spline.knots, nu=nu)
    eye = np.eye(len(spline.coefficients))
    ref = np.column_stack([interpolate.BSpline(spline.knots, e, 3)(GRID, nu) for e in eye])
    assert np.allclose(B, ref, rtol=0, atol=1e-12)


def test_basis_partition_of_unity_and_nonnegative(spline):
    B = basis(GRID, spline.knots)
    assert np.allclose(B.sum(axis=1), 1.0, atol=1e-14)
    assert (B >= 0).all()


@pytest.mark.parametrize("nu", [0, 1, 2])
def test_matches_scipy_cubic_spline(spline, nu):
    ref = interpolate.CubicSpline(X, Y, bc_type=((1, SLOPE), (2, 0.0)))
    assert np.allclose(spline(GRID, nu), ref(GRID, nu), rtol=0, atol=1e-12)


def test_matches_direct_piecewise_cubic_solve(spline):
    ref = dense_piecewise_cubic(X, Y, SLOPE)
    assert np.allclose(spline(GRID), ref(GRID), rtol=0, atol=1e-12)


def test_interpolates_and_meets_end_conditions(spline):
    assert np.allclose(spline(X), Y, rtol=0, atol=1e-14)
    assert spline(X[0], 1) == pytest.approx(SLOPE, abs=1e-14)
    assert spline(X[-1], 2) == pytest.approx(0.0, abs=1e-14)


def test_nan_outside_range(spline):
    assert np.isnan(spline(np.array([X[0] - 0.1, X[-1] + 0.1]))).all()


def test_two_points():
    s = BSpline(X[:2], Y[:2], SLOPE)
    ref = interpolate.CubicSpline(X[:2], Y[:2], bc_type=((1, SLOPE), (2, 0.0)))
    t = np.linspace(X[0], X[1], 11)
    assert np.allclose(s(t), ref(t), rtol=0, atol=1e-14)


@pytest.mark.parametrize("x, y", [
    ([3.0, 5.0], [1.0]),           # length mismatch
    ([3.0], [1.0]),                # one point
    ([3.0, 3.0, 5.0], [1, 2, 3]),  # not increasing
])
def test_bad_inputs_raise(x, y):
    with pytest.raises(ValueError):
        BSpline(x, y, 0.0)



def test_lu_without_pivoting_is_safe(spline):
    """The cubic system on the 3-30Y knots is tridiagonal, its LU pivots stay well away
    from zero, and it is well conditioned, so solving it without pivoting is safe."""
    k = spline.knots
    A = np.vstack([
        basis(X[0], k), basis(X[0], k, nu=1), basis(X[1:-1], k), basis(X[-1], k, nu=2), basis(X[-1], k),
    ])
    lower, diag, upper = np.diag(A, -1), np.diag(A), np.diag(A, 1)
    assert np.array_equal(A, np.diag(lower, -1) + np.diag(diag) + np.diag(upper, 1))   # tridiagonal

    pivots = [diag[0]]                                   # u_0 = d_0, u_i = d_i - (a_i / u_{i-1}) c_{i-1}
    for i in range(1, len(diag)):
        pivots.append(diag[i] - lower[i - 1] / pivots[-1] * upper[i - 1])
    relative = np.abs(pivots) / np.abs(A).max(axis=1)    # pivot relative to the size of its row
    assert relative.min() > 0.5                          # 0.81 on the 2026-11-23 tenors

    assert np.linalg.cond(A) < 100                       # 24.0 on the 2026-11-23 tenors


# ----------------------------------------------------------------- degree 1

X1, Y1 = _T[: _I + 1], _Y[: _I + 1]                        # 1M, 1.5M, ..., 3Y
GRID1 = np.unique(np.r_[np.linspace(X1[0], X1[-1], 401), X1])


@pytest.fixture
def linear():
    return BSpline(X1, Y1, degree=1)


def newton_p1(x, y, t):
    """On the interval [x_i, x_{i+1}) holding t: P1(t) = y_i + y[x_i, x_{i+1}] (t - x_i)."""
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
    divided_difference = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    return y[i] + divided_difference * (t - x[i]), divided_difference


def test_linear_knots_and_coefficients(linear):
    assert np.array_equal(linear.knots, np.r_[X1[0], X1, X1[-1]])
    assert np.array_equal(linear.coefficients, Y1)


def test_linear_basis_is_hat_functions(linear):
    B = basis(X1, linear.knots, k=1)
    assert np.allclose(B, np.eye(len(X1)), rtol=0, atol=1e-15)     # B_{i,1}(x_j) = 1 if i = j
    B = basis(GRID1, linear.knots, k=1)
    assert np.allclose(B.sum(axis=1), 1.0, rtol=0, atol=1e-14)
    assert (B >= 0).all()


def test_linear_matches_np_interp(linear):
    assert np.allclose(linear(GRID1), np.interp(GRID1, X1, Y1), rtol=0, atol=1e-15)


def test_linear_matches_newton_form(linear):
    value, slope = newton_p1(X1, Y1, GRID1)
    assert np.allclose(linear(GRID1), value, rtol=0, atol=1e-15)
    assert np.allclose(linear(GRID1, 1), slope, rtol=0, atol=1e-13)


def test_linear_derivative_is_right_continuous_step(linear):
    slopes = np.diff(Y1) / np.diff(X1)
    assert np.allclose(linear(X1[:-1], 1), slopes, rtol=0, atol=1e-13)   # value at a knot: segment on its right
    assert linear(X1[-1], 1) == pytest.approx(slopes[-1], abs=1e-13)    # last knot: last segment
    mid = 0.5 * (X1[:-1] + X1[1:])
    assert np.allclose(linear(mid, 1), slopes, rtol=0, atol=1e-13)
    assert np.allclose(linear(GRID1, 2), 0.0, rtol=0, atol=0)


@pytest.mark.parametrize("left_slope, degree", [(0.0, 1), (None, 3), (None, 2)])
def test_degree_arguments_checked(left_slope, degree):
    with pytest.raises(ValueError):
        BSpline(X1, Y1, left_slope, degree=degree)
