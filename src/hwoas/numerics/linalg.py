"""Linear-system solvers."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def solve_tridiagonal(lower: ArrayLike, diag: ArrayLike, upper: ArrayLike, rhs: ArrayLike) -> np.ndarray:
    """Solve A x = rhs for tridiagonal A by LU decomposition, without pivoting.

    A = L U with L unit lower bidiagonal and U upper bidiagonal:
        u_0 = d_0,   l_i = a_i / u_{i-1},   u_i = d_i - l_i c_{i-1},
    then L y = rhs (forward) and U x = y (backward).
    For a tridiagonal matrix this is the Thomas algorithm.

    Parameters
    ----------
    lower : array of float, length n-1
        Sub-diagonal a_1, ..., a_{n-1} (A[i, i-1]).
    diag : array of float, length n
        Main diagonal d_0, ..., d_{n-1}.
    upper : array of float, length n-1
        Super-diagonal c_0, ..., c_{n-2} (A[i, i+1]).
    rhs : array of float, length n

    Returns
    -------
    x : array of float, length n

    Raises
    ------
    ValueError
        If the lengths do not match or a pivot u_i is zero.
    """
    a = np.asarray(lower, dtype=float)
    d = np.asarray(diag, dtype=float)
    c = np.asarray(upper, dtype=float)
    b = np.asarray(rhs, dtype=float)

    n = len(d)
    if d.ndim != 1 or n == 0:
        raise ValueError("diag must be a non-empty 1-D array")
    if a.shape != (n - 1,) or c.shape != (n - 1,) or b.shape != (n,):
        raise ValueError("lower and upper need length n-1, rhs length n")

    u = np.empty(n)
    y = np.empty(n)
    u[0], y[0] = d[0], b[0]
    for i in range(1, n):
        if u[i - 1] == 0.0:
            raise ValueError(f"zero pivot at row {i - 1}")
        factor = a[i - 1] / u[i - 1]                 # l_i
        u[i] = d[i] - factor * c[i - 1]
        y[i] = b[i] - factor * y[i - 1]
    if u[-1] == 0.0:
        raise ValueError(f"zero pivot at row {n - 1}")

    x = np.empty(n)
    x[-1] = y[-1] / u[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (y[i] - c[i] * x[i + 1]) / u[i]
    return x


def lu_factor(A: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """LU decomposition with partial pivoting: P A = L U.

    Doolittle form (L unit lower triangular). At step k the row with the largest
    |entry| in column k (on or below the diagonal) is swapped into the pivot position,
    so every multiplier satisfies |l_ik| <= 1.

    Parameters
    ----------
    A : array of float, shape (n, n)

    Returns
    -------
    LU : array of float, shape (n, n)
        U on and above the diagonal, the multipliers of L below it.
    perm : array of int, length n
        Row permutation: row i of P A is row perm[i] of A.

    Raises
    ------
    ValueError
        If A is not square or a pivot is zero (A singular to working precision).
    """
    LU = np.array(A, dtype=float, copy=True)
    if LU.ndim != 2 or LU.shape[0] != LU.shape[1]:
        raise ValueError("A must be a square matrix")
    n = LU.shape[0]
    perm = np.arange(n)
    scale = np.abs(LU).max() if n else 0.0
    tiny = np.finfo(float).eps * scale * n

    for k in range(n):
        p = k + int(np.argmax(np.abs(LU[k:, k])))
        if abs(LU[p, k]) <= tiny:
            raise ValueError(f"zero pivot in column {k}: matrix is singular")
        if p != k:
            LU[[k, p]] = LU[[p, k]]
            perm[[k, p]] = perm[[p, k]]
        LU[k + 1:, k] /= LU[k, k]
        LU[k + 1:, k + 1:] -= np.outer(LU[k + 1:, k], LU[k, k + 1:])
    return LU, perm


def lu_solve(factor: tuple[np.ndarray, np.ndarray], b: ArrayLike) -> np.ndarray:
    """Solve A x = b from lu_factor(A): forward substitution L y = P b, back substitution U x = y.

    b may be a vector (n,) or a matrix (n, m) of right-hand sides.
    """
    LU, perm = factor
    y = np.array(b, dtype=float)[perm]
    n = LU.shape[0]
    for i in range(1, n):
        y[i] -= LU[i, :i] @ y[:i]
    for i in range(n - 1, -1, -1):
        y[i] = (y[i] - LU[i, i + 1:] @ y[i + 1:]) / LU[i, i]
    return y
