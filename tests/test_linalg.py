"""Tests for hwoas.numerics.linalg, benchmarked against numpy.linalg.solve."""

import numpy as np
import pytest

from hwoas.numerics.linalg import solve_tridiagonal


def dense(lower, diag, upper):
    return np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)


def test_second_difference_matrix():
    # the (-1, 2, -1) matrix of the finite-difference lectures
    n = 6
    lower, diag, upper = -np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)
    rhs = np.arange(1.0, n + 1)
    x = solve_tridiagonal(lower, diag, upper, rhs)
    assert np.allclose(x, np.linalg.solve(dense(lower, diag, upper), rhs), atol=1e-12)


def test_nonsymmetric_system():
    rng = np.random.default_rng(0)
    n = 50
    lower, upper = rng.uniform(-1, 1, n - 1), rng.uniform(-1, 1, n - 1)
    diag = 3 + rng.uniform(0, 1, n)  # diagonally dominant
    rhs = rng.uniform(-1, 1, n)
    A = dense(lower, diag, upper)
    x = solve_tridiagonal(lower, diag, upper, rhs)
    assert np.allclose(x, np.linalg.solve(A, rhs), atol=1e-12)
    assert np.abs(A @ x - rhs).max() < 1e-12


def test_single_equation():
    assert solve_tridiagonal([], [4.0], [], [2.0]) == pytest.approx([0.5])


def test_zero_pivot_raises():
    with pytest.raises(ValueError, match="zero pivot"):
        solve_tridiagonal([1.0], [0.0, 1.0], [1.0], [1.0, 1.0])


def test_bad_lengths_raise():
    with pytest.raises(ValueError):
        solve_tridiagonal([1.0, 1.0], [2.0, 2.0], [1.0], [1.0, 1.0])


# ---- dense LU with partial pivoting -------------------------------------------------

from hwoas.numerics.linalg import lu_factor, lu_solve  # noqa: E402


def test_lu_matches_numpy_on_random_systems():
    rng = np.random.default_rng(1)
    for n in (1, 2, 5, 25, 60):
        A = rng.normal(size=(n, n))
        b = rng.normal(size=n)
        x = lu_solve(lu_factor(A), b)
        assert np.allclose(x, np.linalg.solve(A, b), rtol=1e-10, atol=1e-12)


def test_lu_reconstructs_PA():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(8, 8))
    LU, perm = lu_factor(A)
    L = np.tril(LU, -1) + np.eye(8)
    U = np.triu(LU)
    assert np.allclose(L @ U, A[perm], atol=1e-13)
    assert np.abs(np.tril(LU, -1)).max() <= 1.0     # partial pivoting bounds the multipliers


def test_lu_needs_pivoting_for_zero_leading_entry():
    # without row swaps the first pivot is 0
    A = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [4.0, -3.0, 8.0]])
    b = np.array([1.0, 2.0, 3.0])
    assert np.allclose(lu_solve(lu_factor(A), b), np.linalg.solve(A, b), atol=1e-14)


def test_lu_multiple_right_hand_sides():
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(6, 6)), rng.normal(size=(6, 4))
    assert np.allclose(lu_solve(lu_factor(A), B), np.linalg.solve(A, B), atol=1e-12)


def test_lu_singular_raises():
    with pytest.raises(ValueError, match="singular"):
        lu_factor(np.array([[1.0, 2.0], [2.0, 4.0]]))
