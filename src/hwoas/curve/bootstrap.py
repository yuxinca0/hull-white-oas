"""Global bootstrap: solve for all curve knots at once with Newton's method.

Unknowns: x_j = TR(0, T_j) at the knots T_j.
Equations: one per instrument, model rate - quote = 0, plus one per linear constraint.
The number of equations must equal the number of knots.

Newton step: J dx = -F, solved by LU with partial pivoting. The Jacobian is analytic:
    dR_i/dx_j = sum_k dR_i/dP(t_k) * (-P(t_k)) * dTR(t_k)/dTR_j,
with dTR(t)/dTR_j from the interpolator (exact, since TR is linear in the knot values).
If a full step increases max|F|, the step is halved (up to 30 times).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from hwoas.curve.instruments import Instrument, LinearConstraint
from hwoas.curve.interpolation import TRInterpolator
from hwoas.numerics.linalg import lu_factor, lu_solve


@dataclass
class BootstrapResult:
    """Solved curve and the solver's diagnostics."""

    curve: TRInterpolator
    instruments: list[Instrument]
    constraints: list[LinearConstraint]
    iterations: int
    history: list[float]          # max|F| before each Newton step, then at the solution
    residuals: np.ndarray         # F at the solution (instruments first, then constraints)
    jacobian: np.ndarray          # J at the solution
    _lu: tuple = field(repr=False)

    @property
    def knots(self) -> np.ndarray:
        return self.curve.T

    @property
    def tr_knots(self) -> np.ndarray:
        return self.curve.TR

    def df(self, t: ArrayLike) -> np.ndarray:
        return np.exp(-self.curve.tr(t))

    def zero(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return self.curve.tr(t) / t

    def forward(self, t: ArrayLike) -> np.ndarray:
        return self.curve.forward(t)

    def quote_sensitivity(self) -> np.ndarray:
        """d x / d quote, shape (n_knots, n_instruments).

        F = R(x) - q for instruments and constraints do not depend on q,
        so dx/dq = J^{-1} E with E the first n_instruments columns of the identity.
        """
        n, m = len(self.knots), len(self.instruments)
        return lu_solve(self._lu, np.eye(n)[:, :m])


def _residuals_and_jacobian(x: np.ndarray, T: np.ndarray, instruments: Sequence[Instrument], constraints: Sequence[LinearConstraint],
                            interpolator: type[TRInterpolator], cutoff: float | None, need_jacobian: bool = True,
                            ) -> tuple[TRInterpolator, np.ndarray, np.ndarray | None]:
    curve = interpolator(T, x, cutoff)
    rows = list(instruments) + list(constraints)
    all_times = np.unique(np.concatenate([r.times for r in rows]))
    tr_all = curve.tr(all_times)
    W_all = curve.tr_weights(all_times) if need_jacobian else None

    F = np.empty(len(rows))
    J = np.empty((len(rows), len(T))) if need_jacobian else None
    for i, r in enumerate(rows):
        idx = np.searchsorted(all_times, r.times)
        if isinstance(r, LinearConstraint):
            F[i] = r.coeffs @ tr_all[idx] - r.target
            if need_jacobian:
                J[i] = r.coeffs @ W_all[idx]
        else:
            P = np.exp(-tr_all[idx])
            F[i] = r.rate(P) - r.quote
            if need_jacobian:
                J[i] = (r.rate_grad(P) * -P) @ W_all[idx]
    return curve, F, J


def bootstrap(instruments: Sequence[Instrument], knots: ArrayLike, constraints: Sequence[LinearConstraint] = (),
              interpolator: type[TRInterpolator] = TRInterpolator, cutoff: float | None = None,
              x0: ArrayLike | None = None, tol: float = 1e-13, max_iter: int = 50) -> BootstrapResult:
    """Fit TR at the knots so that every instrument reprices to its quote.

    Parameters
    ----------
    instruments : list of SOFRFuture / OISSwap (anything with times, quote, rate, rate_grad)
    knots : array of float
        Knot times in years, positive and strictly increasing.
    constraints : list of LinearConstraint
    interpolator : class with the TRInterpolator interface (T, TR, cutoff), tr, tr_weights
    cutoff : float or None
        Knot time where linear interpolation switches to the cubic spline; None = linear.
    x0 : array of float, optional
        Starting TR at the knots. Default: flat curve at the median quote.
    tol : float
        Stop when max|F| <= tol (F is in rate units, decimals).
    max_iter : int

    Returns
    -------
    BootstrapResult

    Raises
    ------
    ValueError
        If equations and knots differ in number.
    RuntimeError
        If Newton does not reach tol within max_iter iterations.
    """
    T = np.asarray(knots, dtype=float)
    instruments, constraints = list(instruments), list(constraints)
    if len(instruments) + len(constraints) != len(T):
        raise ValueError(f"{len(instruments)} instruments + {len(constraints)} constraints "
                         f"!= {len(T)} knots")
    if x0 is None:
        x0 = np.median([inst.quote for inst in instruments]) * T
    x = np.asarray(x0, dtype=float).copy()

    curve, F, J = _residuals_and_jacobian(x, T, instruments, constraints, interpolator, cutoff)
    history = [float(np.abs(F).max())]
    for it in range(1, max_iter + 1):
        lu = lu_factor(J)
        dx = lu_solve(lu, -F)
        step, err = 1.0, history[-1]
        for _ in range(31):
            x_new = x + step * dx
            curve_new, F_new, _ = _residuals_and_jacobian(
                x_new, T, instruments, constraints, interpolator, cutoff, need_jacobian=False)
            if np.abs(F_new).max() <= err or err <= tol:
                break
            step *= 0.5
        else:
            raise RuntimeError("step halving failed: no decrease in max|F|")
        x = x_new
        curve, F, J = _residuals_and_jacobian(x, T, instruments, constraints, interpolator, cutoff)
        history.append(float(np.abs(F).max()))
        if history[-1] <= tol:
            return BootstrapResult(curve, instruments, constraints, it, history, F, J, lu_factor(J))
    raise RuntimeError(f"Newton did not converge in {max_iter} iterations (max|F| = {history[-1]:.2e})")
