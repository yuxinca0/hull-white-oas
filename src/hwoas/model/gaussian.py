"""Gaussian short-rate model with one or two factors and a time-dependent volatility scale.

r_t = f(0,t) + sum_i x_i,     dx_i = (sum_j y_ij(t) - a_i x_i) dt + c(t) sigma_i dW_i,     dW_1 dW_2 = rho dt,
with x_0 = 0 and c(t) piecewise constant and right-continuous. One factor with c = 1 is HullWhite.
    y_ij(t)   = int_0^t c(u)^2 cov_ij e^{-(a_i + a_j)(t-u)} du,     cov_ij = rho_ij sigma_i sigma_j
    P(t,T|x)  = P(0,T) / P(0,t) exp(-G'x - G'y(t)G / 2),            G_i = (1 - e^{-a_i (T-t)}) / a_i
Under the T-forward measure x_T has mean 0 and covariance y(T).

- `calibrate_scale`: c(t), one value per swaption, so that every swaption is matched exactly.
- `fit_two_factor`: a_2, sigma_1, sigma_2, rho by least squares on a set of swaptions, with a_1 given and c = 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from hwoas.curve.base import DiscountCurve
from hwoas.model.calibration import Swaption, model_normal_vol
from hwoas.numerics.linalg import lu_factor, lu_solve
from hwoas.numerics.roots import brent


def cholesky(S: np.ndarray) -> np.ndarray:
    """Lower-triangular L with L L' = S (S symmetric positive definite)."""
    n = len(S)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            v = S[i, j] - L[i, :j] @ L[j, :j]
            if i == j and v <= 0:
                raise ValueError("matrix is not positive definite")
            L[i, j] = np.sqrt(v) if i == j else v / L[j, j]
    return L


class GaussianModel:
    """Parameters
    ----------
    curve : object with df(t)
    a : mean reversions, length 1 or 2
    cov : instantaneous covariance matrix of the factors (decimal^2 per year)
    knots, scale : c(t) = scale[k] on [knots[k-1], knots[k]); len(scale) = len(knots) + 1
    """

    N_OUTER = 65       # trapezoid nodes on [-8, 8] for the second factor in `swaption`

    def __init__(self, curve: DiscountCurve, a: ArrayLike, cov: ArrayLike, knots: ArrayLike = (), scale: ArrayLike = (1.0,)) -> None:
        self.curve = curve
        self.a = np.atleast_1d(np.asarray(a, dtype=float))
        self.cov = np.atleast_2d(np.asarray(cov, dtype=float))
        self.knots, self.scale = np.asarray(knots, dtype=float), np.asarray(scale, dtype=float)
        if len(self.a) not in (1, 2) or self.cov.shape != (len(self.a),) * 2 or self.a.min() <= 0:
            raise ValueError("need one or two factors, a > 0 and a matching covariance matrix")
        if len(self.scale) != len(self.knots) + 1:
            raise ValueError("need one more scale than knots")

    def P0(self, t: ArrayLike) -> np.ndarray:
        return self.curve.df(np.asarray(t, dtype=float))

    def G(self, t: float, T: float) -> np.ndarray:
        return (1.0 - np.exp(-self.a * (T - t))) / self.a

    def cond_cov(self, t0: float, t1: float) -> np.ndarray:
        """Covariance matrix of x_{t1} given x_{t0}."""
        q = self.a[:, None] + self.a[None, :]
        edges = np.r_[0.0, self.knots, np.inf]
        out = np.zeros_like(q)
        for lo, hi, c in zip(edges[:-1], edges[1:], self.scale):
            lo, hi = max(lo, t0), min(hi, t1)
            if hi > lo:
                out += c * c * self.cov * (np.exp(-q * (t1 - hi)) - np.exp(-q * (t1 - lo))) / q
        return out

    def y(self, t: float) -> np.ndarray:
        return self.cond_cov(0.0, t)

    def zcb(self, t: float, T: float, x: np.ndarray) -> np.ndarray:
        """P(t, T | x) for states x of shape (..., number of factors)."""
        g = self.G(t, T)
        return self.P0(T) / self.P0(t) * np.exp(-x @ g - 0.5 * g @ self.y(t) @ g)

    def swaption(self, expiry: float, pay_times: np.ndarray, taus: np.ndarray, strike: float, payer: bool = True) -> float:
        """European swaption: a put (payer) or call (receiver), struck at 1, on the bond paying c_i at t_i.

        x_T = L z with z standard normal. z is rotated so that its first component z1 drives the last bond.
        For each value of the other component z2 the exercise boundary z1* solves sum_i c_i P(T,t_i) = 1
        (Newton) and the integral over z1 is closed-form; the integral over z2 uses the trapezoidal rule.
        """
        c = strike * np.asarray(taus, dtype=float)
        c[-1] += 1.0
        g = np.array([self.G(expiry, T) for T in pay_times]) @ cholesky(self.y(expiry))
        k = c * self.P0(pay_times) / self.P0(expiry)
        if len(self.a) == 1:
            z2, w, b, k = np.zeros(1), np.ones(1), g[:, 0], k[None, :]
        else:
            d = g[-1] / np.sqrt(g[-1] @ g[-1])
            b, e = g @ d, g @ np.array([-d[1], d[0]])
            z2 = np.linspace(-8.0, 8.0, self.N_OUTER)
            w = np.exp(-0.5 * z2 * z2) * (z2[1] - z2[0]) / np.sqrt(2 * np.pi)
            k = k * np.exp(-np.outer(z2, e) - 0.5 * e * e)
        z = np.zeros(len(z2))
        for _ in range(50):
            p = k * np.exp(-np.outer(z, b) - 0.5 * b * b)
            step = (p.sum(axis=1) - 1.0) / (p @ b)
            z = z + step
            if np.abs(step).max() < 1e-12:
                break
        else:
            raise RuntimeError("exercise boundary did not converge")
        s = 1.0 if payer else -1.0
        value = s * (ndtr(-s * z) - (k * ndtr(-s * (z[:, None] + b))).sum(axis=1))
        return float(self.P0(expiry) * (w @ value))


def calibrate_scale(curve: DiscountCurve, a: ArrayLike, cov: ArrayLike, swaptions: list[Swaption]) -> GaussianModel:
    """c(t) piecewise constant between the expiries (increasing), solved one swaption at a time (Brent)."""
    expiries, scale = [], []
    for sw in swaptions:
        def err(c: float) -> float:
            return model_normal_vol(GaussianModel(curve, a, cov, expiries, scale + [c]), sw) - sw.market_vol
        scale.append(brent(err, 0.3, 3.0, xtol=1e-12))
        expiries.append(sw.expiry)
    return GaussianModel(curve, a, cov, expiries[:-1], scale)


@dataclass
class TwoFactorFit:
    a: np.ndarray
    sigma: np.ndarray
    rho: float
    rmse_bp: float
    iterations: int

    @property
    def cov(self) -> np.ndarray:
        c = self.rho * self.sigma[0] * self.sigma[1]
        return np.array([[self.sigma[0] ** 2, c], [c, self.sigma[1] ** 2]])


def fit_two_factor(curve: DiscountCurve, swaptions: list[Swaption], a1: float = 0.001, rho: float | None = None, tol: float = 1e-6,
                   max_iter: int = 100) -> TwoFactorFit:
    """Least-squares fit of a_2, sigma_1, sigma_2 and rho (or with rho given) to normal vols, a_1 fixed.

    Gauss-Newton in (ln a_2, ln sigma_1, ln sigma_2, atanh rho) with central-difference derivatives and
    normal equations solved by LU; the step is limited to 0.5 per component and halved while the sum of
    squares rises.
    """
    market = np.array([sw.market_vol for sw in swaptions])

    def unpack(p: np.ndarray) -> TwoFactorFit:
        return TwoFactorFit(np.array([a1, np.exp(p[0])]), np.exp(p[1:3]), rho if rho is not None else np.tanh(p[3]), 0, 0)

    def resid(p: np.ndarray) -> np.ndarray:
        f = unpack(p)
        m = GaussianModel(curve, f.a, f.cov)
        return 1e4 * (np.array([model_normal_vol(m, sw) for sw in swaptions]) - market)

    p = np.log([0.2, 0.012, 0.015])
    if rho is None:
        p = np.r_[p, np.arctanh(-0.5)]
    r = resid(p)
    for it in range(1, max_iter + 1):
        J = np.column_stack([(resid(p + h) - resid(p - h)) / 2e-5 for h in 1e-5 * np.eye(len(p))])
        step = lu_solve(lu_factor(J.T @ J), -(J.T @ r))
        step *= min(1.0, 0.5 / np.abs(step).max())
        for _ in range(30):
            rq = resid(p + step)
            if rq @ rq <= (r @ r) * (1 + 1e-12):
                break
            step = step / 2
        else:
            raise RuntimeError("no descent step in the two-factor fit")
        p, r = p + step, rq
        if np.abs(step).max() <= tol:
            f = unpack(p)
            return TwoFactorFit(f.a, f.sigma, float(f.rho), float(np.sqrt(np.mean(r * r))), it)
    raise RuntimeError("two-factor fit did not converge")
