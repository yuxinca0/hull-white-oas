"""Callable bond by backward induction over the notice dates with the trapezoidal rule (GaussianModel).

V_k(x) = value at notice date t_k, given x, of the bond not called so far; s = spread (OAS):
    V_k = min(sum of cash flows in (t_k, t_{k+1}] times D(t_k, T | x)  +  D(t_k, t_{k+1} | x) E[V_{k+1} | x],
              redemption_k D(t_k, call date_k | x)),        D(t, T | x) = P(t, T | x) e^{-s (T-t)}.
The expectation is under the t_{k+1}-forward measure, where x_{k+1} given x_k is normal with
    mean  e^{-a dt} (x_k + y(t_k) G(t_k, t_{k+1})),     covariance  cond_cov(t_k, t_{k+1}).

Grid at t_k: n nodes per factor in z, x = L z, L L' = cond_cov(t_{k-1}, t_k), over +/- 6.5 standard deviations of z.
In z the transition density is a product of standard normal densities, so the two-dimensional sum is done one
factor at a time and no interpolation is needed.
"""

from __future__ import annotations

import numpy as np

from hwoas.curve.sofr_curve import year
from hwoas.model.gaussian import GaussianModel, cholesky
from hwoas.numerics.linalg import lu_factor, lu_solve
from hwoas.numerics.roots import brent
from hwoas.pricing.bonds import SETTLEMENT, CallableBond
from hwoas.pricing.callable_bond import market_dirty_price

N_SD = 6.5
N_NODES = {1: 1601, 2: 101}        # nodes per factor


class QuadraturePricer:
    """Nodes and transition weights do not depend on the spread, so they are built once."""

    def __init__(self, model: GaussianModel, bond: CallableBond, n: int | None = None) -> None:
        if bond.notice_days == 0 or bond.call_threshold:
            raise ValueError("needs a notice period and no call threshold")
        self.model, self.dim = model, len(model.a)
        self.n = n or N_NODES[self.dim]
        dates, amounts = bond.cashflows()
        cf = dict(zip(dates, amounts))
        self.flows = [(year(d), a) for d, a in cf.items()]
        self.notice = [year(bond.notice_date(d)) for d in bond.call_dates]
        self.call = [year(d) for d in bond.call_dates]
        self.redemption = [bond.call_price + (cf[d] if d in cf else bond.accrued(d)) for d in bond.call_dates]
        self.x, self.weights = [], []
        t0, x0 = 0.0, np.zeros((1, self.dim))
        for t in self.notice:
            L = cholesky(model.cond_cov(t0, t))
            Li = lu_solve(lu_factor(L), np.eye(self.dim))
            half = N_SD * np.sqrt(np.diag(Li @ model.y(t) @ Li.T))
            axes = [np.linspace(-h, h, self.n) for h in half]
            mean = (x0 + model.y(t0) @ model.G(t0, t)) * np.exp(-model.a * (t - t0)) @ Li.T
            self.weights.append([np.exp(-0.5 * (mean[:, [i]] - z) ** 2) * (z[1] - z[0]) / np.sqrt(2 * np.pi)
                                 for i, z in enumerate(axes)])
            x0 = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, self.dim) @ L.T
            self.x.append(x0)
            t0 = t

    def expectation(self, k: int, V: np.ndarray) -> np.ndarray:
        """E[V(x at notice date k) | x at the previous date], at every node of the previous date."""
        w = self.weights[k]
        if self.dim == 1:
            return w[0] @ V
        return ((w[0] @ V.reshape(self.n, self.n)) * w[1]).sum(axis=1)

    def dirty_price(self, spread: float, callable_: bool = True) -> float:
        """Dirty price per 100 on the settlement date."""
        m, V = self.model, None

        def D(t: float, T: float, x: np.ndarray) -> np.ndarray:
            return m.zcb(t, T, x) * np.exp(-spread * (T - t))

        for k in range(len(self.notice) - 1, -2, -1):
            t, x = (self.notice[k], self.x[k]) if k >= 0 else (0.0, np.zeros((1, self.dim)))
            t_next = self.notice[k + 1] if k + 1 < len(self.notice) else np.inf
            value = np.zeros(len(x))
            for T, amount in self.flows:
                if t < T <= t_next:
                    value += amount * D(t, T, x)
            if V is not None:
                value += D(t, t_next, x) * self.expectation(k + 1, V)
            if callable_ and k >= 0:
                value = np.minimum(value, self.redemption[k] * D(t, self.call[k], x))
            V = value
        return float(V[0] / m.P0(year(SETTLEMENT)))


def solve_oas_quadrature(model: GaussianModel, bond: CallableBond, clean: float, n: int | None = None) -> tuple[float, float]:
    """(OAS in bp, option value per 100) at a clean price."""
    pricer, target = QuadraturePricer(model, bond, n), market_dirty_price(bond, clean)
    s = brent(lambda s: pricer.dirty_price(s) - target, -0.02, 0.05, xtol=1e-10)
    return 1e4 * s, pricer.dirty_price(s, callable_=False) - target
