"""Monte Carlo rate paths under one-factor Hull-White, sampled at the payment dates of a pass-through.

With x_t = r_t - f(0,t) and x_t = g_t + sigma^2 B(t)^2 / 2, B(t) = (1 - e^{-at}) / a:
    dg = -a g dt + sigma dW,   g_0 = 0,      I_t = int_0^t g du
    discount factor along a path  D_t = P(0,t) exp(-I_t - Var(I_t) / 2)
(g, I) is Gaussian, so each step is drawn from its exact joint distribution: there is no time-step error at the
sampled dates. Swap rates come from the closed-form zero-coupon bonds of `HullWhite`.

Random numbers: scrambled Sobol points, mapped to Brownian increments by a Brownian bridge. One randomization is one
scrambling; the spread between independent randomizations gives the standard error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from hwoas.curve.base import DiscountCurve
from hwoas.model.hull_white import HullWhite


# -- random numbers --------------------------------------------------------------------------------
def brownian_bridge(n: int) -> np.ndarray:
    """Orthogonal matrix that turns n normals into n Brownian increments on a unit grid.

    Row j belongs to normal j: the first sets the end point, the next ones the midpoints of the widest gaps.
    """
    t = np.arange(1.0, n + 1)
    path = np.zeros((n, n))                  # path[i] = weights of W(t_i) on the normals
    done = np.zeros(n, dtype=bool)
    path[-1, 0], done[-1] = np.sqrt(t[-1]), True
    j = 0
    for i in range(1, n):
        while done[j]:
            j += 1
        k = j
        while not done[k]:
            k += 1
        mid = j + (k - 1 - j) // 2
        left_t = t[j - 1] if j else 0.0
        left = path[j - 1] if j else np.zeros(n)
        w = (t[mid] - left_t) / (t[k] - left_t)
        path[mid] = w * path[k] + (1 - w) * left
        path[mid, i] = np.sqrt((t[mid] - left_t) * (t[k] - t[mid]) / (t[k] - left_t))
        done[mid] = True
        j = k + 1 if k + 1 < n else 0
    return np.diff(np.vstack([np.zeros(n), path]), axis=0).T


def sobol_normals(n_paths: int, n_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two independent sets of standard normals, each (n_paths, n_steps), from one scrambled Sobol sequence."""
    rng = np.random.default_rng([2026, n_paths, seed, 5])
    u = qmc.Sobol(2 * n_steps, seed=rng).random(n_paths)
    z = ndtri(np.clip(u, 1e-12, 1 - 1e-12))
    bridge = brownian_bridge(n_steps)
    return z[:, 0::2] @ bridge, z[:, 1::2] @ bridge


# -- paths -----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Shocks:
    """Random part of the paths. It depends on a and sigma only, so one draw serves every bumped curve."""
    times: np.ndarray        # 0, then the payment dates (years)
    g: np.ndarray            # (paths, times)
    integral: np.ndarray     # int_0^t g du, (paths, times)
    variance: np.ndarray     # Var(int_0^t g du)


def draw_shocks(a: float, sigma: float, times: np.ndarray, normals: tuple[np.ndarray, np.ndarray]) -> Shocks:
    """Exact simulation of (g, I) at `times` (times[0] = 0)."""
    z1, z2 = normals
    dt = np.diff(times)
    e = np.exp(-a * dt)
    b = (1 - e) / a
    sd_g = sigma * np.sqrt((1 - e ** 2) / (2 * a))
    var_i = sigma ** 2 / a ** 2 * (dt - 2 * b + (1 - e ** 2) / (2 * a))
    load = 0.5 * sigma ** 2 * b ** 2 / sd_g                         # Cov(g, I) / sd(g)
    rest = np.sqrt(np.maximum(var_i - load ** 2, 0.0))
    g = np.zeros((len(z1), len(times)))
    total = np.zeros_like(g)
    for k in range(len(dt)):
        g[:, k + 1] = g[:, k] * e[k] + sd_g[k] * z1[:, k]
        total[:, k + 1] = total[:, k] + g[:, k] * b[k] + load[k] * z1[:, k] + rest[k] * z2[:, k]
    variance = sigma ** 2 / a ** 2 * (times - 2 * (1 - np.exp(-a * times)) / a + (1 - np.exp(-2 * a * times)) / (2 * a))
    return Shocks(times, g, total, variance)


@dataclass(frozen=True)
class RatePaths:
    times: np.ndarray
    discount: np.ndarray             # (paths, times)
    swap: dict[int, np.ndarray]      # tenor in years -> par swap rate (paths, times), annual payments


def rate_paths(model: HullWhite, shocks: Shocks, tenors: tuple[int, ...] = (2, 10)) -> RatePaths:
    """Discount factors and par swap rates on every path for the curve held by `model`."""
    t = shocks.times
    discount = model.P0(t) * np.exp(-shocks.integral - 0.5 * shocks.variance)
    x = shocks.g + 0.5 * model.sigma ** 2 * model.G(0.0, t) ** 2
    annuity, swap = np.zeros_like(x), {}
    for j in range(1, max(tenors) + 1):
        bond = model.zcb(t, t + j, x)
        annuity = annuity + bond
        if j in tenors:
            swap[j] = (1 - bond) / annuity
    return RatePaths(t, discount, swap)


def spot_swap_rate(curve: DiscountCurve, tenor: int) -> float:
    """Today's par swap rate, annual payments."""
    p = curve.df(np.arange(1.0, tenor + 1))
    return float((1 - p[-1]) / p.sum())
