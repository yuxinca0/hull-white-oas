"""Crank-Nicolson solver for the Hull-White pricing PDE in x = r - f(0,t).

PDE (value V(t, x), backward in time):
    V_t + (y(t) - a x) V_x + 1/2 sigma^2 V_xx - (x + f(0,t) + s) V = 0,
s = option-adjusted spread added to the short rate (0 for pure model prices).

Discretization:
- Uniform x grid on [-L, L], L = n_sd * sqrt(y(T)) (the std. dev. of x at the last date);
  central differences; at both edges V_xx = 0 (V linear), substituted into the first and
  last interior rows so the system stays tridiagonal. `edges` replaces this by given edge values
  (Dirichlet); it is used by checks only.
- Time: nodes at every event date (cash flow, call decision, option expiry), equal steps of at most
  dt_max in between; Crank-Nicolson (theta = 1/2). y(t) is taken at the step midpoint; f(0,t)
  enters as its exact average over the step, (ln P(0,t_lo) - ln P(0,t_hi)) / dt, because f
  jumps on FOMC days, which are not time nodes.
- Cell averaging of payoffs with a kink (call, option expiry), so the kink's position inside
  a grid cell does not spoil second-order convergence.
- Rannacher start-up: after each event that puts a kink in V (call, option expiry and the
  terminal payment), the next step is replaced by two implicit-Euler half steps.
- Each step solves a tridiagonal system with hwoas.numerics.linalg.solve_tridiagonal
  (Thomas algorithm; the matrix is strictly diagonally dominant, so no pivoting is needed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from hwoas.numerics.linalg import solve_tridiagonal


@dataclass
class Event:
    """At time t (backward): V(t-) = apply(V(t+), x). `kink` triggers Rannacher steps.
    `called(x)`, for issuer calls only: value at t of the called bond, compared with V(t+)."""
    t: float
    apply: Callable[[np.ndarray, np.ndarray], np.ndarray]
    kink: bool = False
    called: Callable[[np.ndarray], np.ndarray] | None = None


def cashflow(t: float, amount: float) -> Event:
    return Event(t, lambda V, x: V + amount)


def _call_rule(V, called, threshold):
    """Called where V exceeds `called` by more than `threshold` (0: V = min(V, called))."""
    return np.where(V > called + threshold, called, V)


def issuer_call(t: float, strike: float, coupon: float = 0.0, threshold: float = 0.0) -> Event:
    """Issuer may redeem at `strike` (after paying `coupon` on that date): V = coupon + min(V, strike);
    with a `threshold`, only when that saves more than `threshold`."""
    return Event(t, lambda V, x: coupon + _call_rule(V, strike, threshold), kink=True,
                 called=lambda x: np.full_like(x, strike))


def issuer_call_notice(t_notice: float, t_call: float, redemption: float, model, spread: float,
                       threshold: float = 0.0) -> Event:
    """Issuer decides at t_notice whether to redeem at t_call: V = min(V, redemption * D(x)), with
    D(x) = P(t_notice, t_call | x) exp(-spread (t_call - t_notice)). `redemption` is everything a called
    bond pays on t_call (call price plus coupon or accrued interest); V already holds that date's coupon.
    With a `threshold`, the issuer redeems only when that saves more than `threshold`."""
    def called(x):
        return redemption * model.zcb(t_notice, t_call, x) * np.exp(-spread * (t_call - t_notice))

    return Event(t_notice, lambda V, x: _call_rule(V, called(x), threshold), kink=True, called=called)


@dataclass
class Grid:
    m: int = 400          # number of x intervals (even, so x = 0 is a node)
    dt_max: float = 1 / 365
    n_sd: float = 6.0
    rannacher: bool = True
    smooth: bool = True   # cell-average payoffs with a kink
    n_sub: int = 16       # sub-points per cell for the averaging


def solve(model, events: list[Event], spread: float = 0.0, grid: Grid = Grid(),
          edges: Callable[[float, np.ndarray], np.ndarray] | None = None) -> float:
    """Value at t = 0, x = 0 of the claim defined by `events` (zero after the last event).
    `edges(t, x)`, if given: values V(t+) at the two edges x = [-L, L], before any event at t is applied."""
    if grid.m % 2:
        raise ValueError("m must be even so that x = 0 is a grid node")
    events = sorted(events, key=lambda e: e.t)
    T_end = events[-1].t
    a, sig2 = model.a, model.sigma ** 2
    L = grid.n_sd * np.sqrt(model.y(T_end))
    x = np.linspace(-L, L, grid.m + 1)
    dx = x[1] - x[0]
    xi = x[1:-1]

    def step(V, t_hi, t_lo, theta):
        dt = t_hi - t_lo
        tm = 0.5 * (t_hi + t_lo)
        mu = model.y(tm) - a * xi
        # average of f(0,t) over the step, exact even across the FOMC jumps of f:
        # int f(0,u) du = ln P(0,t_lo) - ln P(0,t_hi)
        f_avg = float(np.log(model.P0(t_lo) / model.P0(t_hi))) / dt
        r = xi + f_avg + spread
        lo = sig2 / (2 * dx * dx) - mu / (2 * dx)
        di = -sig2 / (dx * dx) - r
        up = sig2 / (2 * dx * dx) + mu / (2 * dx)
        d_eff, u_eff, l_eff = di.copy(), up.copy(), lo.copy()
        if edges is None:
            # boundary rows with V_0 = 2V_1 - V_2 and V_m = 2V_{m-1} - V_{m-2}
            d_eff[0] += 2 * lo[0]
            u_eff[0] -= lo[0]
            d_eff[-1] += 2 * up[-1]
            l_eff[-1] -= up[-1]
        Vi = V[1:-1]
        LV = d_eff * Vi
        LV[1:] += l_eff[1:] * Vi[:-1]
        LV[:-1] += u_eff[:-1] * Vi[1:]
        rhs = Vi + (1 - theta) * dt * LV
        if edges is not None:
            e = edges(t_lo, x[[0, -1]])
            rhs[0] += dt * lo[0] * ((1 - theta) * V[0] + theta * e[0])
            rhs[-1] += dt * up[-1] * ((1 - theta) * V[-1] + theta * e[1])
        new = solve_tridiagonal(-theta * dt * l_eff[1:], 1 - theta * dt * d_eff, -theta * dt * u_eff[:-1], rhs)
        out = np.empty_like(V)
        out[1:-1] = new
        if edges is None:
            out[0] = 2 * new[0] - new[1]
            out[-1] = 2 * new[-1] - new[-2]
        else:
            out[[0, -1]] = e
        return out

    V = np.zeros_like(x)
    times = [e.t for e in events]
    t_hi = T_end
    idx = len(events) - 1
    kink_pending = False
    while True:
        # apply every event at t_hi
        while idx >= 0 and abs(events[idx].t - t_hi) < 1e-12:
            ev = events[idx]
            if ev.kink and grid.smooth:
                # cell averaging: apply the payoff at sub-points of [x_j - dx/2, x_j + dx/2]
                # (V linear between nodes) and average, so the kink's position inside a cell
                # does not spoil second-order convergence (Pooley, Vetzal and Forsyth, 2003)
                off = (np.arange(grid.n_sub) + 0.5) / grid.n_sub - 0.5
                xs = (x[:, None] + off[None, :] * dx).ravel()
                Vs = np.interp(xs, x, V)
                V = ev.apply(Vs, xs).reshape(len(x), grid.n_sub).mean(axis=1)
            else:
                V = ev.apply(V, x)
            kink_pending |= events[idx].kink or idx == len(events) - 1
            idx -= 1
        if t_hi <= 0:
            break
        t_next = events[idx].t if idx >= 0 and events[idx].t > 0 else 0.0
        n = max(1, int(np.ceil((t_hi - t_next) / grid.dt_max - 1e-9)))
        nodes = np.linspace(t_hi, t_next, n + 1)
        for k in range(n):
            if kink_pending and grid.rannacher:
                mid = 0.5 * (nodes[k] + nodes[k + 1])
                V = step(V, nodes[k], mid, 1.0)
                V = step(V, mid, nodes[k + 1], 1.0)
                kink_pending = False
            else:
                V = step(V, nodes[k], nodes[k + 1], 0.5)
        t_hi = t_next
    return float(V[grid.m // 2])
