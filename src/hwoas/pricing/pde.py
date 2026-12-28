"""Crank-Nicolson solver for the Hull-White pricing PDE in x = r - f(0,t).

PDE (value V(t, x), backward in time):
    V_t + (y(t) - a x) V_x + 1/2 sigma^2 V_xx - (x + f(0,t) + s) V = 0,
s = option-adjusted spread added to the short rate (0 for pure model prices).

Structure: `_ThetaScheme` moves V over one time step, `_apply_event` applies one event, `solve` runs
backward through the events and chooses the steps in between.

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
- Each step solves a tridiagonal system with scipy.linalg.solve_banded.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_banded

from hwoas.model.hull_white import HullWhite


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


def _call_rule(V: np.ndarray, called: ArrayLike, threshold: float) -> np.ndarray:
    """Called where V exceeds `called` by more than `threshold` (0: V = min(V, called))."""
    return np.where(V > called + threshold, called, V)


def issuer_call(t: float, strike: float, coupon: float = 0.0, threshold: float = 0.0) -> Event:
    """Issuer may redeem at `strike` (after paying `coupon` on that date): V = coupon + min(V, strike);
    with a `threshold`, only when that saves more than `threshold`."""
    return Event(t, lambda V, x: coupon + _call_rule(V, strike, threshold), kink=True,
                 called=lambda x: np.full_like(x, strike))


def issuer_call_notice(t_notice: float, t_call: float, redemption: float, model: HullWhite, spread: float,
                       threshold: float = 0.0) -> Event:
    """Issuer decides at t_notice whether to redeem at t_call: V = min(V, redemption * D(x)), with
    D(x) = P(t_notice, t_call | x) exp(-spread (t_call - t_notice)). `redemption` is everything a called
    bond pays on t_call (call price plus coupon or accrued interest); V already holds that date's coupon.
    With a `threshold`, the issuer redeems only when that saves more than `threshold`."""
    def called(x: np.ndarray) -> np.ndarray:
        return redemption * model.zcb(t_notice, t_call, x) * np.exp(-spread * (t_call - t_notice))

    return Event(t_notice, lambda V, x: _call_rule(V, called(x), threshold), kink=True, called=called)


@dataclass(frozen=True)
class Grid:
    """Grid and scheme. The defaults are the production settings; the checks switch single features off."""
    m: int = 400                  # number of x intervals (even, so x = 0 is a node)
    dt_max: float = 1 / 365
    n_sd: float = 6.0
    rannacher: bool = True
    smooth: bool = True           # cell-average payoffs with a kink
    n_sub: int = 16               # sub-points per cell for the averaging
    theta: float = 0.5            # 1/2: Crank-Nicolson, 1: implicit Euler
    exact_forward: bool = True    # f(0,t) as its average over the step; False: its value at the midpoint


@dataclass(frozen=True)
class _ThetaScheme:
    """One step backward in time: (I - theta dt A) V(t_lo) = (I + (1 - theta) dt A) V(t_hi), A tridiagonal."""
    model: HullWhite
    x: np.ndarray
    spread: float
    exact_forward: bool
    edges: Callable[[float, np.ndarray], np.ndarray] | None

    def coefficients(self, t_hi: float, t_lo: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sub-diagonal, diagonal and super-diagonal of A at the interior nodes."""
        model, xi, dx = self.model, self.x[1:-1], self.x[1] - self.x[0]
        mid = 0.5 * (t_hi + t_lo)
        if self.exact_forward:
            # int f(0,u) du = ln P(0,t_lo) - ln P(0,t_hi), exact even across the FOMC jumps of f
            f = float(np.log(model.P0(t_lo) / model.P0(t_hi))) / (t_hi - t_lo)
        else:
            f = float(model.f0(mid))
        drift = model.y(mid) - model.a * xi
        var = model.sigma ** 2
        lower = var / (2 * dx * dx) - drift / (2 * dx)
        diag = -var / (dx * dx) - (xi + f + self.spread)
        upper = var / (2 * dx * dx) + drift / (2 * dx)
        return lower, diag, upper

    def step(self, V: np.ndarray, t_hi: float, t_lo: float, theta: float) -> np.ndarray:
        dt = t_hi - t_lo
        lower, diag, upper = self.coefficients(t_hi, t_lo)
        lo_edge, up_edge = lower[0], upper[-1]
        if self.edges is None:
            # V linear at the edges: V_0 = 2 V_1 - V_2 and V_m = 2 V_{m-1} - V_{m-2} go into the first and last rows
            diag[0] += 2 * lo_edge
            upper[0] -= lo_edge
            diag[-1] += 2 * up_edge
            lower[-1] -= up_edge
        inner = V[1:-1]
        AV = diag * inner
        AV[1:] += lower[1:] * inner[:-1]
        AV[:-1] += upper[:-1] * inner[1:]
        rhs = inner + (1 - theta) * dt * AV
        if self.edges is not None:
            ends = self.edges(t_lo, self.x[[0, -1]])
            rhs[0] += dt * lo_edge * ((1 - theta) * V[0] + theta * ends[0])
            rhs[-1] += dt * up_edge * ((1 - theta) * V[-1] + theta * ends[1])
        bands = np.zeros((3, len(inner)))                 # I - theta dt A: super-diagonal, diagonal, sub-diagonal
        bands[0, 1:] = -theta * dt * upper[:-1]
        bands[1] = 1 - theta * dt * diag
        bands[2, :-1] = -theta * dt * lower[1:]
        new = solve_banded((1, 1), bands, rhs)
        if self.edges is None:
            ends = 2 * new[0] - new[1], 2 * new[-1] - new[-2]
        return np.r_[ends[0], new, ends[1]]


def _apply_event(event: Event, V: np.ndarray, x: np.ndarray, grid: Grid) -> np.ndarray:
    """V just before the event. A payoff with a kink is applied at sub-points of each cell [x_j - dx/2, x_j + dx/2]
    (V linear between nodes) and averaged (Pooley, Vetzal and Forsyth, 2003)."""
    if not (event.kink and grid.smooth):
        return event.apply(V, x)
    offsets = ((np.arange(grid.n_sub) + 0.5) / grid.n_sub - 0.5) * (x[1] - x[0])
    points = (x[:, None] + offsets).ravel()
    return event.apply(np.interp(points, x, V), points).reshape(len(x), grid.n_sub).mean(axis=1)


def _step_times(t_hi: float, t_lo: float, dt_max: float) -> np.ndarray:
    """Equal steps of at most dt_max from t_hi down to t_lo, both ends included."""
    n = max(1, int(np.ceil((t_hi - t_lo) / dt_max - 1e-9)))
    return np.linspace(t_hi, t_lo, n + 1)


def solve(model: HullWhite, events: list[Event], spread: float = 0.0, grid: Grid = Grid(),
          edges: Callable[[float, np.ndarray], np.ndarray] | None = None,
          observe: Callable[[float, np.ndarray, np.ndarray, Event | None], None] | None = None) -> float:
    """Value at t = 0, x = 0 of the claim defined by `events` (zero after the last event).
    `edges(t, x)`, if given: values V(t+) at the two edges x = [-L, L], before any event at t is applied.
    `observe(t, x, V, event)`, if given: called before each event, and with event None after each time step."""
    if grid.m % 2:
        raise ValueError("m must be even so that x = 0 is a grid node")
    pending = sorted(events, key=lambda e: e.t)
    t = pending[-1].t
    L = grid.n_sd * np.sqrt(model.y(t))
    x = np.linspace(-L, L, grid.m + 1)
    scheme = _ThetaScheme(model, x, spread, grid.exact_forward, edges)

    V = np.zeros_like(x)
    damp = True                                           # next step is a Rannacher step: terminal payment or a kink
    while True:
        while pending and pending[-1].t > t - 1e-12:      # every event at t
            event = pending.pop()
            if observe:
                observe(t, x, V, event)
            V = _apply_event(event, V, x, grid)
            damp |= event.kink
        if t <= 0:
            return float(V[grid.m // 2])
        t_next = max(pending[-1].t, 0.0) if pending else 0.0
        for t_hi, t_lo in pairwise(_step_times(t, t_next, grid.dt_max)):
            if damp and grid.rannacher:
                mid = 0.5 * (t_hi + t_lo)
                V = scheme.step(scheme.step(V, t_hi, mid, 1.0), mid, t_lo, 1.0)
                damp = False
            else:
                V = scheme.step(V, t_hi, t_lo, grid.theta)
            if observe:
                observe(t_lo, x, V, None)
        t = t_next
