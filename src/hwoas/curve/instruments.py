"""Curve instruments and linear constraints, in curve time t (years from the settle date).

Every instrument maps discount factors P(0, t) at its own times to a model rate, which
the bootstrap sets equal to the quote. Each one also returns dRate/dP, from which the
bootstrap builds the analytic Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

import numpy as np


class Instrument(Protocol):
    """What the bootstrap needs from a quoted instrument."""
    label: str
    quote: float
    times: np.ndarray          # times of the discount factors it depends on

    def rate(self, P: np.ndarray) -> float: ...

    def rate_grad(self, P: np.ndarray) -> np.ndarray: ...


@dataclass
class SOFRFuture:
    """3M SOFR future: forward rate over the reference period [start, end].

    rate = (G * P(start) / P(end) - 1) / accrual

    If start <= 0 the contract is already fixing: G is the compounded growth of the
    published fixings from start to t = 0, and P(start) is replaced by P(0) = 1.

    quote : 100 - price - convexity adjustment, as a decimal.
    accrual : year fraction of the whole period (days / 360 for SR3).
    end_date, convexity : last date of the period and the convexity adjustment (information only).
    """

    label: str
    start: float
    end: float
    accrual: float
    quote: float
    realized_growth: float = 1.0
    end_date: date | None = None
    convexity: float = 0.0
    times: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.start <= 0:
            self.times = np.array([self.end])
        else:
            if self.realized_growth != 1.0:
                raise ValueError("realized_growth applies only to a contract already fixing")
            self.times = np.array([self.start, self.end])

    def rate(self, P: np.ndarray) -> float:
        if self.start <= 0:
            return (self.realized_growth / P[0] - 1.0) / self.accrual
        return (P[0] / P[1] - 1.0) / self.accrual

    def rate_grad(self, P: np.ndarray) -> np.ndarray:
        if self.start <= 0:
            return np.array([-self.realized_growth / P[0] ** 2]) / self.accrual
        return np.array([1.0 / P[1], -P[0] / P[1] ** 2]) / self.accrual


@dataclass
class OISSwap:
    """SOFR OIS par swap with payment delay.

    float leg  = sum_i (P(s_i) / P(e_i) - 1) * P(p_i)     (daily compounding, no cut-off)
    annuity    = sum_i tau_i * P(p_i)
    par rate   = float leg / annuity

    starts, ends, pays : accrual start, accrual end and payment time of each period.
    taus : fixed-leg year fractions (ACT/360).
    end_date : last accrual date, where the curve has its knot.
    """

    label: str
    starts: np.ndarray
    ends: np.ndarray
    pays: np.ndarray
    taus: np.ndarray
    quote: float
    end_date: date | None = None
    times: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.starts, self.ends, self.pays, self.taus = (
            np.asarray(a, dtype=float) for a in (self.starts, self.ends, self.pays, self.taus))
        self.times, inv = np.unique(np.r_[self.starts, self.ends, self.pays], return_inverse=True)
        k = len(self.starts)
        self._s, self._e, self._p = inv[:k], inv[k:2 * k], inv[2 * k:]

    def _legs(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        Ps, Pe, Pp = P[self._s], P[self._e], P[self._p]
        growth = Ps / Pe - 1.0
        return Ps, Pe, Pp, growth, growth @ Pp, self.taus @ Pp

    def rate(self, P: np.ndarray) -> float:
        *_, flt, ann = self._legs(P)
        return flt / ann

    def rate_grad(self, P: np.ndarray) -> np.ndarray:
        Ps, Pe, Pp, growth, flt, ann = self._legs(P)
        R = flt / ann
        g = np.zeros(len(self.times))
        np.add.at(g, self._s, Pp / Pe / ann)
        np.add.at(g, self._e, -Ps * Pp / Pe ** 2 / ann)
        np.add.at(g, self._p, (growth - R * self.taus) / ann)
        return g


@dataclass
class LinearConstraint:
    """Linear condition on the curve: sum_i coeffs_i * TR(times_i) = target.

    Used for assumptions that close the system where quotes alone are not enough.
    """

    label: str
    times: np.ndarray
    coeffs: np.ndarray
    target: float = 0.0

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=float)
        self.coeffs = np.asarray(self.coeffs, dtype=float)


def fixed_forward(label: str, t0: float, t1: float, f: float) -> LinearConstraint:
    """Piecewise-constant forward on [t0, t1] equal to f: (TR(t1) - TR(t0)) / (t1 - t0) = f."""
    h = t1 - t0
    return LinearConstraint(label, [t0, t1], [-1.0 / h, 1.0 / h], f)


def equal_step(label: str, t0: float, t1: float, t2: float, t3: float) -> LinearConstraint:
    """Equal forward steps on three consecutive segments: f23 - f12 = f12 - f01."""
    h1, h2, h3 = t1 - t0, t2 - t1, t3 - t2
    # 2 f12 - f01 - f23 = 0, with f_ab = (TR_b - TR_a) / (b - a)
    return LinearConstraint(
        label, [t0, t1, t2, t3],
        [1.0 / h1, -1.0 / h1 - 2.0 / h2, 2.0 / h2 + 1.0 / h3, -1.0 / h3], 0.0)
