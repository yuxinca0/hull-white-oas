"""Calibrate the Hull-White mean reversion a and volatility sigma to ATM swaptions.

Market price of an ATM swaption (Bachelier, normal vol s_N):   A * s_N * sqrt(T / (2 pi)).
The model's implied normal vol of the same swaption is therefore
    s_model = HW price / (A * sqrt(T / (2 pi))).

Two steps (`calibrate`):
1. a: least squares on the 12 VCUB swaptions 9M, 1Y, 2Y, 3Y x 1Y, 2Y, 3Y with one sigma per expiry, so that a is
   set only by how the vol changes with tenor at a given expiry; only a is kept.
2. sigma: least squares on the co-terminal swaptions with a fixed and one constant sigma.
Both minimize sum_i (s_model_i - s_N_i)^2 by Gauss-Newton with central-difference derivatives.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from hwoas.config import TRADE_DATE
from hwoas.curve.base import DiscountCurve
from hwoas.curve.sofr_curve import year
from hwoas.dates import act360, add_months, modified_following
from hwoas.marketdata.vols import atm_normal_vol, label_months
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.linalg import lu_factor, lu_solve

A_EXPIRIES = ("9M", "1Y", "2Y", "3Y")    # VCUB rows used to estimate a
A_TENORS = (1, 2, 3)                     # VCUB columns (years) used to estimate a


class SwaptionModel(Protocol):
    """What the calibration needs from a model: HullWhite, or GaussianModel for the alternatives."""

    def P0(self, t: ArrayLike) -> np.ndarray: ...

    def swaption(self, expiry: float, pay_times: np.ndarray, taus: np.ndarray, strike: float, payer: bool = True) -> float: ...


@dataclass
class Swaption:
    label: str
    expiry: float          # years
    pay_times: np.ndarray  # fixed-leg payment times (years)
    taus: np.ndarray       # fixed-leg accruals (ACT/360)
    market_vol: float      # ATM normal vol, decimal

    def annuity(self, model: SwaptionModel) -> float:
        return float(self.taus @ model.P0(self.pay_times))

    def forward_rate(self, model: SwaptionModel) -> float:
        return float((model.P0(self.expiry) - model.P0(self.pay_times[-1])) / self.annuity(model))


def coterminal_swaptions(call_dates: list[date], end: date) -> list[Swaption]:
    """One swaption per call date: expiry = call date, annual fixed leg rolled back from `end`."""
    out = []
    for cd in call_dates:
        ends = [end]
        k = 1
        while add_months(end, -12 * k) > cd:
            ends.insert(0, add_months(end, -12 * k))
            k += 1
        adj = [modified_following(d) for d in ends]
        st = [cd] + adj[:-1]
        out.append(Swaption(
            label=f"{cd:%m/%y} into {end:%m/%y}",
            expiry=year(cd), pay_times=np.array([year(d) for d in adj]),
            taus=np.array([act360(a, b) for a, b in zip(st, adj)]),
            market_vol=atm_normal_vol(year(cd), (end - cd).days / 365.0)))
    return out


def vcub_swaptions(expiries: Sequence[str] = A_EXPIRIES, tenors: Sequence[int] = A_TENORS) -> list[Swaption]:
    """One swaption per VCUB cell: annual fixed leg, Modified Following, vol as quoted."""
    out = []
    for e in expiries:
        m = label_months(e)
        exp = modified_following(add_months(TRADE_DATE, m))
        for n in tenors:
            ends = [modified_following(add_months(TRADE_DATE, m + 12 * k)) for k in range(1, n + 1)]
            out.append(Swaption(
                label=f"{e} x {n}Y", expiry=year(exp), pay_times=np.array([year(d) for d in ends]),
                taus=np.array([act360(a, b) for a, b in zip([exp] + ends[:-1], ends)]),
                market_vol=atm_normal_vol(m / 12.0, float(n))))
    return out


def model_normal_vol(model: SwaptionModel, sw: Swaption) -> float:
    K = sw.forward_rate(model)
    price = model.swaption(sw.expiry, sw.pay_times, sw.taus, K, payer=True)
    return price / (sw.annuity(model) * np.sqrt(sw.expiry / (2 * np.pi)))


class _VolFit:
    """Fit quality shared by the two calibration steps; subclasses hold `swaptions` and `model_vols`."""
    swaptions: list[Swaption]
    model_vols: np.ndarray

    @property
    def market_vols(self) -> np.ndarray:
        return np.array([s.market_vol for s in self.swaptions])

    @property
    def rmse_bp(self) -> float:
        return float(1e4 * np.sqrt(np.mean((self.model_vols - self.market_vols) ** 2)))


@dataclass
class Calibration(_VolFit):
    sigma: float
    a: float
    swaptions: list[Swaption]
    model_vols: np.ndarray
    iterations: int
    a_fit: MeanReversionFit | None = None      # step 1 (set by `calibrate`)


def calibrate_sigma(curve: DiscountCurve, a: float, swaptions: list[Swaption], sigma0: float = 0.01,
                    tol: float = 1e-9, max_iter: int = 30) -> Calibration:
    def resid(s: float) -> np.ndarray:
        m = HullWhite(curve, a, s)
        return np.array([model_normal_vol(m, sw) for sw in swaptions]) - np.array([sw.market_vol for sw in swaptions])

    s = sigma0
    for it in range(1, max_iter + 1):
        r = resid(s)
        h = 1e-6 * s
        J = (resid(s + h) - resid(s - h)) / (2 * h)
        step = -(J @ r) / (J @ J)
        s += step
        if abs(step) <= tol * s:
            m = HullWhite(curve, a, s)
            return Calibration(s, a, swaptions, np.array([model_normal_vol(m, sw) for sw in swaptions]), it)
    raise RuntimeError("sigma calibration did not converge")


@dataclass
class MeanReversionFit(_VolFit):
    a: float
    sigmas: np.ndarray          # one per expiry (or a single one)
    swaptions: list[Swaption]
    model_vols: np.ndarray
    iterations: int


def calibrate_mean_reversion(curve: DiscountCurve, swaptions: list[Swaption], sigma_by_expiry: bool = True, a0: float = 0.03,
                             sigma0: float = 0.01, tol: float = 1e-8, max_iter: int = 50) -> MeanReversionFit:
    """Least-squares fit of a together with one sigma per expiry (or a single sigma if sigma_by_expiry is False).

    Gauss-Newton: the normal equations J'J d = -J'r are solved by LU; the step is halved while it makes a
    parameter non-positive or raises the sum of squares.
    """
    market = np.array([sw.market_vol for sw in swaptions])
    if sigma_by_expiry:
        expiries, group = np.unique([sw.expiry for sw in swaptions], return_inverse=True)
        if len(swaptions) <= len(expiries):
            raise ValueError("a is not identified: need two tenors for at least one expiry")
    else:
        group = np.zeros(len(swaptions), dtype=int)

    def resid(p: np.ndarray) -> np.ndarray:
        models = [HullWhite(curve, p[0], s) for s in p[1:]]
        return np.array([model_normal_vol(models[g], sw) for g, sw in zip(group, swaptions)]) - market

    p = np.r_[a0, np.full(group.max() + 1, sigma0)]
    r = resid(p)
    for it in range(1, max_iter + 1):
        J = np.empty((len(swaptions), len(p)))
        for j in range(len(p)):
            h = np.zeros(len(p))
            h[j] = 1e-5 * p[j]
            J[:, j] = (resid(p + h) - resid(p - h)) / (2 * h[j])
        step = lu_solve(lu_factor(J.T @ J), -(J.T @ r))
        for _ in range(40):
            q = p + step
            if q.min() > 0 and (rq := resid(q)) @ rq <= (r @ r) * (1 + 1e-12):
                break
            step = step / 2
        else:
            raise RuntimeError("no descent step in the mean reversion calibration")
        p, r = q, rq
        if np.all(np.abs(step) <= tol * p):
            return MeanReversionFit(float(p[0]), p[1:], swaptions, r + market, it)
    raise RuntimeError("mean reversion calibration did not converge")


def calibrate(curve: DiscountCurve, call_dates: list[date], end: date) -> Calibration:
    """Production calibration: a from the 12 VCUB swaptions, then sigma from the co-terminal swaptions."""
    fit = calibrate_mean_reversion(curve, vcub_swaptions())
    return replace(calibrate_sigma(curve, fit.a, coterminal_swaptions(call_dates, end)), a_fit=fit)
