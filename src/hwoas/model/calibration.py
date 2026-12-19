"""Calibrate the Hull-White sigma to co-terminal ATM swaptions (mean reversion a fixed).

Market price of an ATM swaption (Bachelier, normal vol s_N):   A * s_N * sqrt(T / (2 pi)).
The model's implied normal vol of the same swaption is therefore
    s_model = HW price / (A * sqrt(T / (2 pi))),
and sigma is chosen to minimize sum_i (s_model_i - s_N_i)^2 by Gauss-Newton
(one parameter; derivative by central difference).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from hwoas.curve.sofr_curve import SETTLE, year
from hwoas.dates import act360, add_months, modified_following
from hwoas.marketdata.vols import atm_normal_vol
from hwoas.model.hull_white import HullWhite


@dataclass
class Swaption:
    label: str
    expiry: float          # years
    pay_times: np.ndarray  # fixed-leg payment times (years)
    taus: np.ndarray       # fixed-leg accruals (ACT/360)
    market_vol: float      # ATM normal vol, decimal

    def annuity(self, model):
        return float(self.taus @ model.P0(self.pay_times))

    def forward_rate(self, model):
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
        starts = [cd] + ends[:-1]
        adj = [modified_following(d) for d in ends]
        st = [cd] + adj[:-1]
        out.append(Swaption(
            label=f"{cd:%m/%y} into {end:%m/%y}",
            expiry=year(cd), pay_times=np.array([year(d) for d in adj]),
            taus=np.array([act360(a, b) for a, b in zip(st, adj)]),
            market_vol=atm_normal_vol(year(cd), (end - cd).days / 365.0)))
    return out


def model_normal_vol(model: HullWhite, sw: Swaption) -> float:
    K = sw.forward_rate(model)
    price = model.swaption(sw.expiry, sw.pay_times, sw.taus, K, payer=True)
    return price / (sw.annuity(model) * np.sqrt(sw.expiry / (2 * np.pi)))


@dataclass
class Calibration:
    sigma: float
    a: float
    swaptions: list
    model_vols: np.ndarray
    iterations: int

    @property
    def market_vols(self):
        return np.array([s.market_vol for s in self.swaptions])

    @property
    def rmse_bp(self):
        return float(1e4 * np.sqrt(np.mean((self.model_vols - self.market_vols) ** 2)))


def calibrate_sigma(curve, a: float, swaptions: list[Swaption], sigma0: float = 0.01,
                    tol: float = 1e-9, max_iter: int = 30) -> Calibration:
    def resid(s):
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
