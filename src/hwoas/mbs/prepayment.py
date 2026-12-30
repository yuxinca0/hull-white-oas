"""Prepayment model: housing turnover plus refinancing.

Single monthly mortality (SMM) of a loan of age `a` months, in calendar month m, with incentive
x = note rate - mortgage rate `lag` months earlier (percentage points):

    turnover    T = kT T0 s(size) [1 + amp cos(2 pi (m - phase) / 12)] min(1, a / ramp_T) exp(slope min(x, 0))
    refinance   R = kR Rmax q(size) / (1 + exp(-(x - mid) / width)) min(1, a / ramp_R) exp(-theta b)
    SMM         1 - (1 - T)(1 - R)

b is the average of max(x, 0) over the previous 24 months (burnout). kT and kR scale the long-run curve to a chosen
period. Loan-size classes: up to 150, 150-200, 200-300, 300-400 (reference), 400-550 and above 550 thousand dollars.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from hwoas.config import ROOT

PARAMETERS = ROOT / "data" / "processed" / "prepayment_parameters.json"
SIZE_LIMITS = (150e3, 200e3, 300e3, 400e3, 550e3)      # upper limits of the first five classes, dollars
BURNOUT_MONTHS = 24


def size_class(loan_size: float) -> int:
    return int(np.searchsorted(SIZE_LIMITS, loan_size))


@dataclass(frozen=True)
class PrepaymentModel:
    turnover: float                        # T0, monthly
    lock_in: float                         # slope for x < 0
    season_amp: float
    season_phase: float                    # month index, 0 = January
    turnover_ramp: float                   # months
    refi_max: float                        # Rmax, monthly
    refi_mid: float                        # percentage points
    refi_width: float
    refi_ramp: float                       # months
    size_refi: tuple[float, ...]           # q, one per size class
    size_turnover: tuple[float, ...]       # s
    lag: int = 1                           # months from rate to prepayment
    burnout: float = 0.0                   # theta

    def scaled(self, turnover: float, refi: float) -> PrepaymentModel:
        """Multiply the turnover and the refinancing level by kT and kR."""
        return replace(self, turnover=self.turnover * turnover, refi_max=self.refi_max * refi)

    def with_size_ratio(self, low: int, high: int, refi: float | None = None, turnover: float | None = None) -> PrepaymentModel:
        """Set the multiplier of size class `low` to a given fraction of class `high`."""
        q, s = list(self.size_refi), list(self.size_turnover)
        if refi is not None:
            q[low] = refi * q[high]
        if turnover is not None:
            s[low] = turnover * s[high]
        return replace(self, size_refi=tuple(q), size_turnover=tuple(s))

    def smm(self, incentive: np.ndarray, burn: np.ndarray | float, age: int, month: int, size: int) -> np.ndarray:
        """Monthly prepayment rate on each path; `month` counts from 0 = January."""
        season = 1 + self.season_amp * np.cos(2 * np.pi * (month - self.season_phase) / 12)
        turnover = (self.turnover * self.size_turnover[size] * season * min(1.0, age / self.turnover_ramp)
                    * np.exp(self.lock_in * np.minimum(incentive, 0.0)))
        refi = (self.refi_max * self.size_refi[size] / (1 + np.exp(-(incentive - self.refi_mid) / self.refi_width))
                * min(1.0, age / self.refi_ramp) * np.exp(-self.burnout * burn))
        return 1 - (1 - turnover) * (1 - np.clip(refi, 0.0, 0.9))


def from_vector(p: np.ndarray, lag: int = 1) -> PrepaymentModel:
    """The 19 parameters of `scripts/checks/estimate_prepayment.py` as a model."""
    e = np.exp(p)
    return PrepaymentModel(
        turnover=e[0], lock_in=p[1], season_amp=p[2], season_phase=p[3], turnover_ramp=e[4],
        refi_max=e[5], refi_mid=p[6], refi_width=e[7], refi_ramp=e[8],
        size_refi=(*e[9:12], 1.0, *e[12:14]), size_turnover=(*e[14:17], 1.0, *e[17:19]), lag=lag)


def load_parameters(path: Path = PARAMETERS) -> dict[str, Any]:
    return json.loads(path.read_text())


def load_model(period: str = "2024-10", lag: int = 1, path: Path = PARAMETERS) -> PrepaymentModel:
    """Long-run curve scaled to the 12 months that start in `period`; period "long-run" leaves it unscaled.

    For lags of 2 and 3 months the curve is the one estimated with that lag. Its multipliers are stored for 2024-10
    only, so another period uses the multipliers of the 1-month lag.
    """
    data = load_parameters(path)
    model = from_vector(np.array(data["shape"][str(lag)]), lag)
    if period == "long-run":
        return model
    own = data["multipliers_by_lag"][str(lag)] if period == "2024-10" else data["multipliers"][period]
    return model.scaled(own["turnover"], own["refi"])
