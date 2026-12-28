"""The bond study of 2026-11-23: paths, dates, market data and calibrated model shared by the scripts.

load_study()   SOFR curve, calibrated a and sigma, FHLB 5 09/28/29 and its three peers with their BVAL prices.
BumpedCurve    curve with shifted zero rates (parallel, or one key rate).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import CurveInputs, formal_inputs
from hwoas.model.calibration import Calibration, calibrate
from hwoas.model.hull_white import HullWhite
from hwoas.pricing.bonds import CallableBond, load_deep_dive, load_peers

ROOT = Path(__file__).resolve().parents[2]
RES, FIG = ROOT / "results", ROOT / "figures"
TREASURY = ROOT / "data" / "raw" / "treasury" / "daily-treasury-rates-2026.csv"

TRADE = pd.Timestamp("2026-11-23")
END = date(2029, 9, 28)                              # maturity of FHLB 5 09/28/29
KEYS = (1.0, 2.0, 3.0)                               # key rates and hedge swaps, years
FACE = 10e6                                          # hedge figures are quoted for USD 10 million face
AXES = ("moneyness_bp", "effective_duration")        # axes of the line through the comparable bonds


@dataclass(frozen=True)
class Study:
    inputs: CurveInputs
    curve: object
    cal: Calibration
    prices: dict                                     # FHLB 5 09/28/29: hp_mid, srch_mid, bid, ask
    bonds: list[tuple[CallableBond, dict]]           # FHLB 5 09/28/29 first, then the peers; bid, mid, ask

    @property
    def bond(self) -> CallableBond:
        return self.bonds[0][0]

    @property
    def model(self) -> HullWhite:
        return HullWhite(self.curve, self.cal.a, self.cal.sigma)


def load_study() -> Study:
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    bond, px = load_deep_dive()
    bonds = [(bond, {"bid": px["bid"], "mid": px["hp_mid"], "ask": px["ask"]})] + load_peers()
    return Study(ci, curve, calibrate(curve, bond.call_dates, END), px, bonds)


class BumpedCurve:
    """Curve with zero rates raised by bp * w(t); w = 1 (key None) or the hat function of one key tenor."""

    def __init__(self, base, bp, key=None):
        self.base, self.d, self.key = base, bp / 1e4, key

    def df(self, t):
        t = np.asarray(t, dtype=float)
        w = 1.0 if self.key is None else np.interp(t, KEYS, [float(k == self.key) for k in KEYS])
        return self.base.df(t) * np.exp(-self.d * w * t)
