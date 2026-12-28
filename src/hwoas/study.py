"""The bond study on the trade date of config.yaml: paths, market data and calibrated model shared by the scripts.

load_study()   SOFR curve, calibrated a and sigma, FHLB 5 09/28/29 and its three peers with their BVAL prices.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from hwoas.config import CONFIG, ROOT, TRADE_DATE, fill_path
from hwoas.curve.bootstrap import BootstrapResult, bootstrap
from hwoas.curve.sofr_curve import CurveInputs, formal_inputs
from hwoas.model.calibration import Calibration, calibrate
from hwoas.model.hull_white import HullWhite
from hwoas.pricing.bonds import CallableBond, load_deep_dive, load_peers

RES, FIG = ROOT / "results", ROOT / "figures"
TRADE = pd.Timestamp(TRADE_DATE)
TREASURY = ROOT / fill_path(CONFIG["paths"]["treasury_raw"], TRADE)

END = date(2029, 9, 28)                              # maturity of FHLB 5 09/28/29
FACE = 10e6                                          # hedge figures are quoted for USD 10 million face
AXES = ("moneyness_bp", "effective_duration")        # axes of the line through the comparable bonds


@dataclass(frozen=True)
class Study:
    inputs: CurveInputs
    curve: BootstrapResult
    cal: Calibration
    prices: dict[str, float]                                     # FHLB 5 09/28/29: hp_mid, srch_mid, bid, ask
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
