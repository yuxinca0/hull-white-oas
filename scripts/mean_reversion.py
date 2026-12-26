"""Estimate of the Hull-White mean reversion a, its stability, and what it does to the OAS (data of 2026-11-23).

Outputs (results/):
  mean_reversion.csv    one row per case: a, RMSE of the fit on its own sample, sigma and RMSE on the 8 co-terminal
                        swaptions, OAS and option value (BVAL mid)
                        cases: estimate on the 12 near cells (used); the same without one expiry or one tenor;
                        one sigma for all 12 cells; other parts of the VCUB table; a fixed at 0.01, 0.03 and 0.05
                        (RMSE on the 12 near cells with sigma fitted per expiry)
  mean_reversion_fit.csv  market and model normal vol of the 12 near cells at the estimate and at a = 0.03, sigma
                        fitted per expiry in both
  vol_level.csv         OAS when every co-terminal vol is shifted by the same number of bp (sigma recalibrated)

Near cells = VCUB expiries 9M, 1Y, 2Y, 3Y x tenors 1Y, 2Y, 3Y.

Usage: python scripts/mean_reversion.py     (about 1 minute on 4 cores)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs
from hwoas.model.calibration import (A_EXPIRIES, A_TENORS, calibrate_mean_reversion, calibrate_sigma,
                                     coterminal_swaptions, vcub_swaptions)
from hwoas.model.hull_white import HullWhite
from hwoas.pricing.bonds import load_deep_dive
from hwoas.pricing.callable_bond import solve_oas

RES = Path(__file__).resolve().parents[1] / "results"
END = date(2029, 9, 28)
LONG = ("1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y")
SHIFTS = (-10, -5, -2, 0, 2, 5, 10)       # bp


def samples():
    out = {"near cells (used)": (A_EXPIRIES, A_TENORS), "near cells, one sigma": (A_EXPIRIES, A_TENORS)}
    out |= {f"near cells without {e} expiry": (tuple(x for x in A_EXPIRIES if x != e), A_TENORS) for e in A_EXPIRIES}
    out |= {f"near cells without {n}Y tenor": (A_EXPIRIES, tuple(x for x in A_TENORS if x != n)) for n in A_TENORS}
    out |= {"9M-3Y x 1Y-5Y": (A_EXPIRIES, (1, 2, 3, 4, 5)), "1Y-10Y x 1Y-10Y": (LONG, (1, 2, 3, 4, 5, 7, 10))}
    return out


def fit_at(curve, a):
    """RMSE (bp) and model vols of the 12 near cells at a given a, sigma fitted for each expiry on its own."""
    near = vcub_swaptions()
    vols = np.concatenate([calibrate_sigma(curve, a, [s for s in near if s.expiry == e]).model_vols
                           for e in sorted({s.expiry for s in near})])
    return 1e4 * float(np.sqrt(np.mean((vols - [s.market_vol for s in near]) ** 2))), vols


def job(args):
    curve, bond, clean, case, cells, a = args
    if cells is None:
        row = {"case": case, "cells": 12, "a": a, "rmse_fit_bp": fit_at(curve, a)[0]}
    else:
        fit = calibrate_mean_reversion(curve, vcub_swaptions(*cells), sigma_by_expiry="one sigma" not in case)
        a = fit.a
        row = {"case": case, "cells": len(fit.swaptions), "a": a, "rmse_fit_bp": fit.rmse_bp}
    cal = calibrate_sigma(curve, a, coterminal_swaptions(bond.call_dates, END))
    r = solve_oas(HullWhite(curve, a, cal.sigma), bond, clean)
    return row | {"sigma_bp": 1e4 * cal.sigma, "rmse_coterminal_bp": cal.rmse_bp, "oas_bp": r.oas_bp,
                  "option_value": r.option_value}


def shift_job(args):
    curve, bond, clean, a, d = args
    sws = [replace(s, market_vol=s.market_vol + d / 1e4) for s in coterminal_swaptions(bond.call_dates, END)]
    sigma = calibrate_sigma(curve, a, sws).sigma
    return {"vol_shift_bp": d, "sigma_bp": 1e4 * sigma, "oas_bp": solve_oas(HullWhite(curve, a, sigma), bond, clean).oas_bp}


def main():
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    bond, px = load_deep_dive()
    clean = px["hp_mid"]
    cases = [(n, c, None) for n, c in samples().items()] + [(f"a = {a} (fixed)", None, a) for a in (0.01, 0.03, 0.05)]
    fit = calibrate_mean_reversion(curve, vcub_swaptions())
    with ProcessPoolExecutor() as ex:
        table = pd.DataFrame(list(ex.map(job, [(curve, bond, clean, *c) for c in cases])))
        level = pd.DataFrame(list(ex.map(shift_job, [(curve, bond, clean, fit.a, d) for d in SHIFTS])))
    cells = pd.DataFrame({"swaption": [s.label for s in fit.swaptions], "market_bp": 1e4 * fit.market_vols,
                          "model_bp": 1e4 * fit.model_vols, "model_a003_bp": 1e4 * fit_at(curve, 0.03)[1]})
    for name, df in (("mean_reversion", table), ("mean_reversion_fit", cells), ("vol_level", level)):
        df.to_csv(RES / f"{name}.csv", index=False, float_format="%.4f")
        print(df.round(4).to_string(index=False), end="\n\n")


if __name__ == "__main__":
    main()
