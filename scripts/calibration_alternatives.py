"""Effect on the OAS of two richer volatility models (data of 2026-11-23, BVAL mid).

Cases, all priced with hwoas.pricing.quadrature:
  one factor, constant sigma     the production calibration (a and sigma from `calibrate`)
  one factor, sigma(t)           same a; sigma piecewise constant between the call dates, exact on the 8
                                 co-terminal swaptions
  two factors, c(t)              a_2, sigma_1, sigma_2, rho fitted to 20 VCUB swaptions (9M, 1Y, 2Y, 3Y x 1Y, 2Y, 3Y,
                                 5Y, 10Y) with a_1 = 0.001; then both volatilities scaled by c(t), exact on the 8
                                 co-terminal swaptions; also with rho fixed at -0.9, -0.3 and 0 and the rest refitted

Outputs (results/):
  calibration_alternatives.csv   parameters, RMSE on the 20 swaptions of the fit, RMSE on the 8 co-terminal and the
                                 12 near swaptions, OAS, option value, change of the OAS against the first case
  sigma_t.csv                    sigma(t) of the second case by period
  quadrature_check.csv           OAS of the first case by PDE (grids of oas_grid_convergence.csv, extrapolated) and by
                                 quadrature; two-factor OAS for 61, 101 and 151 nodes per factor

Usage: python scripts/calibration_alternatives.py     (about 1 minute)
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs
from hwoas.model.calibration import A_EXPIRIES, calibrate, model_normal_vol, vcub_swaptions
from hwoas.model.gaussian import GaussianModel, calibrate_scale, fit_two_factor
from hwoas.pricing.bonds import load_deep_dive
from hwoas.pricing.quadrature import solve_oas_quadrature

RES = Path(__file__).resolve().parents[1] / "results"
END = date(2029, 9, 28)
FIT_TENORS = (1, 2, 3, 5, 10)
RHOS = (None, -0.9, -0.3, 0.0)         # None: fitted


def rmse_bp(model, swaptions):
    return 1e4 * float(np.sqrt(np.mean([(model_normal_vol(model, s) - s.market_vol) ** 2 for s in swaptions])))


def main():
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    bond, px = load_deep_dive()
    clean = px["hp_mid"]
    cal = calibrate(curve, bond.call_dates, END)
    near, wide = vcub_swaptions(), vcub_swaptions(A_EXPIRIES, FIT_TENORS)

    const = GaussianModel(curve, cal.a, cal.sigma ** 2)
    sig_t = calibrate_scale(curve, cal.a, cal.sigma ** 2, cal.swaptions)
    cases = [("one factor, constant sigma", const, {"a1": cal.a, "sigma1_bp": 1e4 * cal.sigma}),
             ("one factor, sigma(t)", sig_t, {"a1": cal.a})]
    for rho in RHOS:
        f = fit_two_factor(curve, wide, rho=rho)
        name = "two factors, c(t)" + ("" if rho is None else f", rho = {rho}")
        cases.append((name, calibrate_scale(curve, f.a, f.cov, cal.swaptions),
                      {"a1": f.a[0], "a2": f.a[1], "sigma1_bp": 1e4 * f.sigma[0], "sigma2_bp": 1e4 * f.sigma[1],
                       "rho": f.rho, "rmse_fit_bp": f.rmse_bp}))
    rows = []
    for name, m, par in cases:
        oas, opt = solve_oas_quadrature(m, bond, clean)
        rows.append({"case": name, "a1": None, "a2": None, "sigma1_bp": None, "sigma2_bp": None, "rho": None,
                     "rmse_fit_bp": None} | par
                    | {"rmse_coterminal_bp": rmse_bp(m, cal.swaptions), "rmse_near_bp": rmse_bp(m, near),
                       "oas_bp": oas, "option_value": opt})
    table = pd.DataFrame(rows)
    table["oas_change_bp"] = table["oas_bp"] - table["oas_bp"].iloc[0]

    starts = np.r_[0.0, sig_t.knots]
    sigma = pd.DataFrame({"from_years": starts, "to_years": [s.expiry for s in cal.swaptions],
                          "sigma_bp": 1e4 * cal.sigma * sig_t.scale})

    pde = pd.read_csv(RES / "oas_grid_convergence.csv")["oas_bp"].to_numpy()
    check = [("one factor", "PDE, m = 400 (production)", pde[2]), ("one factor", "PDE, m = 1600", pde[-1]),
             ("one factor", "PDE, extrapolated", pde[-1] + (pde[-1] - pde[-2]) / 3)]
    check += [("one factor", f"quadrature, n = {n}", solve_oas_quadrature(const, bond, clean, n)[0]) for n in (401, 801, 1601)]
    check += [("two factors", f"quadrature, n = {n}", solve_oas_quadrature(cases[2][1], bond, clean, n)[0])
              for n in (61, 101, 151)]
    check = pd.DataFrame(check, columns=["model", "method", "oas_bp"])

    for name, df in (("calibration_alternatives", table), ("sigma_t", sigma), ("quadrature_check", check)):
        df.to_csv(RES / f"{name}.csv", index=False, float_format="%.6f" if name == "quadrature_check" else "%.4f")
        print(df.round(5).to_string(index=False), end="\n\n")


if __name__ == "__main__":
    main()
