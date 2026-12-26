"""Numerical error budget for the OAS of FHLB 5 09/28/29 (data of 2026-11-23).

Question: how much of the OAS (22.67 bp at the BVAL mid) is numerical error, and how does it
compare with the model and market uncertainty?

Stages (each fits in one short run; results are cached in results/):
  grid    OAS re-solved on a family of PDE grids, Delta t halved with Delta x, through and beyond
          the production grid (m = 400, Delta t = 1 day)      -> results/oas_grid_convergence.csv
  checks  domain truncation (OAS re-solved with n_sd = 3 to 9 at the production Delta x and Delta t,
          i.e. m = 400 n_sd / 6) and the Newton history of the
          curve bootstrap with e(k+1)/e(k)^2       -> results/numerical_checks.csv
  budget  spread sensitivity dP/ds, the two numerical error estimates, and the model/market
          ranges, in one table + figure       -> results/oas_error_budget.csv, figures/oas_error_budget.png

Usage: python scripts/oas_error_budget.py grid <m> [<m> ...]   (m in 100, 200, 400, 800, 1600)
       python scripts/oas_error_budget.py checks
       python scripts/oas_error_budget.py budget      (after grid and checks)

Numerical error estimates (production grid G0):
  1. Direct: OAS_h on each grid; with second-order convergence OAS_h = OAS* + C h^2, so the
     error of G0 is estimated by Richardson, (OAS_G0 - OAS_G1) * 4/3 (G1 = G0 refined once).
  2. Price-based: e_OAS = e_price / |dP/ds|, e_price = (P_G0 - P_G1) * 4/3 at the G0 OAS,
     dP/ds by a central difference of +-1 bp in the spread on G0.
  Root-finding: Brent stops when the bracket half-width is below xtol / 2 (plus rounding),
  i.e. |error in s| <= xtol = 1e-12 = 1e-8 bp.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs
from hwoas.model.calibration import calibrate, calibrate_sigma
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.roots import brent
from hwoas.plotting import COLORS, figure, save
from hwoas.pricing.bonds import load_deep_dive
from hwoas.pricing.callable_bond import XTOL, market_dirty_price, model_dirty_price, solve_oas
from hwoas.pricing.pde import Grid

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
A_RANGE = (0.03, 0.10)          # convention; above every estimate in results/mean_reversion.csv
END = date(2029, 9, 28)
M0, DT0 = 400, 1 / 365          # production grid (hwoas.pricing.pde.Grid defaults)
GRID_CSV = RES / "oas_grid_convergence.csv"


CHECKS_CSV = RES / "numerical_checks.csv"


def setup():
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    bond, px = load_deep_dive()
    return curve, bond, px, calibrate(curve, bond.call_dates, END)


def grid_for(m: int) -> Grid:
    return Grid(m=m, dt_max=DT0 * M0 / m)      # Delta t refined together with Delta x


def stage_grid(ms):
    curve, bond, px, cal = setup()
    hw = HullWhite(curve, cal.a, cal.sigma)
    target = market_dirty_price(bond, px["hp_mid"])
    s0 = solve_oas(hw, bond, px["hp_mid"]).oas_bp / 1e4      # production OAS, used as the bracket centre
    rows = []
    for m in ms:
        g = grid_for(m)
        s = brent(lambda s: model_dirty_price(hw, bond, s, True, g) - target, s0 - 2e-4, s0 + 2e-4, xtol=XTOL)
        rows.append({"m": m, "dt_days": 365 * g.dt_max, "oas_bp": 1e4 * s,
                     "price_at_production_oas": model_dirty_price(hw, bond, s0, True, g)})
        print(rows[-1], flush=True)
    new = pd.DataFrame(rows)
    if GRID_CSV.exists():
        old = pd.read_csv(GRID_CSV)
        new = pd.concat([old[~old["m"].isin(ms)], new])
    new = new.sort_values("m").reset_index(drop=True)
    d = new["oas_bp"].diff()
    new["oas_change_bp"] = d
    new["oas_change_ratio"] = d.shift(1) / d
    new.to_csv(GRID_CSV, index=False, float_format="%.10g")
    print(new.to_string(index=False))


def stage_checks():
    curve, bond, px, cal = setup()
    hw = HullWhite(curve, cal.a, cal.sigma)
    target = market_dirty_price(bond, px["hp_mid"])
    s0 = solve_oas(hw, bond, px["hp_mid"]).oas_bp / 1e4
    rows = []
    for n_sd in (3.0, 4.5, 6.0, 7.5, 9.0):
        g = Grid(n_sd=n_sd, m=int(round(M0 * n_sd / 6)))      # same Delta x as production
        s = brent(lambda s: model_dirty_price(hw, bond, s, True, g) - target, s0 - 2e-4, s0 + 2e-4, xtol=XTOL)
        rows.append({"check": "domain truncation", "k": n_sd, "value": 1e4 * s, "unit": "OAS bp (n_sd = k)",
                     "ratio": np.nan})
    h = curve.history                      # max|F| before each Newton step, then at the solution
    for k, e in enumerate(h):
        q = e / h[k - 1] ** 2 if k > 0 else np.nan
        rows.append({"check": "Newton bootstrap", "k": k, "value": e, "unit": "max|F|", "ratio": q})
    out = pd.DataFrame(rows)
    out.to_csv(CHECKS_CSV, index=False, float_format="%.15g")
    print(out.to_string(index=False))


def stage_budget():
    curve, bond, px, cal = setup()
    hw = HullWhite(curve, cal.a, cal.sigma)
    conv = pd.read_csv(GRID_CSV).set_index("m")
    base = solve_oas(hw, bond, px["hp_mid"])
    s0 = base.oas_bp / 1e4

    # spread sensitivity on the production grid (price per 100 per bp of spread)
    h = 1e-4
    dpds = (model_dirty_price(hw, bond, s0 + h, True) - model_dirty_price(hw, bond, s0 - h, True)) / 2  # per bp

    p0, p1 = conv.loc[M0, "price_at_production_oas"], conv.loc[2 * M0, "price_at_production_oas"]
    e_price = (p0 - p1) * 4 / 3
    e_oas_price_based = abs(e_price / dpds)
    e_oas_direct = abs(conv.loc[M0, "oas_bp"] - conv.loc[2 * M0, "oas_bp"]) * 4 / 3
    e_root = 1e4 * XTOL          # bp

    def oas_at(sigma, a=cal.a, clean=px["hp_mid"]):
        return solve_oas(HullWhite(curve, a, sigma), bond, clean).oas_bp

    bid, ask = oas_at(cal.sigma, clean=px["bid"]), oas_at(cal.sigma, clean=px["ask"])
    rmse = cal.rmse_bp / 1e4
    sig_lo, sig_hi = oas_at(cal.sigma - rmse), oas_at(cal.sigma + rmse)
    s08, s12 = oas_at(0.8 * cal.sigma), oas_at(1.2 * cal.sigma)
    tr = pd.read_csv(CHECKS_CSV)
    tr = tr[tr["check"] == "domain truncation"].set_index("k")["value"]
    e_trunc = abs(tr.loc[9.0] - tr.loc[6.0])
    a_oas = []
    for a in A_RANGE:
        c2 = calibrate_sigma(curve, a, cal.swaptions)
        a_oas.append(oas_at(c2.sigma, a=a))

    o0 = base.oas_bp
    o_fine = conv.loc[2 * M0, "oas_bp"] + (conv.loc[2 * M0, "oas_bp"] - conv.loc[M0, "oas_bp"]) / 3  # Richardson
    # (type, source, half range, how, OAS low, OAS high)
    rows = [
        ("numerical", "PDE discretization (direct, Richardson)", e_oas_direct,
         f"|OAS(m=400) - OAS(m=800)| x 4/3", min(o0, o_fine), max(o0, o_fine)),
        ("numerical", "PDE discretization (price error / dP/ds)", e_oas_price_based,
         f"|{e_price:.2e}| / {abs(dpds):.4f} per bp", np.nan, np.nan),
        ("numerical", "Root-finding tolerance (Brent)", e_root, "xtol = 1e-12 in s = 1e-8 bp", o0 - e_root, o0 + e_root),
        ("numerical", "Domain truncation (n_sd 6 -> 9)", e_trunc,
         "OAS at n_sd = 3 / 4.5 / 6 / 7.5 / 9: " + " / ".join(f"{v:.6f}" for v in tr.values) + " bp",
         min(tr.loc[6.0], tr.loc[9.0]), max(tr.loc[6.0], tr.loc[9.0])),
        ("model", "a = 0.03 to 0.10 (sigma recalibrated)", abs(a_oas[0] - a_oas[1]) / 2,
         f"OAS {a_oas[0]:.2f} to {a_oas[1]:.2f} bp; half range", min(a_oas), max(a_oas)),
        ("model", "sigma +- calibration RMSE", abs(sig_lo - sig_hi) / 2,
         f"RMSE {cal.rmse_bp:.2f} bp; OAS {sig_lo:.2f} to {sig_hi:.2f} bp; half range", min(sig_lo, sig_hi), max(sig_lo, sig_hi)),
        ("market", "BVAL bid/ask price", abs(bid - ask) / 2,
         f"OAS {bid:.2f} (bid) to {ask:.2f} (ask) bp; half range", min(bid, ask), max(bid, ask)),
        ("model", "sigma +- 20% (stress)", abs(s08 - s12) / 2,
         f"OAS {s08:.2f} to {s12:.2f} bp; half range", min(s08, s12), max(s08, s12)),
    ]
    out = pd.DataFrame(rows, columns=["type", "source", "oas_uncertainty_bp", "how", "oas_low_bp", "oas_high_bp"])
    out["oas_base_bp"] = o0
    out["dp_ds_per_bp"] = dpds
    out.to_csv(RES / "oas_error_budget.csv", index=False, float_format="%.6g")
    print(f"OAS {base.oas_bp:.4f} bp, dP/ds = {dpds:.5f} per 100 per bp")
    print(out[["type", "source", "oas_uncertainty_bp", "how"]].to_string(index=False))

    # figure: horizontal bars, log scale (the sources span seven orders of magnitude)
    # the two discretization estimates agree: plot the direct one; truncation is below
    # the root-finding tolerance, so it is reported in the table only
    show = out.drop(index=[1, 3])
    color = {"numerical": COLORS["model"], "model": COLORS["benchmark"], "market": COLORS["benchmark"]}
    with figure(figsize=(6.6, 4.4)) as fig:
        ax = fig.add_subplot(111)
        y = np.arange(len(show))[::-1]
        ax.barh(y, show["oas_uncertainty_bp"], color=[color[t] for t in show["type"]], height=0.55)
        for yi, v in zip(y, show["oas_uncertainty_bp"]):
            ax.text(v * 1.5, yi, f"{v:.1e}" if v < 1e-3 else f"{v:.2g}" if v < 1 else f"{v:.1f}",
                    va="center", fontsize=9, color=COLORS["note"])
        labels = ["PDE grid error (m = 400, Δt = 1 day)", "Root-finding tolerance (Brent)",
                  "a from 0.03 to 0.10 (σ recalibrated)", f"σ ± calibration RMSE ({cal.rmse_bp:.2f} bp)",
                  "BVAL bid/ask (half spread)", "σ ± 20% (stress)"]
        ax.set_yticks(y, labels)
        ax.set_xscale("log")
        ax.set_xlim(1e-9, 300)
        ax.set(xlabel="OAS uncertainty (bp, log scale)")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=COLORS["model"], label="Numerical"),
                           Patch(color=COLORS["benchmark"], label="Model and market")],
                  loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
        save(fig, FIG / "oas_error_budget.png")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("grid", "checks", "budget"):
        sys.exit(__doc__)
    if sys.argv[1] == "grid":
        stage_grid([int(v) for v in sys.argv[2:]] or [100, 200, 400, 800])
    elif sys.argv[1] == "checks":
        stage_checks()
    else:
        stage_budget()
