"""Part II and III results for FHLB 5 09/28/29 on 2026-11-23.

Outputs (results/): hw_calibration.csv, oas_deep_dive.csv (OAS, Z-spread, option cost), pde_convergence.csv,
oas_sensitivity.csv, price_vs_shift.csv; figures/: calibration_fit.png,
pde_convergence.png, price_vs_shift.png.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs, year
from hwoas.model.calibration import calibrate, calibrate_sigma
from hwoas.model.hull_white import HullWhite
from hwoas.plotting import BENCHMARK, COLORS, KNOT, MODEL, figure, save
from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive
from hwoas.pricing.callable_bond import bond_events, market_dirty_price, model_dirty_price, solve_oas, solve_z_spread
from hwoas.pricing.pde import Event, Grid, cashflow, solve

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
END = date(2029, 9, 28)


class ShiftedCurve:
    """Curve with every zero rate shifted by `bp` (parallel shift of TR by bp * t)."""

    def __init__(self, base, bp):
        self.base, self.d = base, bp / 1e4

    def df(self, t):
        t = np.asarray(t, dtype=float)
        return self.base.df(t) * np.exp(-self.d * t)

    def forward(self, t):
        return self.base.forward(t) + self.d


def main():
    RES.mkdir(exist_ok=True)
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    bond, px = load_deep_dive()

    # ---- Part II: calibration
    cal = calibrate(curve, bond.call_dates, END)
    a_hat, sws = cal.a, cal.swaptions
    hw = HullWhite(curve, a_hat, cal.sigma)
    pd.DataFrame({"swaption": [s.label for s in sws], "expiry_years": [s.expiry for s in sws],
                  "market_normal_vol_bp": 1e4 * cal.market_vols, "model_normal_vol_bp": 1e4 * cal.model_vols,
                  "error_bp": 1e4 * (cal.model_vols - cal.market_vols)}).to_csv(RES / "hw_calibration.csv", index=False, float_format="%.3f")
    print(f"a = {a_hat:.4f} (RMSE {cal.a_fit.rmse_bp:.2f} bp on {len(cal.a_fit.swaptions)} swaptions), sigma = {cal.sigma:.6f} ({1e4 * cal.sigma:.1f} bp), RMSE {cal.rmse_bp:.2f} bp, {cal.iterations} Gauss-Newton iterations")

    # ---- Part III: OAS at each price
    rows = []
    for key, label in [("hp_mid", "BVAL mid (HP)"), ("srch_mid", "BVAL mid (SRCH)"), ("bid", "BVAL bid"), ("ask", "BVAL ask")]:
        r = solve_oas(hw, bond, px[key])
        rows.append({"price_source": label, "clean_price": r.clean_price, "dirty_price": r.callable_price_at_oas,
                     "oas_bp": r.oas_bp, "bullet_dirty_at_oas": r.bullet_price_at_oas, "call_option_value": r.option_value})
        z = solve_z_spread(hw, bond, px[key])
        rows[-1].update({"z_spread_bp": z, "option_cost_bp": z - r.oas_bp})
    oas = pd.DataFrame(rows)
    oas.to_csv(RES / "oas_deep_dive.csv", index=False, float_format="%.4f")
    print(oas.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    base = solve_oas(hw, bond, px["hp_mid"])
    s = base.oas_bp / 1e4

    # ---- effective duration and convexity at fixed OAS (+-25 bp parallel zero-rate shift)
    def price(bp, callable_=True, sigma=cal.sigma, a=a_hat):
        return model_dirty_price(HullWhite(ShiftedCurve(curve, bp), a, sigma), bond, s, callable_)

    h = 25.0
    for name, cb in [("callable", True), ("bullet", False)]:
        p0, pu, pdn = price(0, cb), price(h, cb), price(-h, cb)
        dur = (pdn - pu) / (2 * p0 * h / 1e4)
        conv = (pdn + pu - 2 * p0) / (p0 * (h / 1e4) ** 2)
        print(f"{name:8s}: price {p0:.4f}, effective duration {dur:.3f}, effective convexity {conv:.1f}")
        rows_dc = rows_dc if "rows_dc" in dir() else []
        rows_dc.append({"bond": name, "dirty_price": p0, "effective_duration": dur, "effective_convexity": conv})
    pd.DataFrame(rows_dc).to_csv(RES / "risk_deep_dive.csv", index=False, float_format="%.4f")

    # ---- price vs parallel shift (negative convexity)
    shifts = np.arange(-200, 201, 25)
    pv = pd.DataFrame({"shift_bp": shifts, "callable": [price(b, True) for b in shifts],
                       "bullet": [price(b, False) for b in shifts]})
    pv.to_csv(RES / "price_vs_shift.csv", index=False, float_format="%.4f")

    # ---- sensitivity of the OAS to a (sigma re-calibrated) and to sigma (a fixed)
    sens = []
    for a in (a_hat, 0.01, 0.03, 0.05, 0.10):
        c2 = calibrate_sigma(curve, a, sws)
        r = solve_oas(HullWhite(curve, a, c2.sigma), bond, px["hp_mid"])
        sens.append({"case": "a estimated" if a == a_hat else f"a = {a}", "a": a, "sigma_bp": 1e4 * c2.sigma, "calib_rmse_bp": c2.rmse_bp,
                     "oas_bp": r.oas_bp, "option_value": r.option_value})
    for k in (0.8, 1.2):
        r = solve_oas(HullWhite(curve, a_hat, k * cal.sigma), bond, px["hp_mid"])
        sens.append({"case": f"sigma x {k}", "a": a_hat, "sigma_bp": 1e4 * k * cal.sigma, "calib_rmse_bp": np.nan,
                     "oas_bp": r.oas_bp, "option_value": r.option_value})
    sens = pd.DataFrame(sens)
    sens.to_csv(RES / "oas_sensitivity.csv", index=False, float_format="%.3f")
    print(sens.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- PDE convergence: European option on the coupon bond (closed form) and the callable bond
    t_exp = year(bond.call_dates[0])
    dates, amt = bond.cashflows()
    t_cf = np.array([year(d) for d in dates])
    keep = t_cf > t_exp
    exact = hw.coupon_bond_option(t_exp, t_cf[keep], amt[keep], 100.0, call=True)
    ev = [cashflow(ti, ci) for ti, ci in zip(t_cf[keep], amt[keep])] + [Event(t_exp, lambda V, x: np.maximum(V - 100.0, 0.0), kink=True)]
    conv = []
    for m, dt in [(50, 1 / 12), (100, 1 / 24), (200, 1 / 48), (400, 1 / 96), (800, 1 / 192)]:
        g = Grid(m=m, dt_max=dt)
        e = solve(hw, ev, grid=g) - exact
        c_px = model_dirty_price(hw, bond, s, True, g)
        conv.append({"m": m, "dt_days": 365 * dt, "euro_option_error": e, "callable_price": c_px})
    conv = pd.DataFrame(conv)
    conv["error_ratio"] = conv["euro_option_error"].shift(1) / conv["euro_option_error"]
    conv["callable_change"] = conv["callable_price"].diff()
    conv["callable_change_ratio"] = conv["callable_change"].shift(1) / conv["callable_change"]
    conv.to_csv(RES / "pde_convergence.csv", index=False, float_format="%.3e")
    print(conv.to_string(index=False))

    # ---- figures
    with figure(figsize=(7, 3.6)) as fig:
        ax = fig.add_subplot(111)
        x = [s_.expiry for s_ in sws]
        ax.plot(x, 1e4 * cal.market_vols, "o", color=COLORS["red"], label="Market (VCUB, interpolated)")
        ax.plot(x, 1e4 * cal.model_vols, **MODEL, marker="s", ms=4, label=f"Hull-White, a = {a_hat:.3f}, σ = {1e4 * cal.sigma:.1f} bp")
        ax.set(xlabel="Swaption expiry = call date (years)", ylabel="ATM normal vol (bp)")
        ax.legend(loc="lower left")
        save(fig, FIG / "calibration_fit.png")
    with figure(figsize=(6, 4)) as fig:
        ax = fig.add_subplot(111)
        ax.loglog(conv["m"], conv["euro_option_error"].abs(), **MODEL, marker="o", label="|PDE − closed form|")
        ref = conv["euro_option_error"].abs().iloc[0] * (conv["m"].iloc[0] / conv["m"]) ** 2
        ax.loglog(conv["m"], ref, **BENCHMARK, label="slope −2 (second order)")
        ax.set(xlabel="x intervals m (Δt halved with Δx)", ylabel="Error per 100 face")
        ax.legend()
        save(fig, FIG / "pde_convergence.png")
    with figure(figsize=(7, 4)) as fig:
        ax = fig.add_subplot(111)
        ax.plot(pv["shift_bp"], pv["bullet"], **BENCHMARK, label="Same bond, no call")
        ax.plot(pv["shift_bp"], pv["callable"], **MODEL, label="Callable (PDE)")
        ax.axhline(100 + bond.accrued(SETTLEMENT), color=COLORS["guide"], lw=0.8, ls=":")
        ax.set(xlabel="Parallel shift of the SOFR zero curve (bp)", ylabel="Dirty price per 100")
        ax.legend()
        save(fig, FIG / "price_vs_shift.png")


if __name__ == "__main__":
    main()
