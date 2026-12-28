"""Part II and III results for FHLB 5 09/28/29 on 2026-11-23.

Outputs (results/): hw_calibration.csv, oas_deep_dive.csv (OAS, Z-spread, option cost), pde_convergence.csv,
oas_sensitivity.csv, price_vs_shift.csv, risk_deep_dive.csv (duration, convexity); figures/: calibration_fit.png,
pde_convergence.png, price_vs_shift.png.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import BootstrapResult
from hwoas.curve.sofr_curve import year
from hwoas.model.calibration import Calibration, calibrate_sigma
from hwoas.model.hull_white import HullWhite
from hwoas.plotting import BENCHMARK, COLORS, MODEL, figure, save
from hwoas.pricing.bonds import SETTLEMENT, CallableBond
from hwoas.pricing.callable_bond import model_dirty_price, solve_oas, solve_z_spread
from hwoas.pricing.pde import Event, Grid, cashflow, solve
from hwoas.pricing.risk import bond_risk, bumped_price
from hwoas.study import FIG, RES, load_study

PRICES = [("hp_mid", "BVAL mid (HP)"), ("srch_mid", "BVAL mid (SRCH)"), ("bid", "BVAL bid"), ("ask", "BVAL ask")]
GRIDS = [(50, 1 / 12), (100, 1 / 24), (200, 1 / 48), (400, 1 / 96), (800, 1 / 192)]     # (m, dt_max in years)


def write(table: pd.DataFrame, name: str, float_format: str) -> pd.DataFrame:
    table.to_csv(RES / f"{name}.csv", index=False, float_format=float_format)
    return table


def show(table: pd.DataFrame) -> None:
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# -- tables ----------------------------------------------------------------------------------------
def calibration_table(cal: Calibration) -> pd.DataFrame:
    """Market and model vols of the co-terminal swaptions."""
    print(f"a = {cal.a:.4f} (RMSE {cal.a_fit.rmse_bp:.2f} bp on {len(cal.a_fit.swaptions)} swaptions), sigma = {1e4 * cal.sigma:.2f} bp "
          f"(RMSE {cal.rmse_bp:.2f} bp, {cal.iterations} Gauss-Newton iterations)")
    return write(pd.DataFrame({
        "swaption": [s.label for s in cal.swaptions], "expiry_years": [s.expiry for s in cal.swaptions],
        "market_normal_vol_bp": 1e4 * cal.market_vols, "model_normal_vol_bp": 1e4 * cal.model_vols,
        "error_bp": 1e4 * (cal.model_vols - cal.market_vols)}), "hw_calibration", "%.3f")


def oas_table(hw: HullWhite, bond: CallableBond, prices: dict[str, float]) -> pd.DataFrame:
    """OAS, Z-spread and option cost at each quoted price."""
    rows = []
    for key, label in PRICES:
        r, z = solve_oas(hw, bond, prices[key]), solve_z_spread(hw, bond, prices[key])
        rows.append({"price_source": label, "clean_price": r.clean_price, "dirty_price": r.callable_price_at_oas,
                     "oas_bp": r.oas_bp, "bullet_dirty_at_oas": r.bullet_price_at_oas, "call_option_value": r.option_value,
                     "z_spread_bp": z, "option_cost_bp": z - r.oas_bp})
    return write(pd.DataFrame(rows), "oas_deep_dive", "%.4f")


def risk_table(hw: HullWhite, bond: CallableBond, spread: float) -> pd.DataFrame:
    """Effective duration and convexity, with and without the call."""
    risks = {"callable": bond_risk(hw, bond, spread), "bullet": bond_risk(hw, bond, spread, callable_=False)}
    return write(pd.DataFrame([{"bond": name, "dirty_price": r.price, "effective_duration": r.duration, "effective_convexity": r.convexity}
                               for name, r in risks.items()]), "risk_deep_dive", "%.4f")


def shift_table(hw: HullWhite, bond: CallableBond, spread: float) -> pd.DataFrame:
    """Price against parallel shifts of the curve, with and without the call."""
    shifts = np.arange(-200, 201, 25)
    return write(pd.DataFrame({
        "shift_bp": shifts, "callable": [bumped_price(hw, bond, spread, bp) for bp in shifts],
        "bullet": [bumped_price(hw, bond, spread, bp, callable_=False) for bp in shifts]}), "price_vs_shift", "%.4f")


def sensitivity_table(cal: Calibration, curve: BootstrapResult, bond: CallableBond, clean: float) -> pd.DataFrame:
    """OAS for other values of a (sigma recalibrated) and of sigma (a fixed)."""
    cases = []
    for a in (cal.a, 0.01, 0.03, 0.05, 0.10):
        c = calibrate_sigma(curve, a, cal.swaptions)
        cases.append(("a estimated" if a == cal.a else f"a = {a}", a, c.sigma, c.rmse_bp))
    cases += [(f"sigma x {k}", cal.a, k * cal.sigma, np.nan) for k in (0.8, 1.2)]
    rows = []
    for case, a, sigma, rmse in cases:
        r = solve_oas(HullWhite(curve, a, sigma), bond, clean)
        rows.append({"case": case, "a": a, "sigma_bp": 1e4 * sigma, "calib_rmse_bp": rmse, "oas_bp": r.oas_bp, "option_value": r.option_value})
    return write(pd.DataFrame(rows), "oas_sensitivity", "%.3f")


def convergence_table(hw: HullWhite, bond: CallableBond, spread: float) -> pd.DataFrame:
    """PDE error of a European option on the coupon bond (closed form) and price changes of the callable bond, by grid."""
    expiry = year(bond.call_dates[0])
    flows = [(year(d), amount) for d, amount in zip(*bond.cashflows()) if year(d) > expiry]
    option = [cashflow(t, c) for t, c in flows] + [Event(expiry, lambda V, x: np.maximum(V - 100.0, 0.0), kink=True)]
    times, amounts = np.array(flows).T
    exact = hw.coupon_bond_option(expiry, times, amounts, 100.0, call=True)
    grids = [Grid(m=m, dt_max=dt) for m, dt in GRIDS]
    t = pd.DataFrame({"m": [g.m for g in grids], "dt_days": [365 * g.dt_max for g in grids],
                      "euro_option_error": [solve(hw, option, grid=g) - exact for g in grids],
                      "callable_price": [model_dirty_price(hw, bond, spread, True, g) for g in grids]})
    t["error_ratio"] = t["euro_option_error"].shift(1) / t["euro_option_error"]
    t["callable_change"] = t["callable_price"].diff()
    t["callable_change_ratio"] = t["callable_change"].shift(1) / t["callable_change"]
    return write(t, "pde_convergence", "%.3e")


# -- figures ---------------------------------------------------------------------------------------
def draw_calibration(cal: Calibration) -> None:
    with figure(figsize=(7, 3.6)) as fig:
        ax = fig.add_subplot(111)
        x = [s.expiry for s in cal.swaptions]
        ax.plot(x, 1e4 * cal.market_vols, "o", color=COLORS["red"], label="Market (VCUB, interpolated)")
        ax.plot(x, 1e4 * cal.model_vols, **MODEL, marker="s", ms=4, label=f"Hull-White, a = {cal.a:.3f}, σ = {1e4 * cal.sigma:.1f} bp")
        ax.set(xlabel="Swaption expiry = call date (years)", ylabel="ATM normal vol (bp)")
        ax.legend(loc="lower left")
        save(fig, FIG / "calibration_fit.png")


def draw_convergence(t: pd.DataFrame) -> None:
    error = t["euro_option_error"].abs()
    with figure(figsize=(6, 4)) as fig:
        ax = fig.add_subplot(111)
        ax.loglog(t["m"], error, **MODEL, marker="o", label="|PDE − closed form|")
        ax.loglog(t["m"], error.iloc[0] * (t["m"].iloc[0] / t["m"]) ** 2, **BENCHMARK, label="slope −2 (second order)")
        ax.set(xlabel="x intervals m (Δt halved with Δx)", ylabel="Error per 100 face")
        ax.legend()
        save(fig, FIG / "pde_convergence.png")


def draw_price_vs_shift(t: pd.DataFrame, bond: CallableBond) -> None:
    with figure(figsize=(7, 4)) as fig:
        ax = fig.add_subplot(111)
        ax.plot(t["shift_bp"], t["bullet"], **BENCHMARK, label="Same bond, no call")
        ax.plot(t["shift_bp"], t["callable"], **MODEL, label="Callable (PDE)")
        ax.axhline(100 + bond.accrued(SETTLEMENT), color=COLORS["guide"], lw=0.8, ls=":")
        ax.set(xlabel="Parallel shift of the SOFR zero curve (bp)", ylabel="Dirty price per 100")
        ax.legend()
        save(fig, FIG / "price_vs_shift.png")


def main() -> None:
    RES.mkdir(exist_ok=True)
    st = load_study()
    cal, bond, hw, mid = st.cal, st.bond, st.model, st.prices["hp_mid"]
    calibration_table(cal)
    show(oas_table(hw, bond, st.prices))
    spread = solve_oas(hw, bond, mid).oas_bp / 1e4
    show(risk_table(hw, bond, spread))
    shifts = shift_table(hw, bond, spread)
    show(sensitivity_table(cal, st.curve, bond, mid))
    convergence = convergence_table(hw, bond, spread)
    print(convergence.to_string(index=False))
    draw_calibration(cal)
    draw_convergence(convergence)
    draw_price_vs_shift(shifts, bond)


if __name__ == "__main__":
    main()
