"""Checks of the PDE pricing and of the call assumptions (data of 2026-11-23, BVAL mid).

Stages and outputs (results/):
  numerics    pde_boundary.csv            OAS with V_xx = 0 and with closed-form values at the edges, for edges at 1.5 to
                                          6 standard deviations and the production step sizes
              pde_jump_nodes.csv          OAS with and without a time node on every jump of f(0,t)
              pde_kink_repairs.csv        cell averaging and Rannacher steps switched on and off separately: production OAS,
                                          and errors under refinement of a European option on the bond (first call date,
                                          strike 100, against Jamshidian) and of the callable bond at a spread of 20 bp
              pde_method_comparison.csv   error and run time of one OAS by PDE and by quadrature; the reference is the
                                          extrapolated PDE value of quadrature_check.csv
  notice      notice_calibration.csv      sigma and OAS when the co-terminal swaptions expire on the notice date
  behaviour   call_behaviour.csv          OAS of the four bonds when the issuer does not follow the optimal rule

Definitions:
- closed-form edges: at the high edge the bond is never called; at the low edge it is called at the next decision.
- notice calibration: the swap still starts on the call date (`swap from call date`), or starts on the notice date too.
- call rules, all applied on the notice dates; investors always receive the contractual redemption:
    probability p     where calling is optimal the issuer calls with probability p, independently at each date
    cost k            the issuer pays k per 100 extra when it calls and follows the rule that is optimal with that cost
    swap c            the issuer calls when the holder of the matching cancellable swap would cancel: the optimal rule
                      for a bond with coupon (coupon - c) discounted at SOFR, c = spread of the floating leg in bp
  `cost` uses the OAS of the base case to find the rule.

Usage: python scripts/pde_checks.py [numerics | notice | behaviour]     (all stages: about 4 minutes on 4 cores)
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs, year
from hwoas.marketdata.vols import atm_normal_vol
from hwoas.model.calibration import calibrate, calibrate_sigma, coterminal_swaptions
from hwoas.model.gaussian import GaussianModel
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.roots import brent
from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive, load_peers
from hwoas.pricing.callable_bond import bond_events, market_dirty_price, solve_oas
from hwoas.pricing.pde import Event, Grid, cashflow, solve
from hwoas.pricing.quadrature import solve_oas_quadrature

RES = Path(__file__).resolve().parents[1] / "results"
END = date(2029, 9, 28)
RULES = [("base", 0.0), ("probability", 0.9), ("probability", 0.75), ("probability", 0.5),
         ("cost", 0.1), ("cost", 0.25), ("cost", 0.375), ("swap", 0.0), ("swap", 20.0), ("swap", 50.0)]


def setup():
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    bond, px = load_deep_dive()
    return curve, bond, px["hp_mid"], calibrate(curve, bond.call_dates, END)


def oas_bp(model, bond, clean, price0) -> float:
    """OAS in bp; price0(s) is the value at t = 0 for a spread s."""
    target = market_dirty_price(bond, clean) * float(model.P0(year(SETTLEMENT)))
    return 1e4 * brent(lambda s: price0(s) - target, -0.02, 0.05, xtol=1e-12)


# -- numerics ----------------------------------------------------------------------------------
def closed_form_edges(model, bond, spread):
    """edges(t, x) for `pde.solve`: [value if called at the next decision after t, value if never called]."""
    dates, amounts = bond.cashflows()
    cf = dict(zip(dates, amounts))
    flows = [(year(d), a) for d, a in cf.items()]
    calls = [(year(bond.notice_date(d)), year(d), bond.call_price + (cf[d] if d in cf else bond.accrued(d)))
             for d in bond.call_dates]

    def edges(t, x):
        D = lambda T, z: float(model.zcb(t, T, z)) * np.exp(-spread * (T - t))
        later = [(T, a) for T, a in flows if T > t + 1e-12]
        never = lambda z: sum(a * D(T, z) for T, a in later)
        ahead = [c for c in calls if c[0] > t + 1e-12]
        if not ahead:
            return np.array([never(x[0]), never(x[1])])
        _, tc, K = ahead[0]
        return np.array([sum(a * D(T, x[0]) for T, a in later if T < tc - 1e-12) + K * D(tc, x[0]), never(x[1])])

    return edges


def boundary_table(model, bond, clean, n_sds=(1.5, 2.0, 3.0, 4.5, 6.0), m6=400, dt=1 / 365):
    rows = []
    for n in n_sds:
        g = Grid(m=2 * round(m6 * n / 12), dt_max=dt, n_sd=n)
        rows.append({"n_sd": n, "m": g.m,
                     "oas_linear_bp": oas_bp(model, bond, clean, lambda s: solve(model, bond_events(model, bond, s), s, g)),
                     "oas_closed_form_bp": oas_bp(model, bond, clean, lambda s: solve(
                         model, bond_events(model, bond, s), s, g, closed_form_edges(model, bond, s)))})
    return pd.DataFrame(rows)


def repair_table(model, bond, clean, ms=(50, 100, 200, 400, 800)):
    t_exp = year(bond.call_dates[0])
    flows = [(year(d), a) for d, a in zip(*bond.cashflows()) if year(d) > t_exp]
    t, c = np.array(flows).T
    exact = model.coupon_bond_option(t_exp, t, c, 100.0, call=True)
    option = [cashflow(T, a) for T, a in flows] + [Event(t_exp, lambda V, x: np.maximum(V - 100.0, 0.0), kink=True)]
    rows = []
    for smooth in (False, True):
        for rannacher in (False, True):
            flags = {"smooth": smooth, "rannacher": rannacher}
            oas = oas_bp(model, bond, clean, lambda s: solve(model, bond_events(model, bond, s), s, Grid(**flags)))
            previous = np.nan
            for m in ms:
                g = Grid(m=m, dt_max=50 / m / 12, **flags)
                value = solve(model, bond_events(model, bond, 0.002), 0.002, g)
                rows.append({"cell_averaging": smooth, "rannacher": rannacher, "production_oas_bp": oas, "m": m,
                             "option_error": solve(model, option, grid=g) - exact, "callable_change": value - previous})
                previous = value
    return pd.DataFrame(rows)


def jump_times(curve, end: float) -> list[float]:
    """Knots before `end` at which f(0,t) jumps."""
    h = 1e-7
    return [float(t) for t in curve.knots if h < t < end and abs(curve.forward(t + h) - curve.forward(t - h)) > 1e-6]


def jump_table(curve, model, bond, clean, ms=(100, 200, 400)):
    nodes = [Event(t, lambda V, x: V) for t in jump_times(curve, year(bond.coupon_dates[-1]))]
    rows = []
    for m in ms:
        g = Grid(m=m, dt_max=400 / m / 365)
        a, b = (oas_bp(model, bond, clean, lambda s: solve(model, bond_events(model, bond, s) + e, s, g)) for e in ([], nodes))
        rows.append({"m": m, "dt_days": 400 / m, "n_jumps": len(nodes), "oas_bp": a, "oas_jump_nodes_bp": b, "change_bp": b - a})
    return pd.DataFrame(rows)


def stage_numerics():
    curve, bond, clean, cal = setup()
    hw = HullWhite(curve, cal.a, cal.sigma)
    boundary_table(hw, bond, clean).to_csv(RES / "pde_boundary.csv", index=False, float_format="%.8f")
    jump_table(curve, hw, bond, clean).to_csv(RES / "pde_jump_nodes.csv", index=False, float_format="%.8f")
    repair_table(hw, bond, clean).to_csv(RES / "pde_kink_repairs.csv", index=False, float_format="%.6e")
    check = pd.read_csv(RES / "quadrature_check.csv")
    ref = float(check.loc[check["method"] == "PDE, extrapolated", "oas_bp"].iloc[0])
    gm = GaussianModel(curve, cal.a, cal.sigma ** 2)
    runs = [("PDE", m, lambda m=m: solve_oas(hw, bond, clean, Grid(m=m, dt_max=400 / m / 365)).oas_bp) for m in (200, 400, 800)]
    runs += [("quadrature", n, lambda n=n: solve_oas_quadrature(gm, bond, clean, n)[0]) for n in (101, 201, 401)]
    rows = []
    for method, size, f in runs:
        t0 = time.perf_counter()
        v = f()
        rows.append({"method": method, "grid": size, "oas_bp": v, "error_bp": v - ref, "seconds": round(time.perf_counter() - t0, 2)})
    pd.DataFrame(rows).to_csv(RES / "pde_method_comparison.csv", index=False, float_format="%.6f")
    for f in ("pde_boundary", "pde_jump_nodes", "pde_kink_repairs", "pde_method_comparison"):
        print(pd.read_csv(RES / f"{f}.csv").to_string(index=False), end="\n\n")


# -- notice date in the calibration ------------------------------------------------------------
def forward_start_normal_vol(model, t_exp: float, t_start: float, pay_times, taus, n: int = 4001) -> float:
    """Model normal vol of an ATM swaption that expires at t_exp on a swap that starts at t_start >= t_exp.
    Payoff integrated over x at t_exp (normal under the t_exp-forward measure) by the trapezoidal rule."""
    A = float(taus @ model.P0(pay_times))
    K = float(model.P0(t_start) - model.P0(pay_times[-1])) / A
    z = np.linspace(-8.0, 8.0, n)
    x = z * np.sqrt(model.y(t_exp))
    swap = model.zcb(t_exp, t_start, x) - model.zcb(t_exp, pay_times[-1], x)
    swap = swap - K * sum(tau * model.zcb(t_exp, T, x) for tau, T in zip(taus, pay_times))
    price = float(model.P0(t_exp)) * np.sum(np.maximum(swap, 0.0) * np.exp(-0.5 * z * z)) * (z[1] - z[0]) / np.sqrt(2 * np.pi)
    return price / (A * np.sqrt(t_exp / (2 * np.pi)))


def calibrate_sigma_notice(curve, a: float, bond, end: date, tol: float = 1e-9) -> tuple[float, float]:
    """(sigma, RMSE in bp): 8 co-terminal swaptions that expire on the notice dates, swaps from the call dates."""
    t_exp = [year(bond.notice_date(d)) for d in bond.call_dates]
    sw = coterminal_swaptions(bond.call_dates, end)
    market = np.array([atm_normal_vol(t, (end - d).days / 365.0) for t, d in zip(t_exp, bond.call_dates)])

    def resid(s):
        m = HullWhite(curve, a, s)
        return np.array([forward_start_normal_vol(m, t, w.expiry, w.pay_times, w.taus) for t, w in zip(t_exp, sw)]) - market

    s = 0.01
    for _ in range(30):
        r, h = resid(s), 1e-6 * s
        J = (resid(s + h) - resid(s - h)) / (2 * h)
        step = -(J @ r) / (J @ J)
        s += step
        if abs(step) <= tol * s:
            return s, 1e4 * float(np.sqrt(np.mean(resid(s) ** 2)))
    raise RuntimeError("sigma calibration did not converge")


def stage_notice():
    curve, bond, clean, cal = setup()
    both = calibrate_sigma(curve, cal.a, coterminal_swaptions([bond.notice_date(d) for d in bond.call_dates], END))
    cases = [("call date (production)", cal.sigma, cal.rmse_bp),
             ("notice date, swap from call date", *calibrate_sigma_notice(curve, cal.a, bond, END)),
             ("notice date, swap from notice date", both.sigma, both.rmse_bp)]
    out = pd.DataFrame([{"expiry": n, "sigma_bp": 1e4 * s, "rmse_bp": r, "oas_bp": solve_oas(HullWhite(curve, cal.a, s), bond, clean).oas_bp}
                        for n, s, r in cases])
    out["change_bp"] = out["oas_bp"] - out["oas_bp"].iloc[0]
    out.to_csv(RES / "notice_calibration.csv", index=False, float_format="%.4f")
    print(out.round(4).to_string(index=False), end="\n\n")


# -- issuer behaviour ---------------------------------------------------------------------------
def critical_x(model, bond, spread, grid=Grid()) -> dict[float, float]:
    """x below which calling is optimal, by decision time (linear interpolation between grid nodes)."""
    out = {}

    def record(e):
        def apply(V, x):
            d = V - e.called(x)
            i = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0))
            if not len(i):
                raise ValueError("no critical rate on the grid")
            i = i[-1]
            out[e.t] = float(x[i] + (x[i + 1] - x[i]) * d[i] / (d[i] - d[i + 1]))
            return np.minimum(V, e.called(x))
        return replace(e, apply=apply)

    solve(model, [record(e) if e.called else e for e in bond_events(model, bond, spread)], spread, grid)
    return out


def rule_oas(model, bond, clean, rule: str, v: float, base_oas_bp: float | None = None, grid=Grid()) -> float:
    """OAS in bp under one of the call rules in the module docstring."""
    if rule == "base":
        decide = lambda e: e.apply
    elif rule == "probability":
        decide = lambda e: lambda V, x: np.where(V > e.called(x), v * e.called(x) + (1 - v) * V, V)
    else:
        if rule == "cost":
            x_star = critical_x(model, replace(bond, call_price=bond.call_price + v), base_oas_bp / 1e4, grid)
        elif rule == "swap":
            x_star = critical_x(model, replace(bond, coupon=bond.coupon - v / 1e4), 0.0, grid)
        else:
            raise ValueError(rule)
        decide = lambda e: lambda V, x: np.where(x < x_star[e.t], e.called(x), V)
    return oas_bp(model, bond, clean, lambda s: solve(
        model, [replace(e, apply=decide(e)) if e.called else e for e in bond_events(model, bond, s)], s, grid))


def rule_job(args):
    curve, a, sigma, bond, clean, base = args
    model = HullWhite(curve, a, sigma)
    return [rule_oas(model, bond, clean, r, v, base) for r, v in RULES if r != "base"]


def stage_behaviour():
    curve, bond, clean, cal = setup()
    bonds = [(bond, clean)] + [(b, p["mid"]) for b, p in load_peers()]
    hw = HullWhite(curve, cal.a, cal.sigma)
    base = [solve_oas(hw, b, c).oas_bp for b, c in bonds]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(rule_job, [(curve, cal.a, cal.sigma, b, c, o) for (b, c), o in zip(bonds, base)]))
    rows = [{"rule": r, "value": v, "bond": b.name, "oas_bp": o, "change_bp": o - o0}
            for (b, _), o0, oas in zip(bonds, base, res) for (r, v), o in zip(RULES, [o0] + oas)]
    out = pd.DataFrame(rows)
    out.to_csv(RES / "call_behaviour.csv", index=False, float_format="%.4f")
    print(out.pivot(index=["rule", "value"], columns="bond", values="oas_bp").round(2).to_string())


STAGES = {"numerics": stage_numerics, "notice": stage_notice, "behaviour": stage_behaviour}

if __name__ == "__main__":
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] not in STAGES):
        sys.exit(__doc__)
    for name in sys.argv[1:] or STAGES:
        STAGES[name]()
