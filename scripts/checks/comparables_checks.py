"""Checks of the price of FHLB 5 09/28/29 from comparable bonds (BVAL mids; a and sigma of 2026-11-23).

Stages and outputs (results/):
  history       comparables_history.csv      on each of the 16 dates from 10/30 to 11/23/2026 and for both axes: the line, its largest
                                             residual, leave-one-out errors and how rich the target bond is against the line
                comparables_loo_history.csv  leave-one-out price error of every comparable on every date, with half its bid-ask spread
  assumptions   comparables_assumptions.csv  the line on moneyness and the richness on 11/23 under other volatilities, curves and call rules
  subsets       comparables_subsets.csv      target price from every set of 3, 4 and 5 comparables, 11/23

Definitions:
- target = FHLB 5 09/28/29; comparables = the five bonds of scripts/pricing_analysis.py; line = least squares of OAS on the axis.
- richness = market mid - price at the OAS on the line (points per 100); in bp, OAS on the line - OAS of the target.
- curve of an earlier date: the SOFR curve of 11/23 with zero rates moved back by the change of the Treasury par yields since then.
  Swap spreads, a, sigma and the time to maturity are those of 11/23. This error is common to the six bonds.
- prices by quadrature (201 nodes), except the call rules, which use the PDE (scripts/checks/pde_checks.py).
- skew: as in scripts/checks/oas_checks.py, volatility shift proportional to moneyness.

Usage: python scripts/checks/comparables_checks.py [history | assumptions | subsets]     (all: about 5 minutes on 4 cores)
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
from hedge_checks import MovedCurve, N, bval_mids, treasury_history
from oas_checks import SKEWS_BP, moneyness_bp, shifted_curve, three_pm_shift, treasury_curve
from pde_checks import RULES, rule_job

from hwoas.curve.sofr_curve import formal_inputs
from hwoas.marketdata.sofr import BLOOMBERG
from hwoas.model.calibration import calibrate, calibrate_sigma, coterminal_swaptions
from hwoas.model.gaussian import GaussianModel
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.regression import fit_line
from hwoas.pricing.bonds import load_extended_peers
from hwoas.pricing.callable_bond import market_dirty_price
from hwoas.pricing.quadrature import QuadraturePricer, solve_oas_quadrature
from hwoas.pricing.risk import effective_duration
from hwoas.study import AXES, END, RES, TRADE, load_study

TARGET = "FHLB 5 09/28/29"


def six_bonds():
    st = load_study()
    return st.curve, st.cal.a, st.cal.sigma, st.bonds + load_extended_peers()


def analytics(args) -> dict:
    """OAS (bp), moneyness (bp), effective duration and price sensitivity to the OAS of one bond."""
    curve, a, sigma, bond, clean = args
    model = lambda c: QuadraturePricer(GaussianModel(c, a, sigma ** 2), bond, N)
    dirty, pricer = market_dirty_price(bond, clean), model(curve)
    s = solve_oas_quadrature(GaussianModel(curve, a, sigma ** 2), bond, clean, N)[0]
    dn, up = (model(MovedCurve(curve, np.full(7, h))).dirty_price(s / 1e4) for h in (-25.0, 25.0))
    return {"bond": bond.name, "oas_bp": s, "moneyness_bp": moneyness_bp(HullWhite(curve, a, sigma), bond),
            "effective_duration": effective_duration(dn, dirty, up, 25), "pricer": pricer, "dirty": dirty}


def line(table, axis, names, bond):
    """(OAS of `bond` on the line through `names`, largest residual, slope)."""
    b0, b1 = fit_line(table.loc[names, axis], table.loc[names, "oas_bp"])
    return b0 + b1 * table.loc[bond, axis], (table.loc[names, "oas_bp"] - b0 - b1 * table.loc[names, axis]).abs().max(), b1


def richness(table, bond, oas):
    """Market price minus price at `oas`."""
    return table.loc[bond, "dirty"] - table.loc[bond, "pricer"].dirty_price(oas / 1e4)


# -- history -------------------------------------------------------------------------------------
def day_job(args):
    """Fit and leave-one-out errors of one date, both axes."""
    day, curve, a, sigma, bonds, mids = args
    t = pd.DataFrame([analytics((curve, a, sigma, b, mids[b.name])) for b in bonds]).set_index("bond")
    peers, fits, loo = [b.name for b in bonds if b.name != TARGET], [], []
    for axis in AXES:
        oas, res, slope = line(t, axis, peers, TARGET)
        errors = []
        for p in peers:
            s, *_ = line(t, axis, [q for q in peers if q != p], p)
            errors.append(-richness(t, p, s))
            loo.append({"date": day, "axis": axis, "bond": p, "oas_error_bp": s - t.loc[p, "oas_bp"], "price_error": errors[-1]})
        fits.append({"date": day, "axis": axis, "target_oas_bp": t.loc[TARGET, "oas_bp"], "line_oas_bp": oas, "slope": slope,
                     "max_abs_residual_bp": res, "loo_rms_price": np.sqrt(np.mean(np.square(errors))),
                     "loo_max_price": np.abs(errors).max(), "target_richer_by": richness(t, TARGET, oas)})
    return fits, loo


def stage_history():
    curve, a, sigma, bonds = six_bonds()
    mids, ust, bonds = bval_mids(), treasury_history(), [b for b, _ in bonds]
    jobs = [(d.date(), MovedCurve(curve, (ust.loc[d] - ust.loc[TRADE]).to_numpy()), a, sigma, bonds, mids.loc[d]) for d in mids.index]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(day_job, jobs))
    fits, loo = (pd.DataFrame([r for o in out for r in o[i]]) for i in (0, 1))
    h = pd.read_csv(BLOOMBERG / "fhlb_bval_history_2026-10-30_2026-11-23.csv")
    h["half_bid_ask"] = (h["bval_ask"] - h["bval_bid"]) / 2
    loo["date"] = loo["date"].astype(str)
    loo = loo.merge(h[["date", "name", "half_bid_ask"]].rename(columns={"name": "bond"}), on=["date", "bond"])
    fits.to_csv(RES / "comparables_history.csv", index=False, float_format="%.4f")
    loo.to_csv(RES / "comparables_loo_history.csv", index=False, float_format="%.4f")
    print(fits.round(3).to_string(index=False))
    inside = loo["price_error"].abs() <= loo["half_bid_ask"]
    print(inside.groupby(loo["axis"]).agg(["sum", "count"]), "\n")


# -- assumptions ---------------------------------------------------------------------------------
def table_of(ex, bonds, cases):
    """{case: table} with one parameter set (curve, a, sigma) per bond."""
    jobs = [(c, a, s, b, p["mid"]) for _, sets in cases for (b, p), (c, a, s) in zip(bonds, sets)]
    r = iter(list(ex.map(plain_job, jobs)))
    return {label: pd.DataFrame([next(r) for _ in bonds]).set_index("bond") for label, _ in cases}


def plain_job(args):
    curve, a, sigma, bond, clean = args
    s = solve_oas_quadrature(GaussianModel(curve, a, sigma ** 2), bond, clean, N)[0]
    return {"bond": bond.name, "oas_bp": s, "moneyness_bp": moneyness_bp(HullWhite(curve, a, sigma), bond),
            "pricer": QuadraturePricer(GaussianModel(curve, a, sigma ** 2), bond, N), "dirty": market_dirty_price(bond, clean)}


def stage_assumptions():
    curve, a, sigma, bonds = six_bonds()
    names = [b.name for b, _ in bonds]
    peers = names[1:]
    sws, ci = coterminal_swaptions(bonds[0][0].call_dates, END), formal_inputs()
    pm, tsy = shifted_curve(ci, three_pm_shift()), treasury_curve()
    same = lambda c, a_, s: [(c, a_, s)] * len(bonds)
    cal = lambda c: (c, *(lambda k: (k.a, k.sigma))(calibrate(c, bonds[0][0].call_dates, END)))
    money = [moneyness_bp(HullWhite(curve, a, sigma), b) for b, _ in bonds]
    shifted = lambda v: calibrate_sigma(curve, a, [replace(w, market_vol=w.market_vol + v / 1e4) for w in sws]).sigma
    skew = lambda v: [(curve, a, shifted(v * m / money[0])) for m in money]
    cases = [("production", same(curve, a, sigma))]
    cases += [(f"sigma x {k:g}", same(curve, a, k * sigma)) for k in (0.8, 1.2)]
    cases += [(f"a = {x:.2f}, sigma recalibrated", same(curve, x, calibrate_sigma(curve, x, sws).sigma)) for x in (0.03, 0.10)]
    cases += [(f"skew {v:+.1f} bp", skew(v)) for v in SKEWS_BP]
    cases += [("3PM curve (OAS1)", same(*cal(pm))), ("Treasury curve", same(*cal(tsy)))]
    rows = []
    with ProcessPoolExecutor() as ex:
        tables = table_of(ex, bonds, cases)
        base = tables["production"]
        rules = list(ex.map(rule_job, [(curve, a, sigma, b, p["mid"], base.loc[b.name, "oas_bp"]) for b, p in bonds]))
    for label, t in tables.items():
        s, res, slope = line(t, "moneyness_bp", peers, names[0])
        rows.append({"case": label, **t["oas_bp"], "line_oas_bp": s, "slope": slope, "max_abs_residual_bp": res,
                     "target_richer_by_bp": s - t.loc[names[0], "oas_bp"], "target_richer_by": richness(t, names[0], s)})
    for j, (r, v) in enumerate(k for k in RULES if k[0] != "base"):
        t = base[["moneyness_bp"]].assign(oas_bp=[x[j] for x in rules])
        s, res, slope = line(t, "moneyness_bp", peers, names[0])
        rows.append({"case": f"call rule: {r} {v:g}", **t["oas_bp"], "line_oas_bp": s, "slope": slope, "max_abs_residual_bp": res,
                     "target_richer_by_bp": s - t.loc[names[0], "oas_bp"]})
    out = pd.DataFrame(rows)
    out["order"] = [" < ".join(n.split()[1] + "/" + n.split()[2][:2] for n in r.sort_values().index) for _, r in out[names].astype(float).iterrows()]
    out.to_csv(RES / "comparables_assumptions.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string(index=False), "\n")


# -- subsets -------------------------------------------------------------------------------------
def stage_subsets():
    curve, a, sigma, bonds = six_bonds()
    t = pd.DataFrame([plain_job((curve, a, sigma, b, p["mid"])) for b, p in bonds]).set_index("bond")
    accrued, rows = market_dirty_price(bonds[0][0], 0.0), []
    for k in (3, 4, 5):
        for names in combinations(t.index[1:], k):
            s, *_ = line(t, "moneyness_bp", list(names), TARGET)
            m = t.loc[list(names), "moneyness_bp"]
            rows.append({"n": k, "bonds": "; ".join(names), "target_inside_range": bool(m.min() <= t.loc[TARGET, "moneyness_bp"] <= m.max()),
                         "line_oas_bp": s, "clean_price": t.loc[TARGET, "pricer"].dirty_price(s / 1e4) - accrued})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "comparables_subsets.csv", index=False, float_format="%.4f")
    print(out.groupby(["n", "target_inside_range"])["clean_price"].agg(["count", "min", "max"]).round(4), "\n")


STAGES = {"history": stage_history, "assumptions": stage_assumptions, "subsets": stage_subsets}

if __name__ == "__main__":
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] not in STAGES):
        sys.exit(__doc__)
    for name in sys.argv[1:] or STAGES:
        STAGES[name]()
