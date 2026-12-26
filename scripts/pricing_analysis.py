"""Price FHLB 5 09/28/29 from comparable bonds (data of 2026-11-23, BVAL mid unless stated).

Steps: OAS of five FHLB callables from their BVAL mid prices -> least-squares line of OAS on moneyness ->
OAS of the target bond on that line -> PDE -> clean price. The target bond's own price is not an input.

Outputs (results/):
  pricing_comparables.csv    target and comparables: prices, moneyness, duration, OAS, and the target's
                             clean price at that bond's OAS
  pricing_estimates.csv      target OAS and clean price by method, for sigma x 1, 0.8 and 1.2
  pricing_leave_one_out.csv  each comparable priced from a line through the other four
  pricing_challenges.csv     two hypothetical client quotes: implied OAS, and the rate or sigma move that
                             would explain the quote on its own
  pricing_price_gap.csv      daily mid price of the target minus that of the closest comparable

Definitions:
- moneyness = coupon - forward swap rate from the first call date to maturity.
- closest comparable = FHLB 5 06/29/29 (same coupon and moneyness).
- average gap = mean daily price gap to the closest comparable, 2026-11-02 to 2026-11-20.
- rate move = parallel rise of the zero curve; sigma move = rise of the Hull-White sigma; each alone, with
  the OAS held at its value at the BVAL mid.

Usage: python scripts/pricing_analysis.py     (about 2 minutes on 4 cores)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

from hwoas.marketdata.sofr import BLOOMBERG
from hwoas.model.calibration import coterminal_swaptions
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.regression import fit_line
from hwoas.numerics.roots import brent
from hwoas.pricing.bonds import SETTLEMENT, CallableBond, semiannual_dates
from hwoas.pricing.callable_bond import market_dirty_price, model_dirty_price, solve_oas
from investor_analysis import RES, BumpedCurve, setup

CLOSEST = "FHLB 5 06/29/29"
GAP_START, GAP_END = "2026-11-02", "2026-11-20"
QUOTES = (99.25, 99.00)           # hypothetical client quotes, not market data
AXES = ("moneyness_bp", "effective_duration")
SIGMA_CASES = (1.0, 0.8, 1.2)


def load_extended_peers():
    """The two FHLB callables maturing 4 to 6 months before the target, with BVAL bid, mid and ask."""
    d = date.fromisoformat
    out = []
    for _, r in pd.read_csv(BLOOMBERG / "fhlb_peers_extended_2026-11-23.csv", dtype=str).iterrows():
        bond = CallableBond(name=r["name"], coupon=float(r["coupon_pct"]) / 100,
                            coupon_dates=semiannual_dates(d(r["first_coupon_date"]), d(r["maturity"])),
                            accrual_start=d(r["interest_accrual_date"]),
                            call_dates=[d(x) for x in r["call_dates"].split(";")],
                            notice_days=int(r["call_notice_business_days"]))
        bid, ask = float(r["bval_bid_2026-11-23"]), float(r["bval_ask_2026-11-23"])
        out.append((bond, {"bid": bid, "ask": ask, "mid": (bid + ask) / 2}))
    return out


def price_gap():
    """Daily BVAL mid of the target, the closest comparable and their difference."""
    h = pd.read_csv(BLOOMBERG / "fhlb_bval_history_2026-10-30_2026-11-23.csv")
    h["mid"] = (h["bval_bid"] + h["bval_ask"]) / 2
    p = h.pivot(index="date", columns="name", values="mid")
    return pd.DataFrame({"target_mid": p["FHLB 5 09/28/29"], "closest_mid": p[CLOSEST],
                         "gap": p["FHLB 5 09/28/29"] - p[CLOSEST]}).reset_index()


def clean_price(curve, a, sigma, bond, oas_bp):
    return model_dirty_price(HullWhite(curve, a, sigma), bond, oas_bp / 1e4) - bond.accrued(SETTLEMENT)


def bond_job(args):
    """OAS, effective duration (+-25 bp at fixed OAS) and moneyness of one bond."""
    curve, a, sigma, bond, clean = args
    hw = HullWhite(curve, a, sigma)
    oas = solve_oas(hw, bond, clean).oas_bp
    dn, up = (model_dirty_price(HullWhite(BumpedCurve(curve, bp), a, sigma), bond, oas / 1e4) for bp in (-25, 25))
    fwd = coterminal_swaptions(bond.call_dates[:1], bond.coupon_dates[-1])[0].forward_rate(hw)
    return {"moneyness_bp": 1e4 * (bond.coupon - fwd), "oas_bp": oas,
            "effective_duration": (dn - up) / (2 * market_dirty_price(bond, clean) * 25e-4)}


def line_estimate(table, axis, target, use):
    """Line of OAS on `axis` through the bonds `use`; returns (intercept, slope, OAS of `target` on the line)."""
    b0, b1 = fit_line(table.loc[use, axis], table.loc[use, "oas_bp"])
    return b0, b1, b0 + b1 * table.loc[target, axis]


def estimates(curve, a, sigma, case, bonds, table, average_gap):
    """Target OAS and clean price from the two lines, the closest comparable and the average price gap."""
    target, names = bonds[0][0], [b.name for b, _ in bonds]
    rows = []
    for axis in AXES:
        b0, b1, oas = line_estimate(table, axis, names[0], names[1:])
        res = table.loc[names[1:], "oas_bp"] - b0 - b1 * table.loc[names[1:], axis]
        rows.append({"case": case, "method": f"line on {axis}", "slope": b1, "intercept_bp": b0,
                     "max_abs_residual_bp": res.abs().max(), "oas_bp": oas,
                     "clean_price": clean_price(curve, a, sigma, target, oas)})
    oas = table.loc[CLOSEST, "oas_bp"]
    rows.append({"case": case, "method": "closest comparable", "oas_bp": oas,
                 "clean_price": clean_price(curve, a, sigma, target, oas)})
    if average_gap is not None:
        p = dict((b.name, px["mid"]) for b, px in bonds)[CLOSEST] + average_gap
        rows.append({"case": case, "method": "average price gap", "clean_price": p,
                     "oas_bp": solve_oas(HullWhite(curve, a, sigma), target, p).oas_bp})
    return rows


def leave_one_out(curve, a, sigma, bonds, table):
    names = [b.name for b, _ in bonds]
    rows = []
    for axis in AXES:
        for bond, px in bonds[1:]:
            rest = [n for n in names[1:] if n != bond.name]
            oas = line_estimate(table, axis, bond.name, rest)[2]
            t = line_estimate(table, axis, names[0], rest)[2]
            rows.append({"axis": axis, "left_out": bond.name, "oas_error_bp": oas - table.loc[bond.name, "oas_bp"],
                         "price_error": clean_price(curve, a, sigma, bond, oas) - px["mid"],
                         "half_bid_ask": (px["ask"] - px["bid"]) / 2,
                         "target_price_without_it": clean_price(curve, a, sigma, bonds[0][0], t)})
    return pd.DataFrame(rows)


def challenge(args):
    """What a quoted clean price implies for the target bond."""
    curve, a, sigma, bond, quote, base_oas, base_price, fitted_oas, peers = args
    s, target = base_oas / 1e4, market_dirty_price(bond, quote)
    oas = solve_oas(HullWhite(curve, a, sigma), bond, quote).oas_bp
    rate = brent(lambda bp: model_dirty_price(HullWhite(BumpedCurve(curve, bp), a, sigma), bond, s) - target,
                 0.0, 100.0, xtol=1e-6)
    vol = brent(lambda v: model_dirty_price(HullWhite(curve, a, v), bond, s) - target, sigma, 2 * sigma, xtol=1e-10)
    return {"quote": quote, "vs_bval_mid": quote - base_price, "implied_oas_bp": oas, "fitted_oas_bp": fitted_oas,
            "peer_oas_min_bp": min(peers), "peer_oas_max_bp": max(peers), "rate_move_bp": rate,
            "sigma_move_bp": 1e4 * (vol - sigma)}


def main():
    curve, a, sigma, bonds = setup()
    bonds += load_extended_peers()
    names = [b.name for b, _ in bonds]
    gap = price_gap()
    avg = gap.loc[gap["date"].between(GAP_START, GAP_END), "gap"].mean()
    est = []
    with ProcessPoolExecutor() as ex:
        for k in SIGMA_CASES:
            t = pd.DataFrame(list(ex.map(bond_job, [(curve, a, k * sigma, b, p["mid"]) for b, p in bonds])), index=names)
            est += estimates(curve, a, k * sigma, f"sigma x {k:g}", bonds, t, avg if k == 1 else None)
            if k == 1:
                base = t
        fitted = est[0]["oas_bp"]
        ch = list(ex.map(challenge, [(curve, a, sigma, bonds[0][0], q, base["oas_bp"].iloc[0], bonds[0][1]["mid"], fitted,
                                      list(base["oas_bp"].iloc[1:])) for q in QUOTES]))
    comp = pd.DataFrame([{"bond": b.name, "role": "comparable" if i else "target", "maturity": b.coupon_dates[-1],
                          "first_call": b.call_dates[0], "bid": p["bid"], "mid": p["mid"], "ask": p["ask"]}
                         for i, (b, p) in enumerate(bonds)]).join(base.reset_index(drop=True))
    comp["target_price_at_this_oas"] = [clean_price(curve, a, sigma, bonds[0][0], o) for o in comp["oas_bp"]]
    for name, df in (("comparables", comp), ("estimates", pd.DataFrame(est)),
                     ("leave_one_out", leave_one_out(curve, a, sigma, bonds, base)),
                     ("challenges", pd.DataFrame(ch)), ("price_gap", gap)):
        df.to_csv(RES / f"pricing_{name}.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
