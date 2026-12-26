"""Investor questions for FHLB 5 09/28/29 and its three peers (data of 2026-11-23, BVAL mid unless stated).

Outputs (results/):
  relative_value.csv      one row per bond: terms, moneyness, spreads (OAS, Z, Treasury), duration, convexity,
                          and how much richer the deep-dive bond is (points per 100) at that bond's OAS
  ranking_robustness.csv  OAS of the four bonds under sigma x 0.8 / 1.2 and issuer call thresholds of 0.25 and
                          0.5 points per 100; at the mid price, and at bid and ask for the threshold cases
  switch_analysis.csv     OAS difference of each peer against the deep-dive bond at tradable sides
  hedge_deep_dive.csv     key-rate durations, SOFR swap hedge notionals, DV01 and vega of the deep-dive bond
  hedged_pnl.csv          profit and loss of the bond, the swaps and both after a parallel shift
  swaption_sigma.csv      sigma that fits each co-terminal swaption on its own

Definitions:
- moneyness = coupon - forward swap rate from the first call date to maturity.
- buy new = peer OAS at its ask - deep-dive OAS at its ask; switch = peer OAS at its ask - deep-dive OAS at its bid.
- Treasury spread = street yield to maturity - par yield interpolated linearly to the maturity (not option-adjusted).
- break-even sigma gap = how far the deep-dive bond's sigma alone must fall for its OAS to equal the peer's.
- key rates: zero-rate bumps at 1, 2 and 3 years, piecewise linear in between and flat outside, summing to a
  parallel shift; central difference of +-10 bp at fixed OAS.
- hedged P&L: instantaneous parallel shift, fixed OAS and sigma, swaps repriced in full, no rebalancing.
- hedge notionals: pay-fixed annual SOFR par swaps of 1, 2 and 3 years that match the three key-rate DV01s.

Usage: python scripts/investor_analysis.py     (about 2 minutes on 4 cores)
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
from hwoas.marketdata.treasury import extract_trade_date, filter_point_in_time, read_raw
from hwoas.model.calibration import calibrate_sigma, coterminal_swaptions
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.linalg import lu_factor, lu_solve
from hwoas.numerics.roots import brent
from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive, load_peers
from hwoas.pricing.callable_bond import market_dirty_price, model_dirty_price, solve_oas, solve_z_spread
from hwoas.pricing.conventions import flows_to, yield_from_price

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
A, END, TRADE = 0.03, date(2029, 9, 28), pd.Timestamp("2026-11-23")
KEYS = (1.0, 2.0, 3.0)
FACE = 10e6                       # hedge figures are quoted for USD 10 million face


class BumpedCurve:
    """Curve with zero rates raised by bp * w(t); w = 1 (key None) or the hat function of one key tenor."""

    def __init__(self, base, bp, key=None):
        self.base, self.d, self.key = base, bp / 1e4, key

    def df(self, t):
        t = np.asarray(t, dtype=float)
        w = 1.0 if self.key is None else np.interp(t, KEYS, [float(k == self.key) for k in KEYS])
        return self.base.df(t) * np.exp(-self.d * w * t)


def setup():
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    main, px = load_deep_dive()
    sigma = calibrate_sigma(curve, A, coterminal_swaptions(main.call_dates, END)).sigma
    bonds = [(main, {"bid": px["bid"], "mid": px["hp_mid"], "ask": px["ask"]})] + load_peers()
    return curve, sigma, bonds


def oas_job(args):
    curve, sigma, bond, clean = args
    return solve_oas(HullWhite(curve, A, sigma), bond, clean).oas_bp


def value_job(args):
    """Terms, spreads and risk of one bond; `ref` = (deep-dive bond, its mid price)."""
    curve, sigma, bond, clean, ref = args
    hw = HullWhite(curve, A, sigma)
    dirty, oas = market_dirty_price(bond, clean), solve_oas(hw, bond, clean).oas_bp
    p = {bp: model_dirty_price(HullWhite(BumpedCurve(curve, bp), A, sigma), bond, oas / 1e4) for bp in (-25, 25)}
    z = solve_z_spread(hw, bond, clean)
    end = bond.coupon_dates[-1]
    y = yield_from_price(*flows_to(bond, end), dirty)
    raw = read_raw(ROOT / "data/raw/treasury/daily-treasury-rates-2026.csv")
    ust = extract_trade_date(filter_point_in_time(raw, TRADE), TRADE)
    y_ust = float(np.interp((end - SETTLEMENT).days / 365.25, ust["tenor_years"], ust["par_yield"]))
    fwd = coterminal_swaptions(bond.call_dates[:1], end)[0].forward_rate(hw)
    main, main_clean = ref
    row = {"bond": bond.name, "maturity": end, "first_call": bond.call_dates[0], "n_calls": len(bond.call_dates),
           "clean_price": clean, "moneyness_bp": 1e4 * (bond.coupon - fwd), "z_spread_bp": z,
           "option_cost_bp": z - oas, "oas_bp": oas, "ytm_pct": 100 * y, "treasury_spread_bp": 1e4 * (y - y_ust),
           "effective_duration": (p[-25] - p[25]) / (2 * dirty * 25e-4),
           "effective_convexity": (p[-25] + p[25] - 2 * dirty) / (dirty * 25e-4 ** 2),
           "deep_dive_richer_by": 0.0, "breakeven_sigma_gap_bp": 0.0}
    if bond.name != main.name:
        target = market_dirty_price(main, main_clean)
        row["deep_dive_richer_by"] = target - model_dirty_price(hw, main, oas / 1e4)
        s = brent(lambda s: model_dirty_price(HullWhite(curve, A, s), main, oas / 1e4) - target,
                  0.5 * sigma, sigma, xtol=1e-9)
        row["breakeven_sigma_gap_bp"] = 1e4 * (sigma - s)
    return row


def hedge(curve, sigma, bond, clean):
    s = solve_oas(HullWhite(curve, A, sigma), bond, clean).oas_bp / 1e4
    dirty = market_dirty_price(bond, clean)

    def price(bp, key, ds=0.0):
        return model_dirty_price(HullWhite(BumpedCurve(curve, bp, key), A, sigma + ds), bond, s)

    dv01 = np.array([(price(-10, k) - price(10, k)) / 20 for k in KEYS])          # points per bp
    M, coupons = np.empty((len(KEYS), len(KEYS))), []
    for j, n in enumerate(KEYS):
        t = np.arange(1, int(n) + 1)
        c = float((1 - curve.df(n)) / curve.df(t).sum())
        coupons.append(c)
        for i, k in enumerate(KEYS):
            leg = lambda bp: 100 * float(c * BumpedCurve(curve, bp, k).df(t).sum() + BumpedCurve(curve, bp, k).df(n))
            M[i, j] = (leg(-10) - leg(10)) / 20
    x = lu_solve(lu_factor(M), dv01)
    rows = [(f"key_rate_duration_{int(k)}y", 1e4 * d / dirty, "years") for k, d in zip(KEYS, dv01)]
    rows += [("effective_duration", 1e4 * dv01.sum() / dirty, "years"),
             ("dv01", dv01.sum() * FACE / 100, "USD per bp, 10mm face")]
    rows += [(f"swap_notional_{int(k)}y", v * FACE / 1e6, "USD mm pay-fixed, 10mm face, key-rate matched") for k, v in zip(KEYS, x)]
    rows += [(f"swap_notional_{int(k)}y_only", dv01.sum() / M[:, j].sum() * FACE / 1e6, "USD mm pay-fixed, 10mm face, DV01 matched")
             for j, k in enumerate(KEYS)]
    rows += [("vega", (price(0, None, 1e-4) - price(0, None, -1e-4)) / 2 * FACE / 100, "USD per +1 bp of sigma, 10mm face")]
    pnl = []
    for bp in (-200, -100, -50, 0, 50, 100, 200):
        b = BumpedCurve(curve, bp)
        bond_pnl = (price(bp, None) - dirty) * FACE / 100
        swap_pnl = sum(v * FACE * (1 - c * b.df(np.arange(1, int(n) + 1)).sum() - b.df(n))
                       for v, c, n in zip(x, coupons, KEYS))
        pnl.append({"shift_bp": bp, "bond_usd": bond_pnl, "swaps_usd": float(swap_pnl), "net_usd": bond_pnl + float(swap_pnl)})
    return pd.DataFrame(rows, columns=["measure", "value", "unit"]), pd.DataFrame(pnl)


def switches(rob, main):
    """Peer minus deep-dive OAS (bp) at the sides an investor would trade, for every case with bid and ask."""
    rows = []
    for case, d in rob.groupby("case", sort=False):
        p = d.pivot(index="bond", columns="price", values="oas_bp")
        if {"bid", "ask"} <= set(p.dropna(axis=1).columns):
            for b in p.index.drop(main):
                rows.append({"case": case, "bond": b, "buy_new_bp": p.ask[b] - p.ask[main],
                             "switch_bp": p.ask[b] - p.bid[main], "mid_bp": p.mid[b] - p.mid[main]})
    return pd.DataFrame(rows)


def main():
    curve, sigma, bonds = setup()
    deep, px = bonds[0]
    cases = [("base", 1.0, 0.0), ("sigma x 0.8", 0.8, 0.0), ("sigma x 1.2", 1.2, 0.0),
             ("threshold 0.25", 1.0, 0.25), ("threshold 0.5", 1.0, 0.5)]
    grid = [(name, k, th, side, b, p[side]) for name, k, th in cases for side in ("bid", "mid", "ask")
            if side == "mid" or k == 1.0 for b, p in bonds]
    with ProcessPoolExecutor() as ex:
        oas = list(ex.map(oas_job, [(curve, k * sigma, replace(b, call_threshold=th), c) for _, k, th, _, b, c in grid]))
        ref = (deep, px["mid"])
        rv = list(ex.map(value_job, [(curve, sigma, b, p["mid"], ref) for b, p in bonds]))
    rob = pd.DataFrame([{"case": g[0], "price": g[3], "bond": g[4].name, "oas_bp": o} for g, o in zip(grid, oas)])
    rob.to_csv(RES / "ranking_robustness.csv", index=False, float_format="%.4f")
    switches(rob, deep.name).to_csv(RES / "switch_analysis.csv", index=False, float_format="%.4f")
    pd.DataFrame(rv).to_csv(RES / "relative_value.csv", index=False, float_format="%.4f")
    table, pnl = hedge(curve, sigma, deep, px["mid"])
    table.to_csv(RES / "hedge_deep_dive.csv", index=False, float_format="%.4f")
    pnl.to_csv(RES / "hedged_pnl.csv", index=False, float_format="%.0f")
    sws = coterminal_swaptions(deep.call_dates, END)
    pd.DataFrame([{"swaption": s.label, "sigma_bp": 1e4 * calibrate_sigma(curve, A, [s]).sigma} for s in sws]).to_csv(
        RES / "swaption_sigma.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
