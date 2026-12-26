"""Compare ways to build the short end of the SOFR curve (data of 2026-11-23).

Outputs (results/):
  short_end_comparison.csv   forward rate on each FOMC segment, sigma, Z-spread and OAS of FHLB 5 09/28/29
                             (BVAL mid, a = 0.03, sigma recalibrated) for each curve
  short_end_held_out.csv     every OIS quote up to 1Y: used or held out, and its repricing error on the formal
                             curve and on the futures curve
  short_end_futures.csv      SR3 rates at the settlement and bid prices against the formal curve
  short_end_selection.csv    noise amplification of the choice of 8 OIS quotes

Definitions:
- error = model par rate - mid quote.
- curve-implied futures rate = simple forward over the reference quarter + Bloomberg's convexity adjustment
  (none available for Sep27: forward only).
- noise amplification = max over the 8 FOMC segments of sum_i |d forward / d quote_i|: the largest forward
  error, in bp, if each quote is wrong by up to 1 bp.

Usage: python scripts/compare_short_end.py     (about 1 minute)
"""

from __future__ import annotations

from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import (FOMC_UNTIL, SHORT_OIS, formal_inputs, futures, futures_inputs,
                                    replication_inputs, swaps, year)
from hwoas.marketdata import sofr as md
from hwoas.model.calibration import calibrate_sigma, coterminal_swaptions
from hwoas.model.hull_white import HullWhite
from hwoas.pricing.bonds import load_deep_dive
from hwoas.pricing.callable_bond import solve_oas, solve_z_spread

RES = Path(__file__).resolve().parents[1] / "results"
A, END = 0.03, date(2029, 9, 28)
LAST_IN_SEGMENT = ("2W", "2M", "3M", "5M", "6M", "8M", "9M", "1Y")
NEAREST_FOMC = ("2W", "2M", "4M", "5M", "7M", "8M", "10M", "1Y")


def build(ci, cutoff_label=None):
    cutoff = ci.knots[ci.knot_labels.index(cutoff_label)] if cutoff_label else ci.cutoff
    return bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=cutoff)


def value(curve, bond, clean):
    sigma = calibrate_sigma(curve, A, coterminal_swaptions(bond.call_dates, END)).sigma
    hw = HullWhite(curve, A, sigma)
    return {"sigma_bp": 1e4 * sigma, "z_spread_bp": solve_z_spread(hw, bond, clean),
            "oas_bp": solve_oas(hw, bond, clean).oas_bp}


def error_bp(curve, swap):
    return 1e4 * float(swap.rate(curve.df(swap.times)) - swap.quote)


def amplification(rows, knots):
    """Noise amplification for the 8 x 8 short-end block of the Jacobian."""
    forward = np.diff(np.vstack([np.zeros(8), np.linalg.inv(rows)]), axis=0) / np.diff(np.r_[0.0, knots])[:, None]
    return np.abs(forward).sum(axis=1).max()


def selection(curve, short):
    knots = curve.knots[:8]
    rows = {s.label: ((s.rate_grad(p := curve.df(s.times)) * -p) @ curve.curve.tr_weights(s.times))[:8] for s in short}
    amp = {}
    for u in combinations(rows, 8):
        J = np.array([rows[k] for k in u])
        if np.linalg.cond(J) < 1e6:          # solvable: the quotes pin down all 8 segments
            amp[u] = amplification(J, knots)
    out = [("used", SHORT_OIS), ("last quote ending in each segment", LAST_IN_SEGMENT),
           ("quote ending nearest each FOMC day", NEAREST_FOMC)]
    table = [{"choice": n, "quotes": " ".join(u), "noise_amplification": amp[u]} for n, u in out]
    table.append({"choice": f"minimum over {len(amp)} solvable choices", "quotes": "",
                  "noise_amplification": min(amp.values())})
    return pd.DataFrame(table)


def main():
    bond, px = load_deep_dive()
    formal, fut = build(formal_inputs()), build(futures_inputs())
    curves = {
        "formal: 8 OIS, FOMC knots": formal,
        "futures at settlement, FOMC knots": fut,
        "futures at bid, FOMC knots": build(futures_inputs("bid_price")),
        "Bloomberg S490 default (OIS only)": build(replication_inputs("ois")),
        "Bloomberg S490 futures + OIS": build(replication_inputs("futures_ois")),
        "formal, other 8 OIS (last in segment)": build(formal_inputs(LAST_IN_SEGMENT)),
        "formal, spline from 18M": build(formal_inputs(), "18M"),
        "formal, spline from 2Y": build(formal_inputs(), "2Y"),
        "formal, spline from 5Y": build(formal_inputs(), "5Y"),
    }
    ci = formal_inputs()
    edges = np.r_[0.0, ci.knots[:9]]                       # 8 FOMC segments, then to the 18M knot
    names = ["11/23/26"] + [f"{d:%m/%d/%y}" for d in ci.knot_dates[:8]]
    rows = []
    for name, c in curves.items():
        f = 100 * np.diff(np.r_[0.0, c.curve.tr(edges[1:])]) / np.diff(edges)     # average forward on the segment
        rows.append({"curve": name, **{f"fwd_from_{n}": v for n, v in zip(names, f)}, **value(c, bond, px["hp_mid"])})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RES / "short_end_comparison.csv", index=False, float_format="%.4f")

    short = [s for s in swaps("ois") if s.end_date <= FOMC_UNTIL]
    quotes = md.read_members("ois")
    half = (1e4 * (quotes["ask"] - quotes["bid"]) / 2)[quotes["kind"] == "swap"].tolist()
    held = pd.DataFrame([{"quote": s.label, "accrual_end": s.end_date, "used": s.label in SHORT_OIS,
                          "mid_pct": 100 * s.quote, "half_bid_ask_bp": h, "error_formal_bp": error_bp(formal, s),
                          "error_futures_curve_bp": error_bp(fut, s)} for s, h in zip(short, half)])
    held.to_csv(RES / "short_end_held_out.csv", index=False, float_format="%.4f")

    conv = {f.label: f.convexity for f in futures()}
    rows = []
    for r in md.read_sr3().itertuples():
        s, e = year(r.ref_start), year(r.ref_end)
        if s <= 0:
            continue                                       # already fixing: mostly known SOFR
        implied = 100 * (float(formal.df(s) / formal.df(e) - 1) * 360 / (365 * (e - s)) + conv.get(r.contract, 0.0))
        settle, bid = 100 - r.settlement_price, 100 - r.bid_price
        rows.append({"contract": r.contract, "settlement_rate_pct": settle, "bid_rate_pct": bid,
                     "curve_implied_rate_pct": implied, "settlement_minus_curve_bp": 100 * (settle - implied),
                     "bid_minus_curve_bp": 100 * (bid - implied)})
    fut_table = pd.DataFrame(rows)
    fut_table.to_csv(RES / "short_end_futures.csv", index=False, float_format="%.4f")

    sel = selection(formal, short)
    sel.to_csv(RES / "short_end_selection.csv", index=False, float_format="%.4f")
    for t in (comparison, held, fut_table, sel):
        print(t.round(3).to_string(index=False), end="\n\n")


if __name__ == "__main__":
    main()
