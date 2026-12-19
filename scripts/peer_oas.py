"""Relative value: OAS, Z-spread and option cost of FHLB callables maturing near FHLB 5 09/28/29.

Inputs: data/raw/bloomberg/fhlb_peers_2026-11-23.csv (peer terms and BVAL bid/ask), results/oas_deep_dive.csv
(deep-dive bond, from run_callable.py). Same SOFR curve; a = 0.03 and the sigma calibrated to the deep-dive
bond's co-terminal swaptions.

Outputs: results/peer_oas.csv, figures/peer_spreads.png.

Usage: python scripts/peer_oas.py            (compute, then draw)
       python scripts/peer_oas.py figure     (draw from results/peer_oas.csv)
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs
from hwoas.model.calibration import calibrate_sigma, coterminal_swaptions
from hwoas.model.hull_white import HullWhite
from hwoas.plotting import COLORS, figure, save
from hwoas.pricing.bonds import load_deep_dive, load_peers
from hwoas.pricing.callable_bond import solve_oas, solve_z_spread

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
A = 0.03
END = date(2029, 9, 28)
SOURCES = {"BVAL bid": "bid", "BVAL mid (HP)": "mid", "BVAL ask": "ask"}


def row(bond, cusip, source, clean, oas, z):
    return {"bond": bond.name, "cusip": cusip, "coupon_pct": 100 * bond.coupon,
            "maturity": bond.coupon_dates[-1], "first_call": bond.call_dates[0], "price_source": source,
            "clean_price": clean, "oas_bp": oas, "z_spread_bp": z, "option_cost_bp": z - oas}


def compute():
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    main, _ = load_deep_dive()
    cal = calibrate_sigma(curve, A, coterminal_swaptions(main.call_dates, END))
    hw = HullWhite(curve, A, cal.sigma)
    print(f"sigma {1e4 * cal.sigma:.2f} bp")

    dd = pd.read_csv(RES / "oas_deep_dive.csv").set_index("price_source")
    rows = [row(main, "3130BCAL7", src, dd.loc[src, "clean_price"], dd.loc[src, "oas_bp"],
                dd.loc[src, "z_spread_bp"]) for src in SOURCES]
    for bond, px in load_peers():
        for src, key in SOURCES.items():
            oas = solve_oas(hw, bond, px[key]).oas_bp
            z = solve_z_spread(hw, bond, px[key])
            rows.append(row(bond, px["cusip"], src, px[key], oas, z))
            print(f"{bond.name:20s} {key}: OAS {oas:6.2f}  Z {z:6.2f}  option {z - oas:6.2f}")
    pd.DataFrame(rows).to_csv(RES / "peer_oas.csv", index=False, float_format="%.4f")


def draw():
    """Mid-price Z-spread split into OAS and option cost; whisker = OAS from ask to bid price."""
    d = pd.read_csv(RES / "peer_oas.csv")
    names = list(dict.fromkeys(d["bond"]))
    with figure(figsize=(6.8, 3.6)) as fig:
        ax = fig.add_subplot(111)
        y = np.arange(len(names))[::-1]
        for yi, name in zip(y, names):
            b = d[d["bond"] == name].set_index("price_source")
            o, c, z = b.loc["BVAL mid (HP)", ["oas_bp", "option_cost_bp", "z_spread_bp"]]
            first = yi == y[0]
            ax.barh(yi, o, height=0.55, color=COLORS["model"], label="OAS" if first else None)
            ax.barh(yi, c, left=o, height=0.55, color=COLORS["benchmark"], label="Option cost" if first else None)
            lo, hi = b.loc["BVAL ask", "oas_bp"], b.loc["BVAL bid", "oas_bp"]
            ax.errorbar(o, yi, xerr=[[o - lo], [hi - o]], fmt="none", ecolor=COLORS["note"], elinewidth=1.1,
                        capsize=3, label="OAS, ask to bid price" if first else None)
            ax.text(o / 2, yi, f"{o:.1f}", ha="center", va="center", fontsize=9.5, color="white")
            ax.text(o + c / 2, yi, f"{c:.1f}", ha="center", va="center", fontsize=9.5, color=COLORS["note"])
            ax.text(z + 1.2, yi, f"{z:.1f}", ha="left", va="center", fontsize=9.5, color=COLORS["note"])
        mid = d[d["price_source"] == "BVAL mid (HP)"].set_index("bond")
        ax.set_yticks(y, [f"{n}\nmid price {mid.loc[n, 'clean_price']:.2f}" for n in names])
        ax.get_yticklabels()[0].set_fontweight("bold")     # deep-dive bond (first row, top)
        ax.set_xlim(0, max(d["z_spread_bp"]) + 12)
        ax.set(xlabel="Spread over the SOFR zero curve at the mid price (bp)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False)
        save(fig, FIG / "peer_spreads.png")


if __name__ == "__main__":
    if "figure" not in sys.argv[1:]:
        compute()
    draw()
