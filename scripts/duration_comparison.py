"""Street-convention durations vs the model's effective duration for FHLB 5 09/28/29.

Input: results/price_vs_shift.csv (PDE dirty prices of the callable and the no-call bond at fixed OAS, parallel
zero-curve shifts of -200..+200 bp in 25 bp steps, from run_callable.py).
At each shift, the model price is treated as the market price and converted to yield to maturity, yield to first call
and yield to worst; each gives a modified duration. The effective duration is the central difference of the model
price over the neighbouring shifts (+-25 bp).

Outputs: results/duration_comparison.csv, figures/duration_comparison.png.
Usage: python scripts/duration_comparison.py            (compute, then draw)
       python scripts/duration_comparison.py figure     (draw from the CSV)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.plotting import BENCHMARK, COLORS, MODEL, figure, save
from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive
from hwoas.pricing.conventions import flows_to, modified_duration, yield_from_price, yield_to_worst

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"


def compute():
    bond, _ = load_deep_dive()
    pv = pd.read_csv(RES / "price_vs_shift.csv").set_index("shift_bp")
    s, p = pv.index.values, pv["callable"].values
    h = 1e-4 * (s[1] - s[0])
    rows = []
    for i in range(1, len(s) - 1):
        n_m, cf_m = flows_to(bond, bond.coupon_dates[-1])
        n_c, cf_c = flows_to(bond, bond.call_dates[0])
        y_m, y_c = yield_from_price(n_m, cf_m, p[i]), yield_from_price(n_c, cf_c, p[i])
        worst, y_w, d_w = yield_to_worst(bond, p[i])
        rows.append({"shift_bp": s[i], "callable_dirty": p[i],
                     "effective_duration": (p[i - 1] - p[i + 1]) / (2 * h * p[i]),
                     "ytm_pct": 100 * y_m, "duration_to_maturity": modified_duration(n_m, cf_m, y_m),
                     "ytc_first_pct": 100 * y_c, "duration_to_first_call": modified_duration(n_c, cf_c, y_c),
                     "ytw_pct": 100 * y_w, "worst_date": worst, "duration_to_worst": d_w})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "duration_comparison.csv", index=False, float_format="%.4f")
    print(d[["shift_bp", "callable_dirty", "effective_duration", "duration_to_maturity", "duration_to_first_call",
             "worst_date", "duration_to_worst"]].round(3).to_string(index=False))


def draw():
    d = pd.read_csv(RES / "duration_comparison.csv")
    with figure(figsize=(6.6, 3.9)) as fig:
        ax = fig.add_subplot(111)
        ax.plot(d["shift_bp"], d["duration_to_maturity"], **BENCHMARK, label="To maturity")
        ax.plot(d["shift_bp"], d["duration_to_first_call"], color=COLORS["benchmark"], lw=1.4, ls=":",
                label="To first call")
        # the worst date switches where the clean price crosses par (dirty = 100 + accrued); locate the
        # crossing by linear interpolation of the model price between grid shifts
        bond, _ = load_deep_dive()
        par = 100.0 + bond.accrued(SETTLEMENT)
        x0 = float(np.interp(par, d["callable_dirty"][::-1], d["shift_bp"][::-1]))
        lo, hi = d[d["shift_bp"] < x0], d[d["shift_bp"] > x0]
        xw = list(lo["shift_bp"]) + [x0, x0] + list(hi["shift_bp"])
        yw = list(lo["duration_to_worst"]) + [lo["duration_to_worst"].iloc[-1], hi["duration_to_worst"].iloc[0]] \
            + list(hi["duration_to_worst"])
        ax.plot(xw, yw, color=COLORS["red"], lw=1.6, label="Yield to worst")
        ax.plot(d["shift_bp"], d["effective_duration"], **MODEL, marker="o", ms=3.5,
                label="Model effective duration")
        ax.axvline(0, color=COLORS["guide"], lw=0.8, ls=(0, (2, 2)))
        ax.text(3, 0.12, "Today", fontsize=9, color=COLORS["note"])
        ax.text(x0 - 3, 1.95, "Clean price\ncrosses par", fontsize=9, color=COLORS["note"], ha="right")
        ax.set(xlabel="Parallel shift of the SOFR zero curve (bp)", ylabel="Duration (years)", ylim=(0, 3.1))
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
        save(fig, FIG / "duration_comparison.png")


if __name__ == "__main__":
    if "figure" not in sys.argv[1:]:
        compute()
    draw()
