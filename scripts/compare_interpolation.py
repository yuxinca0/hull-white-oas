"""Compare spline end conditions for the T*R interpolation.

    A  all knots, default ends
    B  knots from cutoff, default ends
    C  knots from cutoff, clamped + natural   (used)
    D  all knots, natural at both ends

Each variant runs its own bootstrap, so every curve reprices all 14 input bonds.

Outputs: results/interpolation_comparison.csv
         figures/forward_curve_boundary_conditions.png (C against B)
         results/cutoff_sensitivity.csv (with --cutoffs: method C at each cutoff vs the config cutoff)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from hwoas.config import load_config
from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.interpolation import TRInterpolator
from hwoas.plotting import BENCHMARK, COLORS, KNOT, MODEL, NOTE, figure, save

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------- variants
# Each alternative only changes how the spline is built; everything else
# (linear short end, extrapolation, forward rates) is shared with the project class.


class AllKnotsDefault(TRInterpolator):
    def _build_spline(self, i):
        return CubicSpline(self.T, self.TR)


class CutoffKnotsDefault(TRInterpolator):
    def _build_spline(self, i):
        return CubicSpline(self.T[i:], self.TR[i:])


class AllKnotsNatural(TRInterpolator):
    def _build_spline(self, i):
        return CubicSpline(self.T, self.TR, bc_type="natural")


VARIANTS = {
    "A": (AllKnotsDefault, "All knots, default ends"),
    "B": (CutoffKnotsDefault, "Knots from cutoff, default ends"),
    "C": (TRInterpolator, "Knots from cutoff, clamped + natural"),
    "D": (AllKnotsNatural, "All knots, natural at both ends"),
}


# ---------------------------------------------------------------------- metrics


def summarize(curves: dict[str, TRInterpolator], cutoff: float) -> pd.DataFrame:
    grid = np.linspace(0.01, 30.0, 6000)
    zero_c = curves["C"].tr(grid) / grid
    rows = []
    for key, curve in curves.items():
        f = curve.forward(grid)
        diff = 1e4 * np.abs(curve.tr(grid) / grid - zero_c)
        rows.append(
            {
                "variant": key,
                "description": VARIANTS[key][1],
                "forward_jump_at_cutoff_bp": 1e4 * float(curve.forward(cutoff) - curve.forward(cutoff - 1e-9)),
                "forward_at_30y_pct": 100 * float(curve.forward(30.0)),
                "forward_min_beyond_cutoff_pct": 100 * float(f[grid > cutoff].min()),
                "forward_max_beyond_cutoff_pct": 100 * float(f[grid > cutoff].max()),
                "max_zero_rate_diff_vs_C_bp": float(diff.max()),
                "at_maturity_years": float(grid[diff.argmax()]) if diff.max() > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def cutoff_sensitivity(par: pd.DataFrame, cutoffs: list[float], base: float) -> pd.DataFrame:
    T, y = par["tenor_years"].to_numpy(), par["par_yield"].to_numpy()
    grid = np.linspace(0.01, 30.0, 6000)
    zero = {c: bootstrap(T, y, interpolator=TRInterpolator, cutoff=c).tr(grid) / grid for c in sorted({*cutoffs, base})}
    rows = []
    for c in sorted(zero):
        diff = 1e4 * np.abs(zero[c] - zero[base])
        rows.append({"cutoff_years": c, "max_zero_rate_change_vs_base_bp": float(diff.max()),
                     "at_maturity_years": float(grid[diff.argmax()]) if diff.max() > 0 else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- figure


def plot(curves: dict[str, TRInterpolator], cutoff: float, trade_date: str, out_png: Path) -> None:
    used, alt = curves["C"], curves["B"]
    T_end = float(used.T[-1])

    def zero(c, t):
        return 100 * c.tr(t) / t

    def fwd(c, t):
        return 100 * c.forward(t)

    with figure(figsize=(10, 9.4)) as fig:
        gs = fig.add_gridspec(3, 2, height_ratios=[0.95, 1.1, 1], hspace=0.48, wspace=0.22)
        ax_a, ax_b = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
        ax_c, ax_d = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])

        def draw(ax, fn, lo, hi, vline, ylabel, title):
            t = np.linspace(lo, hi, 3000)
            ax.plot(t, fn(alt, t), **BENCHMARK, label="Default spline ends")
            ax.plot(t, fn(used, t), **MODEL, label=f"Clamped at {cutoff:g}Y, natural at {T_end:g}Y (used)")
            ax.axvline(vline, ls=":", c=COLORS["guide"], lw=0.8)
            ax.set(xlabel="Maturity T (years)", ylabel=ylabel)
            ax.set_title(title)

        draw(ax_a, zero, 0.005, T_end, cutoff, "R(0,T) (%)", f"(a) Zero curve, Treasury par yields as of {trade_date}")
        draw(ax_b, fwd, 0.005, T_end, cutoff, "f(0,T) (%)", "(b) Instantaneous forward curve f(0,T) = d[T·R(0,T)]/dT")
        draw(ax_c, fwd, cutoff - 1.5, cutoff + 1.5, cutoff, "f(0,T) (%)",
             f"(c) {cutoff:g}Y cutoff: clamped end removes the jump")
        draw(ax_d, fwd, T_end - 12, T_end, T_end, "", f"(d) {T_end:g}Y end: natural end keeps the forward flat")

        # (a), (b): shade the linear and spline regions
        for ax in (ax_a, ax_b):
            ax.axvspan(0, cutoff, color=COLORS["region_linear"], zorder=0, lw=0)
            ax.axvspan(cutoff, T_end, color=COLORS["region_spline"], zorder=0, lw=0)

        # (a) knots and the two interpolation regions
        ax_a.plot(used.T, 100 * used.TR / used.T, **KNOT, label="Bootstrapped knots")
        ax_a.set_xlim(0, T_end + 0.5)
        ax_a.legend(loc="lower right")
        ax_a.annotate(f"0–{cutoff:g}Y: linear in T·R", xy=(1.6, zero(used, 1.6)),
                      xytext=(0.13, 0.12), textcoords="axes fraction", **NOTE)
        ax_a.annotate(f"{cutoff:g}–{T_end:g}Y: cubic spline in T·R", xy=(13.5, zero(used, 13.5)),
                      xytext=(0.21, 0.86), textcoords="axes fraction", **NOTE)

        # (b) why the short end is stepped
        ax_b.set_xlim(0, T_end + 0.5)
        ax_b.annotate("Linear in T·R gives piecewise-constant forwards:\n"
                      "the policy rate is constant between FOMC meetings",
                      xy=(1.2, fwd(used, 1.2)), xytext=(0.12, 0.16), textcoords="axes fraction", **NOTE)

        # (c) jump avoided by clamping
        left, right = fwd(used, cutoff - 1e-9), fwd(alt, cutoff)
        ax_c.annotate("", xy=(cutoff, right), xytext=(cutoff, left),
                      arrowprops=dict(arrowstyle="<->", color=COLORS["red"], lw=1.1))
        ax_c.annotate(f"{100 * abs(right - left):.1f} bp jump\nwithout clamping", xy=(cutoff, (left + right) / 2),
                      xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                      fontsize=9, color=COLORS["red"])

        # (d) end values and the region beyond the last knot
        end_used, end_alt = float(fwd(used, T_end)), float(fwd(alt, T_end))
        ax_d.set_xlim(T_end - 12, T_end + 3)
        ax_d.axvspan(T_end, T_end + 3, color=COLORS["shade"], zorder=0)
        ax_d.hlines(end_used, T_end, T_end + 3, colors=COLORS["model"], lw=1.4, ls=":")
        ax_d.text(0.9, 0.77, "No market\ndata", transform=ax_d.transAxes, ha="center", fontsize=9,
                  color=COLORS["muted"])
        for value, dy, color in [(end_used, 8, COLORS["model"]), (end_alt, 0, COLORS["benchmark_text"])]:
            ax_d.annotate(f"{value:.2f}%", xy=(T_end, value), xytext=(-6, dy), textcoords="offset points",
                          ha="right", va="center", fontsize=9, color=color)

        save(fig, out_png)


# ------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--cutoff", type=float, help="Linear/spline cutoff in years (overrides config)")
    parser.add_argument("--cutoffs", type=float, nargs="+",
                        help="Cutoff sensitivity only: compare method C at these cutoffs against the config cutoff")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tag = cfg["trade_date"].strftime("%Y-%m-%d")
    cutoff = args.cutoff if args.cutoff is not None else float(cfg["curve"]["cutoff_years"])
    par = pd.read_csv(ROOT / cfg["paths"]["output_dir"] / f"par_yields_{tag}.csv")

    if args.cutoffs:
        base = float(cfg["curve"]["cutoff_years"])
        table = cutoff_sensitivity(par, args.cutoffs, base)
        out_csv = ROOT / "results" / "cutoff_sensitivity.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_csv, index=False, float_format="%.4f")
        print(f"Trade date {tag}, base cutoff {base:g}Y")
        print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print(f"Saved {out_csv.relative_to(ROOT)}")
        return

    curves = {
        key: bootstrap(par["tenor_years"].to_numpy(), par["par_yield"].to_numpy(), interpolator=cls, cutoff=cutoff)
        for key, (cls, _) in VARIANTS.items()
    }

    table = summarize(curves, cutoff)
    out_csv = ROOT / "results" / "interpolation_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False, float_format="%.4f")
    plot(curves, cutoff, tag, ROOT / "figures" / "forward_curve_boundary_conditions.png")

    print(f"Trade date {tag}, cutoff {cutoff:g}Y")
    print(table.drop(columns="description").to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"Saved {out_csv.relative_to(ROOT)} and figures/forward_curve_boundary_conditions.png")


if __name__ == "__main__":
    main()
