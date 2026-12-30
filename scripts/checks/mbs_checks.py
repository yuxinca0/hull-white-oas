"""How much the pay-up and the OAS gap depend on each assumption, and how accurate the simulation is.

Writes results/mbs_assumptions.csv, mbs_convergence.csv, mbs_rate_checks.csv and figures/mbs_pay_up_sensitivity.png, and
private/mbs/results/mbs_assumptions_vs_market.csv, which holds the comparison with the market price (not for publication).
Needs private/mbs/inputs.yaml.

One assumption changes at a time and ranges are never added up. Two joint cases, written down before they were run
(2026-12-30), take for every assumption the value that raises, or lowers, the pay-up. A conclusion needs the same sign
of (model - market pay-up) and a size above 2/32 in every row and in both joint cases.
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from hwoas.mbs.inputs import PRIVATE, SEEDS, calibrate_mbs, load_setup
from hwoas.mbs.prepayment import load_model, load_parameters
from hwoas.mbs.rates import draw_shocks, rate_paths, sobol_normals
from hwoas.mbs.valuation import Estimate, Setup, parallel, pay_up_once
from hwoas.model.calibration import vcub_swaptions
from hwoas.model.hull_white import HullWhite
from hwoas.plotting import COLORS, figure, save
from hwoas.study import FIG, RES

TBA, POOL = 4, 1               # size classes of the base case
THRESHOLD = 2.0                # 1/32
STRESS = {"2025Q4 speeds (fast)": (1.13, 0.77), "2026Q3 speeds (slow)": (0.94, 0.35)}    # fitted to one quarter of FHFA cohort speeds


def sigma_a(base: Setup, expiries: tuple[str, ...], tenors: tuple[int, ...]) -> Setup:
    fit = calibrate_mbs(base.curve, expiries, tenors)
    return replace(base, a=fit.a, sigma=float(fit.sigmas[0]))


def cases(base: Setup) -> list[tuple[str, str, Setup]]:
    """(assumption, case, setup)"""
    m = base.prepayment

    def model(new) -> Setup:
        return replace(base, prepayment=new)

    big_tba = replace(base.tba, size=5)
    out = [("base", "base", base)]
    out += [("speed level", f"12 months from {p}", model(load_model(p))) for p in load_parameters()["multipliers"] if p != "2024-10"]
    out += [("speed level, stress", name, model(load_model("long-run").scaled(*k))) for name, k in STRESS.items()]
    out += [("burnout", f"theta = {b}", model(replace(m, burnout=b))) for b in (0.2, 0.4, 0.8)]
    out += [("low-balance refinancing", f"{r} of a TBA loan", model(m.with_size_ratio(POOL, TBA, refi=r))) for r in (0.33, 0.38)]
    out += [("low-balance refinancing, stress", "0.23 of a TBA loan", model(m.with_size_ratio(POOL, TBA, refi=0.23)))]
    out += [("low-balance turnover", "same as a TBA loan", model(m.with_size_ratio(POOL, TBA, turnover=1.0)))]
    out += [("TBA loan size", "above 550 thousand", replace(base, tba=big_tba))]
    out += [("refinancing lag", f"{lag} months", model(load_model(lag=lag))) for lag in (2, 3)]
    out += [("mortgage rate", "0.36 x 2Y + 0.72 x 10Y", replace(base, beta2=0.36, beta10=0.72))]
    out += [("mortgage rate", f"{b} x 10Y", replace(base, beta10=b)) for b in (0.85, 1.2)]
    out += [("mortgage rate, stress", "0.7 x 10Y", replace(base, beta10=0.7))]
    out += [("swaptions", "1Y-5Y into 5Y, 7Y, 10Y", sigma_a(base, ("1Y", "2Y", "3Y", "4Y", "5Y"), (5, 7, 10))),
            ("swaptions", "6M-30Y into 2Y, 10Y", sigma_a(base, ("6M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"), (2, 10)))]
    high = load_model("2018-10").with_size_ratio(POOL, 5, refi=0.33, turnover=1.0)
    low = load_model("2021-10", lag=3).with_size_ratio(POOL, TBA, refi=0.38, turnover=1.42)
    out += [("joint", "all towards a high pay-up", replace(base, tba=big_tba, prepayment=replace(high, burnout=0.2), beta2=0.36, beta10=0.72)),
            ("joint", "all towards a low pay-up", replace(base, prepayment=replace(low, burnout=0.8), beta10=0.85))]
    return out


def assumption_table(base: Setup) -> pd.DataFrame:
    todo = cases(base)
    runs = iter(parallel(pay_up_once, [s for *_, s in todo for _ in SEEDS], list(SEEDS) * len(todo)))
    market = 32 * (base.pool.price - base.tba.price)
    rows, first = [], None
    for group, name, _ in todo:
        values = np.array([next(runs) for _ in SEEDS])
        first = values if first is None else first
        e = [Estimate.of(v) for v in values.T]
        gap = e[3].mean - market
        verdict = "inconclusive" if abs(gap) <= THRESHOLD else "model above market" if gap > 0 else "model below market"
        rows.append([group, name, e[0].mean, e[2].mean, e[2].se, e[3].mean, e[3].se, *(values - first).mean(axis=0)[2:], verdict])
    return pd.DataFrame(rows, columns=["assumption", "case", "tba_oas_bp", "oas_gap_bp", "oas_gap_se", "pay_up_32nds", "pay_up_se",
                                       "oas_gap_change", "pay_up_change", "against_market"])


def convergence_table(base: Setup) -> pd.DataFrame:
    """Two standard errors of the mean of the randomizations, by number of paths."""
    sizes = (256, 512, 1024, 2048)
    runs = iter(parallel(pay_up_once, [replace(base, n_paths=n) for n in sizes for _ in SEEDS], list(SEEDS) * len(sizes)))
    rows = []
    for n in sizes:
        e = [Estimate.of(v) for v in zip(*(next(runs) for _ in SEEDS))]
        rows.append([n, len(SEEDS), 2 * e[3].se, 2 * e[2].se, 2 * e[0].se])
    return pd.DataFrame(rows, columns=["paths", "randomizations", "pay_up_2se_32nds", "oas_gap_2se_bp", "tba_oas_2se_bp"])


def rate_check_table(base: Setup) -> pd.DataFrame:
    """Simulated discount factors against the curve; simulated ATM payer swaptions against the closed form."""
    model = HullWhite(base.curve, base.a, base.sigma)
    rows = []
    for sw in vcub_swaptions(("1Y", "5Y", "10Y"), (10,)):
        strike = sw.forward_rate(model)
        exact = model.swaption(sw.expiry, sw.pay_times, sw.taus, strike)
        grid = np.r_[0.0, np.linspace(sw.expiry / 12, sw.expiry, 12)]
        values = []
        for seed in SEEDS:
            shocks = draw_shocks(base.a, base.sigma, grid, sobol_normals(base.n_paths, 12, seed))
            x = shocks.g[:, -1] + 0.5 * base.sigma ** 2 * model.G(0.0, sw.expiry) ** 2
            bonds = np.array([model.zcb(sw.expiry, s, x) for s in sw.pay_times])
            payoff = np.maximum(1 - bonds[-1] - strike * sw.taus @ bonds, 0)
            values.append(np.mean(payoff * rate_paths(model, shocks).discount[:, -1]))
        e = Estimate.of(values)
        rows.append([f"payer swaption {sw.label}, bp of notional", 1e4 * exact, 1e4 * e.mean, 1e4 * e.se])
    t = base.times
    means = np.array([rate_paths(model, draw_shocks(base.a, base.sigma, t, sobol_normals(base.n_paths, len(t) - 1, s))).discount.mean(axis=0) for s in SEEDS])
    for years in (5, 10, 30 - 1):
        k = int(np.argmin(abs(t - years)))
        e = Estimate.of(means[:, k])
        rows.append([f"discount factor, {t[k]:.1f}Y", float(model.P0(t[k])), e.mean, e.se])
    return pd.DataFrame(rows, columns=["quantity", "closed_form", "simulated", "standard_error"])


def draw_sensitivity(table: pd.DataFrame) -> None:
    """Change in the pay-up for every case, one row per assumption."""
    t = table[table["assumption"] != "base"]
    names = [n for n in t["assumption"].drop_duplicates() if "stress" not in n and n != "joint"]
    names = sorted(names, key=lambda n: np.ptp(np.r_[0, t.loc[t["assumption"] == n, "pay_up_change"]])) + ["joint"]
    with figure(figsize=(7.2, 4.2)) as fig:
        ax = fig.add_subplot()
        for i, name in enumerate(names):
            v = t.loc[t["assumption"] == name, "pay_up_change"].to_numpy()
            color = COLORS["red"] if name == "joint" else COLORS["model"]
            ax.plot([min(v.min(), 0), max(v.max(), 0)], [i, i], color=color, lw=6, alpha=0.3, solid_capstyle="butt")
            ax.plot(v, np.full(len(v), i), "o", ms=5, color=color)
            w = t.loc[t["assumption"] == f"{name}, stress", "pay_up_change"].to_numpy()
            ax.plot(w, np.full(len(w), i), "x", ms=6, color=COLORS["benchmark_text"])
        ax.plot([], [], "x", ms=6, color=COLORS["benchmark_text"], label="stress case")
        ax.axvline(0, color=COLORS["guide"], lw=0.8)
        ax.set_yticks(range(len(names)), ["all together" if n == "joint" else n for n in names])
        ax.set_xlabel("Change in the model pay-up of CB8012 over the TBA, 1/32")
        ax.set_title("Prepayment assumptions move the pay-up far more than the swaptions used")
        ax.legend(loc="lower right")
        save(fig, FIG / "mbs_pay_up_sensitivity.png")


def main() -> None:
    base = load_setup()
    assumptions = assumption_table(base)
    (PRIVATE / "results").mkdir(exist_ok=True)
    assumptions.to_csv(PRIVATE / "results" / "mbs_assumptions_vs_market.csv", index=False, float_format="%.4f")
    draw_sensitivity(assumptions)
    for name, table, digits in (("mbs_rate_checks", rate_check_table(base), "%.6f"), ("mbs_convergence", convergence_table(base), "%.4f"),
                                ("mbs_assumptions", assumptions.drop(columns="against_market"), "%.4f")):
        table.to_csv(RES / f"{name}.csv", index=False, float_format=digits)
        print(table.round(4).to_string(index=False), end="\n\n")


if __name__ == "__main__":
    main()
