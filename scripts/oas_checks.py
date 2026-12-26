"""Checks of the OAS definition, benchmark, input times and uncertainty (data of 2026-11-23, four FHLB bonds, BVAL mid).

Stages and outputs (results/):
  definition    oas_definition.csv      OAS and Z-spread, continuous and semiannual; effect of accruing the spread from settlement;
                                        option value against option cost times spread sensitivity
                oas_monotonicity.csv    dirty price of FHLB 5 09/28/29 against the spread, -200 to 500 bp
  benchmark     oas_benchmark.csv       OAS, Z-spread and option cost over the Treasury par curve
  timing        curve_timing.csv        S490 quotes on ICVS and on OAS1 (stamped 3PM); the 1Y rate implied by SR3 prices
                oas_timing.csv          OAS on the 3PM curve, and with all quotes shifted in parallel
  uncertainty   oas_uncertainty.csv     change of the OAS by source, in three classes: market, model, directional
                                        (run definition and timing first)

Definitions:
- semiannual spread: 2 (e^{(z+s)/2} - e^{z/2}), z = continuous zero rate of the curve at the bond's maturity.
- accrual from settlement: the spread applies from the settlement date instead of the trade date.
- Treasury curve: par yields as semiannual par bonds, bills up to 6M at simple interest; TR linear up to 3Y, spline beyond.
- 3PM curve: every quote moves by the OAS1 - ICVS difference, linear in tenor, flat outside 1M-30Y.
- skew: normal vol shift v at the deep-dive bond's moneyness (coupon - forward swap rate from the first call date),
  proportional to moneyness for the other bonds; sigma recalibrated for each bond.
- a and sigma are recalibrated for every curve unless stated otherwise.

Usage: python scripts/oas_checks.py [definition | benchmark | timing | uncertainty]     (all: about 5 minutes on 4 cores)
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs, futures, swaps, year
from hwoas.dates import act360
from hwoas.marketdata import sofr as md
from hwoas.marketdata.treasury import extract_trade_date, read_raw
from hwoas.model.calibration import calibrate, calibrate_sigma, coterminal_swaptions
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.roots import brent
from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive, load_peers
from hwoas.pricing.callable_bond import XTOL, market_dirty_price, model_dirty_price, solve_oas, solve_z_spread

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
END = date(2029, 9, 28)
SEP27_CONVEXITY_BP = 0.67053        # ICVS, "Cvx Adj" of SR3 Sep27 (bloomberg_mbs_fhlb_vcub_screenshots, image 20)
SKEWS_BP = (-1.6, 1.9, 3.2, 8.1)    # methodology Part II vii: range within one std. dev. and average range, 50-66 bp above ATM


def setup():
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    bond, px = load_deep_dive()
    bonds = [(bond, {"bid": px["bid"], "mid": px["hp_mid"], "ask": px["ask"]})] + load_peers()
    return ci, curve, bonds, calibrate(curve, bond.call_dates, END)


def oas_job(args) -> float:
    curve, a, sigma, bond, clean = args
    return solve_oas(HullWhite(curve, a, sigma), bond, clean).oas_bp


def oas_table(cases) -> pd.DataFrame:
    """One row per case (label, [(curve, a, sigma, bond, clean) per bond]); OAS in bp in columns named after the bonds."""
    jobs = [j for _, js in cases for j in js]
    with ProcessPoolExecutor() as ex:
        values = iter(list(ex.map(oas_job, jobs)))
    return pd.DataFrame([{"case": label, **{j[3].name: next(values) for j in js}} for label, js in cases])


def with_ranking(table: pd.DataFrame, names) -> pd.DataFrame:
    """Adds the bond with the lowest OAS and its distance to the second lowest."""
    o = table[names].to_numpy(dtype=float)
    table["lowest"] = [names[i] if np.isfinite(r).all() else "" for i, r in zip(np.nanargmin(o, axis=1), o)]
    table["gap_to_second_bp"] = np.sort(o, axis=1)[:, 1] - np.sort(o, axis=1)[:, 0]
    return table


# -- definition ----------------------------------------------------------------------------------
def semiannual_bp(curve, bond, spread_bp: float) -> float:
    z = float(curve.zero(year(bond.coupon_dates[-1])))
    return 2e4 * (np.exp((z + spread_bp / 1e4) / 2) - np.exp(z / 2))


def spread_from_settlement(model, bond, clean: float, callable_: bool) -> float:
    """OAS (or Z-spread) in bp when the spread accrues from settlement: price(s) e^{s t_settle} = market dirty price."""
    t, target = year(SETTLEMENT), market_dirty_price(bond, clean)
    return 1e4 * brent(lambda s: model_dirty_price(model, bond, s, callable_) * np.exp(s * t) - target, -0.02, 0.05, xtol=XTOL)


def definition_job(args) -> dict:
    curve, a, sigma, bond, clean = args
    hw = HullWhite(curve, a, sigma)
    r, z = solve_oas(hw, bond, clean), solve_z_spread(hw, bond, clean)
    t, amounts = np.array([year(d) for d in bond.cashflows()[0]]), bond.cashflows()[1]
    pv = amounts * hw.P0(t) / float(hw.P0(year(SETTLEMENT)))
    slope = np.mean([1e-4 * float((pv * t) @ np.exp(-s / 1e4 * t)) for s in (r.oas_bp, z)])
    return {"bond": bond.name, "oas_bp": r.oas_bp, "oas_semiannual_bp": semiannual_bp(curve, bond, r.oas_bp),
            "oas_from_settlement_bp": spread_from_settlement(hw, bond, clean, True),
            "z_spread_bp": z, "z_semiannual_bp": semiannual_bp(curve, bond, z),
            "z_from_settlement_bp": spread_from_settlement(hw, bond, clean, False),
            "option_cost_bp": z - r.oas_bp, "price_per_bp": slope,
            "option_cost_as_price": slope * (z - r.oas_bp), "option_value": r.option_value}


def stage_definition():
    _, curve, bonds, cal = setup()
    with ProcessPoolExecutor() as ex:
        out = pd.DataFrame(list(ex.map(definition_job, [(curve, cal.a, cal.sigma, b, p["mid"]) for b, p in bonds])))
    out.to_csv(RES / "oas_definition.csv", index=False, float_format="%.6f")
    hw = HullWhite(curve, cal.a, cal.sigma)
    s = np.arange(-200, 501, 50)
    price = [model_dirty_price(hw, bonds[0][0], v / 1e4) for v in s]
    pd.DataFrame({"spread_bp": s, "dirty_price": price}).to_csv(RES / "oas_monotonicity.csv", index=False, float_format="%.6f")
    print(out.round(4).T.to_string(), "\n\n", np.round(price, 3), "\n")


# -- benchmark -----------------------------------------------------------------------------------
@dataclass
class TreasuryPar:
    """Par yield of a semiannual bond; up to 6 months, simple interest on a single payment. Same interface as OISSwap."""
    label: str
    tenor: float
    quote: float

    def __post_init__(self):
        self.end = self.tenor
        self.times = np.array([self.tenor]) if self.tenor <= 0.5 else np.arange(1, round(2 * self.tenor) + 1) / 2

    def rate(self, P):
        return (1 / P[0] - 1) / self.tenor if self.tenor <= 0.5 else 2 * (1 - P[-1]) / P.sum()

    def rate_grad(self, P):
        if self.tenor <= 0.5:
            return np.array([-1 / (P[0] ** 2 * self.tenor)])
        g = np.full(len(P), -2 * (1 - P[-1]) / P.sum() ** 2)
        g[-1] -= 2 / P.sum()
        return g


def treasury_curve():
    par = extract_trade_date(read_raw(ROOT / "data/raw/treasury/daily-treasury-rates-2026.csv"), pd.Timestamp(2026, 11, 23))
    ins = [TreasuryPar(r.tenor, r.tenor_years, r.par_yield) for r in par.itertuples()]
    return bootstrap(ins, np.array([i.tenor for i in ins]), cutoff=3.0)


def stage_benchmark():
    _, curve, bonds, cal = setup()
    tsy = treasury_curve()
    tcal = calibrate(tsy, bonds[0][0].call_dates, END)
    names = [b.name for b, _ in bonds]
    cases = [("SOFR (production)", curve, cal), ("Treasury, a and sigma of the SOFR case", tsy, cal),
             ("Treasury, recalibrated to the same vols", tsy, tcal)]
    oas = oas_table([(n, [(c, k.a, k.sigma, b, p["mid"]) for b, p in bonds]) for n, c, k in cases]).set_index("case")
    rows = []
    for n, c, k in cases:
        for b, p in bonds:
            z, o = solve_z_spread(HullWhite(c, k.a, k.sigma), b, p["mid"]), oas.loc[n, b.name]
            rows.append({"benchmark": n, "a": k.a, "sigma_bp": 1e4 * k.sigma, "bond": b.name, "oas_bp": o,
                         "oas_semiannual_bp": semiannual_bp(c, b, o), "z_spread_bp": z, "option_cost_bp": z - o,
                         "zero_rate_at_maturity_pct": 100 * float(c.zero(year(b.coupon_dates[-1])))})
    pd.DataFrame(rows).to_csv(RES / "oas_benchmark.csv", index=False, float_format="%.4f")
    print(with_ranking(oas.reset_index(), names).round(2).to_string(index=False), "\n")


# -- timing --------------------------------------------------------------------------------------
def read_oas1() -> dict[str, float]:
    """S490 rates on Bloomberg OAS1, time stamp 11/23 3PM (decimals)."""
    df = pd.read_csv(md.BLOOMBERG / "oas1_s490_3pm_2026-11-23.csv")
    return dict(zip(df["tenor"], df["rate_pct"] / 100))


def tenor_years(label: str) -> float:
    return int(label[:-1]) * {"W": 7 / 365, "M": 1 / 12, "Y": 1.0}[label[-1]]


def shifted_curve(ci, shift_bp):
    """Curve with every quote moved by shift_bp(tenor in years)."""
    ins = [replace(s, quote=s.quote + shift_bp(tenor_years(s.label)) / 1e4) for s in ci.instruments]
    return bootstrap(ins, ci.knots, ci.constraints, cutoff=ci.cutoff)


def three_pm_shift(weight: float = 1.0):
    icvs = {s.label: s.quote for s in swaps("ois")}
    t = [tenor_years(k) for k in read_oas1()]
    d = [1e4 * (v - icvs[k]) for k, v in read_oas1().items()]
    return lambda x: weight * float(np.interp(x, t, d))


def implied_1y(price: str) -> float:
    """1Y SOFR OIS rate implied by SR3 Sep26-Sep27 at `price` (settlement_price or bid_price); forwards constant per contract."""
    T, P = [0.0], [1.0]
    for f in futures("futures_ois", price=price):
        growth = f.realized_growth if f.start < 0 else 1.0
        T.append(f.end)
        P.append(P[-1] * growth / (1 + f.quote * f.accrual))
    s, e = date(2027, 9, 15), date(2027, 12, 15)
    quote = (100 - md.read_sr3().set_index("ticker").loc["SFRU7", price] - SEP27_CONVEXITY_BP / 100) / 100
    T.append(year(e))
    P.append(P[-1] / (1 + quote * act360(s, e)))
    ois = next(w for w in swaps("ois") if w.label == "1Y")
    return ois.rate(np.exp(np.interp(ois.times, T, np.log(P))))


def stage_timing():
    ci, curve, bonds, cal = setup()
    names = [b.name for b, _ in bonds]
    icvs = {s.label: s.quote for s in swaps("ois")}
    rows = [{"quote": k, "icvs_pct": 100 * icvs[k], "oas1_3pm_pct": 100 * v, "oas1_minus_icvs_bp": 1e4 * (v - icvs[k])}
            for k, v in read_oas1().items()]
    for price in ("settlement_price", "bid_price"):
        r = implied_1y(price)
        rows.append({"quote": f"1Y implied by SR3, {price}", "implied_pct": 100 * r,
                     "implied_minus_icvs_bp": 1e4 * (r - icvs["1Y"]), "implied_minus_oas1_bp": 1e4 * (r - read_oas1()["1Y"])})
    pd.DataFrame(rows).to_csv(RES / "curve_timing.csv", index=False, float_format="%.4f")
    cases = [("production", curve, cal)]
    shifts = [("3PM curve (OAS1)", three_pm_shift()), ("halfway to the 3PM curve", three_pm_shift(0.5))]
    shifts += [(f"all quotes {v:+.1f} bp", lambda x, v=v: v) for v in (-3.0, -3.5, -4.0)]
    for n, f in shifts:
        c = shifted_curve(ci, f)
        cases.append((n, c, calibrate(c, bonds[0][0].call_dates, END)))
    out = with_ranking(oas_table([(n, [(c, k.a, k.sigma, b, p["mid"]) for b, p in bonds]) for n, c, k in cases]), names)
    out.insert(1, "sigma_bp", [1e4 * k.sigma for *_, k in cases])
    out.insert(1, "a", [k.a for *_, k in cases])
    out.to_csv(RES / "oas_timing.csv", index=False, float_format="%.4f")
    print(pd.read_csv(RES / "curve_timing.csv").to_string(index=False), "\n\n", out.round(2).to_string(index=False), "\n")


# -- uncertainty ---------------------------------------------------------------------------------
def moneyness_bp(model, bond) -> float:
    first = coterminal_swaptions([bond.call_dates[0]], bond.coupon_dates[-1])[0]
    return 1e4 * (bond.coupon - first.forward_rate(model))


def stage_uncertainty():
    ci, curve, bonds, cal = setup()
    names, sws = [b.name for b, _ in bonds], cal.swaptions
    hw = HullWhite(curve, cal.a, cal.sigma)
    money = [moneyness_bp(hw, b) for b, _ in bonds]
    row = lambda c, a, sig, side="mid": [(c, a, s, b, p[side]) for (b, p), s in zip(bonds, sig)]
    flat = lambda s: [s] * len(bonds)
    sigma_at = lambda v: calibrate_sigma(curve, cal.a, [replace(w, market_vol=w.market_vol + v / 1e4) for w in sws]).sigma
    skew = lambda v: [sigma_at(v * m / money[0]) for m in money]
    srch = row(curve, cal.a, flat(cal.sigma))
    srch[0] = (*srch[0][:4], load_deep_dive()[1]["srch_mid"])
    rmse = cal.rmse_bp / 1e4
    pm = shifted_curve(ci, three_pm_shift())
    cases = [("base", "production", row(curve, cal.a, flat(cal.sigma))),
             ("market", "all bonds at the bid", row(curve, cal.a, flat(cal.sigma), "bid")),
             ("market", "all bonds at the ask", row(curve, cal.a, flat(cal.sigma), "ask")),
             ("market", "SRCH mid for FHLB 5 09/28/29", srch)]
    cases += [("model", f"a = {a:.2f}, sigma recalibrated", row(curve, a, flat(calibrate_sigma(curve, a, sws).sigma))) for a in (0.03, 0.10)]
    cases += [("model", f"sigma {n} calibration RMSE", row(curve, cal.a, flat(cal.sigma + k * rmse))) for n, k in (("-", -1), ("+", 1))]
    cases += [("directional", f"skew {v:+.1f} bp", row(curve, cal.a, skew(v))) for v in SKEWS_BP]
    cases += [("directional", f"3PM curve and skew {v:+.1f} bp", row(pm, cal.a, skew(v))) for v in (SKEWS_BP[0], SKEWS_BP[-1])]
    out = oas_table([(n, js) for _, n, js in cases])
    out.insert(0, "class", [c for c, *_ in cases])
    base = out.loc[0, names].astype(float)

    extra = []
    t = pd.read_csv(RES / "oas_timing.csv").set_index("case")
    extra.append({"class": "directional", "case": "3PM curve", **t.loc["3PM curve (OAS1)", names]})
    c = pd.read_csv(RES / "call_behaviour.csv")
    c = c[c["rule"] != "base"].pivot(index=["rule", "value"], columns="bond", values="change_bp")
    extra += [{"class": "directional", "case": f"call rule: {r} {v:g}", **(base + c.loc[(r, v), names])} for r, v in c.index]
    out = with_ranking(pd.concat([out, pd.DataFrame(extra)], ignore_index=True), names)
    out["change_first_bond_bp"] = out[names[0]] - base[names[0]]
    out["order"] = out["class"].map({"base": 0, "market": 1, "model": 2, "directional": 3})
    out = out.sort_values("order", kind="stable").drop(columns="order")
    out.to_csv(RES / "oas_uncertainty.csv", index=False, float_format="%.4f")
    print("moneyness", np.round(money, 1), "\n", out.round(2).to_string(index=False))


STAGES = {"definition": stage_definition, "benchmark": stage_benchmark, "timing": stage_timing, "uncertainty": stage_uncertainty}

if __name__ == "__main__":
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] not in STAGES):
        sys.exit(__doc__)
    for name in sys.argv[1:] or STAGES:
        STAGES[name]()
