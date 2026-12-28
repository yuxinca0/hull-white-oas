"""What a clean price of FHLB 5 09/28/29 means: spread, risk, swap hedge and value against comparable bonds.

Usage:
  python scripts/price_bond.py                          BVAL mid price, USD 10 million face
  python scripts/price_bond.py --clean 99.25 --face 5   any quote; face in USD million

Definitions:
- risk: zero rates +-25 bp, at a fixed OAS and sigma; vega per +1 bp of the Hull-White sigma.
- hedge: pay-fixed SOFR swaps of 1, 2 and 3 years that offset the three key-rate DV01s.
- value: the line of OAS on moneyness through five FHLB callables (scripts/pricing_analysis.py). The quote is rich
  when it is above the price on that line, cheap when it is below, and in line when the gap is smaller than the
  largest error of the line when it prices each comparable from the other four.
Prints only; writes no files. Takes about 15 seconds.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pricing_analysis import bond_job, clean_price, leave_one_out, line_estimate

from hwoas.config import TRADE_DATE
from hwoas.model.hull_white import HullWhite
from hwoas.pricing.bonds import SETTLEMENT, load_extended_peers
from hwoas.pricing.callable_bond import OASResult, model_dirty_price, solve_oas, solve_z_spread
from hwoas.pricing.risk import KEYS, BondRisk, ParSwap, bond_risk, hedge_ratios, key_rate_dv01s, vega
from hwoas.study import Study, load_study

AXIS = "moneyness_bp"
OAS_RANGE_BP = (400, -150)      # quotes outside this range are refused as typing errors


@dataclass(frozen=True)
class Value:
    """The quote against the line through the comparable bonds."""
    fair_oas_bp: float
    fair_price: float         # clean
    largest_miss: float       # price points, leave-one-out over the comparables

    def verdict(self, clean: float) -> str:
        gap = clean - self.fair_price
        if abs(gap) <= self.largest_miss:
            return "in line"
        return "rich" if gap > 0 else "cheap"


@dataclass(frozen=True)
class Report:
    clean: float
    accrued: float
    spread: OASResult
    z_spread_bp: float
    risk: BondRisk
    vega: float               # price points per +1 bp of sigma
    hedge: np.ndarray         # pay-fixed notional per unit of face, one per key tenor
    value: Value


def swap_hedge(study: Study, spread: float) -> np.ndarray:
    curve, a, sigma = study.curve, study.cal.a, study.cal.sigma
    bond_dv01s = key_rate_dv01s(lambda c: model_dirty_price(HullWhite(c, a, sigma), study.bond, spread), curve)
    swap_dv01s = np.column_stack([key_rate_dv01s(ParSwap.at_par(curve, n).fixed_leg, curve) for n in KEYS])
    return hedge_ratios(bond_dv01s, swap_dv01s)


def value_against_comparables(study: Study) -> Value:
    """Price of the bond from its comparables; the bond's own price does not affect it."""
    curve, a, sigma, bonds = study.curve, study.cal.a, study.cal.sigma, study.bonds + load_extended_peers()
    names = [b.name for b, _ in bonds]
    with ProcessPoolExecutor() as ex:
        table = pd.DataFrame(list(ex.map(bond_job, [(curve, a, sigma, b, p["mid"]) for b, p in bonds])), index=names)
    oas = line_estimate(table, AXIS, names[0], names[1:])[2]
    errors = leave_one_out(curve, a, sigma, bonds, table).query("axis == @AXIS")["price_error"]
    return Value(oas, clean_price(curve, a, sigma, study.bond, oas), errors.abs().max())


def analyse(study: Study, clean: float) -> Report:
    bond, model = study.bond, study.model
    spread = solve_oas(model, bond, clean)
    s = spread.oas_bp / 1e4
    return Report(clean, bond.accrued(SETTLEMENT), spread, solve_z_spread(model, bond, clean), bond_risk(model, bond, s),
                  vega(model, bond, s), swap_hedge(study, s), value_against_comparables(study))


def render(study: Study, r: Report, face_mm: float) -> str:
    usd = face_mm * 1e6 / 100                    # USD per price point
    quote, oas, gap = study.prices, r.spread.oas_bp, r.clean - r.value.fair_price
    hedge = "   ".join(f"{int(k)}Y ${x * face_mm:.1f} mm" for k, x in zip(KEYS, r.hedge))
    return f"""\
{study.bond.name}    trade {TRADE_DATE}, settle {SETTLEMENT}

Price      clean {r.clean:.4f}   accrued {r.accrued:.4f}   dirty {r.clean + r.accrued:.4f}
           BVAL {quote['bid']:.3f} / {quote['ask']:.3f}

Spread     OAS {oas:.1f} bp   Z-spread {r.z_spread_bp:.1f} bp   option cost {r.z_spread_bp - oas:.1f} bp

Risk       duration {r.risk.duration:.2f}   convexity {r.risk.convexity:.1f}
{f'USD {face_mm:g} mm':<10} DV01 ${r.risk.dv01 * usd:,.0f} per bp   vega {'-' if r.vega < 0 else ''}${abs(r.vega) * usd:,.0f} per bp of vol

Hedge      pay fixed: {hedge}

Value      comparables imply OAS {r.value.fair_oas_bp:.1f} bp, price {r.value.fair_price:.3f}
           quote is {r.value.verdict(r.clean)}: {gap:+.3f} in price, {oas - r.value.fair_oas_bp:+.1f} bp in OAS
           largest miss of the line on the comparables: {r.value.largest_miss:.3f}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean", type=float, help="clean price per 100 (default: BVAL mid)")
    parser.add_argument("--face", type=float, default=10.0, help="face amount in USD million (default: 10)")
    args = parser.parse_args()
    if args.face <= 0:
        parser.error("--face must be positive")
    study = load_study()
    clean = study.prices["hp_mid"] if args.clean is None else args.clean
    low, high = (clean_price(study.curve, study.cal.a, study.cal.sigma, study.bond, bp) for bp in OAS_RANGE_BP)
    if not low < clean < high:
        parser.error(f"--clean must be between {low:.2f} and {high:.2f} (OAS from {OAS_RANGE_BP[0]} to {OAS_RANGE_BP[1]} bp)")
    print(render(study, analyse(study, clean), args.face))


if __name__ == "__main__":
    main()
