"""Fixed-rate callable agency bond: cash flows and call schedule in curve time."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from hwoas.curve.sofr_curve import SETTLE, year
from hwoas.dates import add_business_days
from hwoas.marketdata.sofr import BLOOMBERG


def days_30_360(d0: date, d1: date) -> int:
    """30/360 (US bond basis) day count."""
    D0, D1 = min(d0.day, 30), d1.day
    if D0 == 30 and D1 == 31:
        D1 = 30
    return 360 * (d1.year - d0.year) + 30 * (d1.month - d0.month) + (D1 - D0)


@dataclass
class CallableBond:
    name: str
    coupon: float                 # annual, decimal
    coupon_dates: list            # unadjusted coupon dates, ascending (last = maturity)
    accrual_start: date
    call_dates: list              # callable at par on these dates
    call_price: float = 100.0

    def accrued(self, d: date) -> float:
        """Accrued interest per 100 face on date d (30/360)."""
        prev = max([self.accrual_start] + [c for c in self.coupon_dates if c <= d])
        return 100.0 * self.coupon * days_30_360(prev, d) / 360.0

    def cashflows(self):
        """(dates, amounts per 100 face): semiannual coupons, principal at maturity."""
        amt = [100.0 * self.coupon / 2.0] * len(self.coupon_dates)
        amt[-1] += 100.0
        return self.coupon_dates, np.array(amt)


def load_deep_dive() -> tuple[CallableBond, dict]:
    """FHLB 5 09/28/29 (3130BCAL7) and its 2026-11-23 BVAL prices."""
    df = pd.read_csv(BLOOMBERG / "fhlb_deep_dive_terms_2026-11-23.csv").set_index("field")["value"]
    d = lambda s: date.fromisoformat(s)
    maturity, first = d(df["maturity"]), d(df["first_coupon_date"])
    cds, c = [], first
    while c <= maturity:
        cds.append(c)
        c = date(c.year + (c.month + 6 - 1) // 12, (c.month + 6 - 1) % 12 + 1, c.day)
    bond = CallableBond(name=df["name"], coupon=float(df["coupon_pct"]) / 100, coupon_dates=cds,
                        accrual_start=d(df["interest_accrual_date"]),
                        call_dates=[d(x) for x in df["call_dates"].split(";")])
    prices = {"hp_mid": float(df["bval_mid_2026-11-23_hp"]), "srch_mid": float(df["bval_mid_2026-11-23_srch"]),
              "bid": float(df["bval_bid_2026-11-23"]), "ask": float(df["bval_ask_2026-11-23"])}
    return bond, prices


SETTLEMENT = add_business_days(SETTLE, 1)    # agency bonds settle T+1
