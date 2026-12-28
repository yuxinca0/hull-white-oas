"""Fixed-rate callable agency bond: cash flows and call schedule in curve time."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from hwoas.config import TRADE_DATE
from hwoas.dates import add_business_days, subtract_business_days
from hwoas.marketdata.sofr import BLOOMBERG

SETTLEMENT = add_business_days(TRADE_DATE, 1)    # agency bonds settle T+1
BVAL_HISTORY = BLOOMBERG / f"fhlb_bval_history_2026-10-30_{TRADE_DATE}.csv"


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
    coupon_dates: list[date]      # unadjusted coupon dates, ascending (last = maturity)
    accrual_start: date
    call_dates: list[date]        # callable at par on these dates
    call_price: float = 100.0
    notice_days: int = 0          # business days of notice before a call date (0 = decide on the call date)
    call_threshold: float = 0.0   # issuer calls only if it saves more than this (points per 100 face)

    def notice_date(self, call_date: date) -> date:
        """Last date on which the issuer can give notice of a call on `call_date`."""
        return subtract_business_days(call_date, self.notice_days)

    def accrued(self, d: date) -> float:
        """Accrued interest per 100 face on date d (30/360)."""
        prev = max([self.accrual_start] + [c for c in self.coupon_dates if c <= d])
        return 100.0 * self.coupon * days_30_360(prev, d) / 360.0

    def cashflows(self) -> tuple[list[date], np.ndarray]:
        """(dates, amounts per 100 face): each coupon = 100 * coupon * 30/360 accrual since the previous
        coupon date (= coupon / 2 for a full semiannual period; less for a short final period),
        principal at maturity."""
        prev = [self.accrual_start] + list(self.coupon_dates[:-1])
        amt = [100.0 * self.coupon * days_30_360(p, d) / 360.0 for p, d in zip(prev, self.coupon_dates)]
        amt[-1] += 100.0
        return self.coupon_dates, np.array(amt)


def semiannual_dates(first: date, maturity: date) -> list[date]:
    """Unadjusted coupon dates every 6 months from `first`; maturity is appended when it is off the
    cycle (short final period)."""
    cds, c = [], first
    while c <= maturity:
        cds.append(c)
        c = date(c.year + (c.month + 6 - 1) // 12, (c.month + 6 - 1) % 12 + 1, c.day)
    if cds[-1] != maturity:
        cds.append(maturity)
    return cds


def load_deep_dive() -> tuple[CallableBond, dict]:
    """FHLB 5 09/28/29 (3130BCAL7) and its BVAL prices on the trade date."""
    df = pd.read_csv(BLOOMBERG / f"fhlb_deep_dive_terms_{TRADE_DATE}.csv").set_index("field")["value"]
    cds = semiannual_dates(date.fromisoformat(df["first_coupon_date"]), date.fromisoformat(df["maturity"]))
    bond = CallableBond(name=df["name"], coupon=float(df["coupon_pct"]) / 100, coupon_dates=cds,
                        accrual_start=date.fromisoformat(df["interest_accrual_date"]),
                        call_dates=[date.fromisoformat(x) for x in df["call_dates"].split(";")],
                        notice_days=int(df["call_notice_business_days"]))
    prices = {"hp_mid": float(df[f"bval_mid_{TRADE_DATE}_hp"]), "srch_mid": float(df[f"bval_mid_{TRADE_DATE}_srch"]),
              "bid": float(df[f"bval_bid_{TRADE_DATE}"]), "ask": float(df[f"bval_ask_{TRADE_DATE}"])}
    return bond, prices


def _read_bonds(file: str) -> list[tuple[CallableBond, dict]]:
    """Bonds of one terms file with their CUSIP and BVAL bid, mid and ask on the trade date (HP)."""
    df = pd.read_csv(BLOOMBERG / file, dtype=str)
    out = []
    for _, r in df.iterrows():
        bond = CallableBond(name=r["name"], coupon=float(r["coupon_pct"]) / 100,
                            coupon_dates=semiannual_dates(date.fromisoformat(r["first_coupon_date"]), date.fromisoformat(r["maturity"])),
                            accrual_start=date.fromisoformat(r["interest_accrual_date"]),
                            call_dates=[date.fromisoformat(x) for x in r["call_dates"].split(";")],
                            notice_days=int(r["call_notice_business_days"]))
        bid, ask = float(r[f"bval_bid_{TRADE_DATE}"]), float(r[f"bval_ask_{TRADE_DATE}"])
        out.append((bond, {"cusip": r["cusip"], "bid": bid, "ask": ask, "mid": round((bid + ask) / 2, 6)}))
    return out


def load_peers() -> list[tuple[CallableBond, dict]]:
    """The three FHLB callables maturing within 3 months of the deep-dive bond."""
    return _read_bonds(f"fhlb_peers_{TRADE_DATE}.csv")


def load_extended_peers() -> list[tuple[CallableBond, dict]]:
    """The two FHLB callables maturing 4 to 6 months before the deep-dive bond."""
    return _read_bonds(f"fhlb_peers_extended_{TRADE_DATE}.csv")
