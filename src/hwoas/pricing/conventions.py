"""Street-convention yields and durations of a callable bond (yield to maturity, to each call, to worst).

Price-yield relation (semiannual compounding, 30/360 periods from settlement):
    P = sum_i CF_i (1 + y/2)^(-n_i),   n_i = D_30/360(settlement, t_i) / 180.
Modified duration: D = -(1/P) dP/dy = (1/P) sum_i (n_i / 2) CF_i (1 + y/2)^(-n_i - 1).
"""

from __future__ import annotations

from datetime import date

import numpy as np

from hwoas.numerics.roots import brent
from hwoas.pricing.bonds import SETTLEMENT, CallableBond, days_30_360

XTOL = 1e-12


def flows_to(bond: CallableBond, end: date) -> tuple[np.ndarray, np.ndarray]:
    """Cash flows after settlement if the bond is redeemed at par on `end` (a call date or maturity):
    coupons paid up to `end`, plus par and, off a coupon date, accrued interest on `end`."""
    dates, amt = bond.cashflows()
    cpn = {d: a - (100.0 if d == dates[-1] else 0.0) for d, a in zip(dates, amt)}
    out = [(d, c) for d, c in cpn.items() if SETTLEMENT < d <= end]
    redeem = bond.call_price + (0.0 if end in cpn else bond.accrued(end))
    if out and out[-1][0] == end:
        out[-1] = (end, out[-1][1] + redeem)
    else:
        out.append((end, redeem))
    n = np.array([days_30_360(SETTLEMENT, d) / 180.0 for d, _ in out])
    return n, np.array([c for _, c in out])


def price_from_yield(n: np.ndarray, cf: np.ndarray, y: float) -> float:
    return float(np.sum(cf * (1.0 + y / 2.0) ** (-n)))


def yield_from_price(n: np.ndarray, cf: np.ndarray, dirty: float) -> float:
    return brent(lambda y: price_from_yield(n, cf, y) - dirty, -0.5, 1.0, xtol=XTOL)


def modified_duration(n: np.ndarray, cf: np.ndarray, y: float) -> float:
    return float(np.sum(n / 2.0 * cf * (1.0 + y / 2.0) ** (-n - 1.0)) / price_from_yield(n, cf, y))


def yield_to_worst(bond: CallableBond, dirty: float) -> tuple[date, float, float]:
    """(worst date, yield, modified duration) over every call date and maturity: the lowest yield."""
    best = None
    for end in [c for c in bond.call_dates if c > SETTLEMENT] + [bond.coupon_dates[-1]]:
        n, cf = flows_to(bond, end)
        y = yield_from_price(n, cf, dirty)
        if best is None or y < best[1]:
            best = (end, y, modified_duration(n, cf, y))
    return best
