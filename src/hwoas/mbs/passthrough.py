"""Monthly cash flows of a pass-through, one representative loan per pool.

Month k = 1 is the first month whose payment belongs to the buyer. Per unit of balance:
    scheduled principal  r / ((1 + r)^(n - k + 1) - 1),   r = WAC / 12
    prepayment           SMM on the balance left after the scheduled payment
    investor receives    coupon / 12 on the opening balance, plus all principal
The difference between WAC and coupon (servicing and guarantee fee) is not paid to the investor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hwoas.mbs.prepayment import BURNOUT_MONTHS, PrepaymentModel


@dataclass(frozen=True)
class Collateral:
    name: str
    coupon: float        # percent
    wac: float           # percent
    wam: int             # months left
    wala: int            # loan age, months
    size: int            # loan-size class, see prepayment.py
    price: float         # clean market price per 100


@dataclass(frozen=True)
class CashFlows:
    cash: np.ndarray         # (paths, times); column 0 is today and is zero
    principal: np.ndarray    # (paths, times)
    smm: np.ndarray          # (paths, times)

    def cpr(self, months: int) -> float:
        """Average annual prepayment rate over the first `months`, percent."""
        left = np.prod(1 - self.smm[:, 1:months + 1], axis=1)
        return float(100 * (1 - np.mean(left) ** (12 / months)))

    def wal(self, times: np.ndarray, settle: float) -> float:
        """Average life in years from settlement."""
        p = self.principal.mean(axis=0)
        return float(p @ (times - settle) / p.sum())


def cash_flows(pool: Collateral, model: PrepaymentModel, mortgage_rate: np.ndarray, history: np.ndarray, first_month: int) -> CashFlows:
    """Cash flows of `pool` on every path.

    mortgage_rate : (paths, times), percent; column 0 is today, column k the k-th payment date
    history : past monthly average mortgage rates in percent, oldest first, last = month of the trade date
    first_month : calendar month of prepayment month k = 1 (0 = January), the month after the trade date
    """
    n, columns = mortgage_rate.shape
    cash, principal, smm = (np.zeros((n, columns)) for _ in range(3))
    balance = np.ones(n)
    r = pool.wac / 1200
    past = [np.full(n, max(pool.wac - h, 0.0)) for h in history[-min(BURNOUT_MONTHS, pool.wala):]]
    burn_sum = np.sum(past, axis=0)
    for k in range(1, min(columns - 1, pool.wam) + 1):
        incentive = pool.wac - _lagged_rate(mortgage_rate, history, k - model.lag)
        s = model.smm(incentive, burn_sum / len(past), pool.wala + k, (first_month + k - 1) % 12, pool.size)
        scheduled = r / ((1 + r) ** (pool.wam - k + 1) - 1) if k < pool.wam else 1.0
        paid = balance * (scheduled + (1 - scheduled) * s)
        cash[:, k] = balance * pool.coupon / 1200 + paid
        principal[:, k], smm[:, k] = paid, s
        balance = balance - paid
        past.append(np.maximum(incentive, 0.0))
        burn_sum = burn_sum + past[-1]
        if len(past) > BURNOUT_MONTHS:
            burn_sum = burn_sum - past.pop(0)
    return CashFlows(cash, principal, smm)


def _lagged_rate(rate: np.ndarray, history: np.ndarray, month: int) -> np.ndarray | float:
    """Mortgage rate of a month: 0 = trade month, 1 = next month, negative = history.

    Payment date k falls at the end of month k + 1, so month m >= 2 is column m - 1. Months 0 and 1 use today's rate.
    """
    return rate[:, max(month - 1, 0)] if month >= 0 else float(history[month - 1])
