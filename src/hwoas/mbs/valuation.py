"""OAS of the TBA and of a pool, and the pay-up of the pool at the TBA's OAS.

    price(oas) = 100 E[ sum_k C_k D(t_k) exp(-oas (t_k - t_s)) ] / P(0, t_s) - accrued,     t_s = settlement
    TBA OAS    : price of the TBA = market
    pay-up     : pool price at the TBA's OAS - TBA price, in 1/32
    OAS gap    : OAS of the pool at its own market price - TBA OAS
Mortgage rate on a path = today's rate + beta2 (2Y swap - today's) + beta10 (10Y swap - today's).
Both securities use the same paths. Each randomization gives its own OAS and pay-up; the mean and the standard error
are taken across randomizations.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from hwoas.curve.base import DiscountCurve
from hwoas.mbs.passthrough import CashFlows, Collateral, cash_flows
from hwoas.mbs.prepayment import PrepaymentModel
from hwoas.mbs.rates import RatePaths, draw_shocks, rate_paths, sobol_normals, spot_swap_rate
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.roots import brent


@dataclass(frozen=True)
class Market:
    """Everything observed on the trade date, apart from the curve."""
    settle: float                # settlement, years from the trade date
    first_payment: float         # first cash flow the buyer receives, years
    accrued_days: int            # 30/360
    mortgage_rate: float         # percent
    history: np.ndarray          # past monthly mortgage rates, percent, oldest first
    first_month: int             # calendar month of the first prepayment month, 0 = January


@dataclass(frozen=True)
class Setup:
    """One complete set of assumptions."""
    curve: DiscountCurve
    a: float
    sigma: float
    market: Market
    prepayment: PrepaymentModel
    tba: Collateral
    pool: Collateral
    beta2: float = 0.0
    beta10: float = 1.0
    n_paths: int = 1024
    base_swap: dict[int, float] = field(default_factory=dict)      # today's swap rates before any bump; empty = from `curve`

    @property
    def times(self) -> np.ndarray:
        n = max(self.tba.wam, self.pool.wam)
        return np.r_[0.0, self.market.first_payment + np.arange(n) / 12]


@dataclass(frozen=True)
class Pricer:
    """Cash flows of one security on one set of paths, ready to be discounted at any OAS."""
    flows: CashFlows
    paths: RatePaths
    settle: float
    settle_df: float
    accrued: float

    def clean(self, oas: float) -> float:
        weight = np.exp(-oas * (self.paths.times - self.settle))
        return float(100 * np.mean((self.flows.cash * self.paths.discount) @ weight) / self.settle_df - self.accrued)

    def oas(self, clean_price: float) -> float:
        return brent(lambda s: self.clean(s) - clean_price, -0.10, 0.15, xtol=1e-10)


def pricers(setup: Setup, seed: int, rate_shift: float = 0.0) -> tuple[Pricer, Pricer]:
    """TBA and pool on the paths of one randomization. `rate_shift` moves the mortgage rate only (percent)."""
    t = setup.times
    model = HullWhite(setup.curve, setup.a, setup.sigma)
    shocks = draw_shocks(setup.a, setup.sigma, t, sobol_normals(setup.n_paths, len(t) - 1, seed))
    paths = rate_paths(model, shocks)
    base = setup.base_swap or {n: spot_swap_rate(setup.curve, n) for n in (2, 10)}
    m = setup.market
    mortgage = m.mortgage_rate + rate_shift + 100 * (setup.beta10 * (paths.swap[10] - base[10]) + setup.beta2 * (paths.swap[2] - base[2]))
    settle_df = float(setup.curve.df(np.array([m.settle]))[0])
    return tuple(Pricer(cash_flows(c, setup.prepayment, mortgage, m.history, m.first_month), paths, m.settle, settle_df,
                        c.coupon * m.accrued_days / 360) for c in (setup.tba, setup.pool))


@dataclass(frozen=True)
class Estimate:
    mean: float
    se: float

    @classmethod
    def of(cls, values: Sequence[float]) -> Estimate:
        v = np.asarray(values, dtype=float)
        return cls(float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))))


@dataclass(frozen=True)
class PayUp:
    tba_oas: Estimate        # bp
    pool_oas: Estimate       # bp, at the pool's market price
    oas_gap: Estimate        # bp
    pay_up: Estimate         # 1/32, at the TBA's OAS


def pay_up_once(setup: Setup, seed: int) -> tuple[float, float, float, float]:
    tba, pool = pricers(setup, seed)
    s0, s1 = tba.oas(setup.tba.price), pool.oas(setup.pool.price)
    return 1e4 * s0, 1e4 * s1, 1e4 * (s1 - s0), 32 * (pool.clean(s0) - tba.clean(s0))


def pay_up(setup: Setup, seeds: Sequence[int] = range(10)) -> PayUp:
    return PayUp(*(Estimate.of(v) for v in zip(*(pay_up_once(setup, s) for s in seeds))))


def parallel(function: Callable, *arguments: Sequence) -> list:
    """map() over processes; every randomization is independent."""
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        return list(pool.map(function, *arguments))
