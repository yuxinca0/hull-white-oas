"""Rate risk of a callable bond and its swap hedge, by bump and reprice.

Zero rates are moved up and down by the same number of basis points, the bond is repriced at a fixed OAS and a
fixed sigma, and the prices are combined in central differences. With P-, P and P+ the dirty prices per 100 after
a move of -bp, 0 and +bp, and h = bp / 10,000:

    DV01                 (P- - P+) / (2 bp)              price points lost per +1 bp
    effective duration   (P- - P+) / (2 h P)             years
    effective convexity  (P- + P+ - 2 P) / (h^2 P)

Key-rate DV01s move the zero curve at one key tenor only, with a triangular weight. The weights of all key tenors
add up to 1 at every maturity, so the key-rate moves add up to the parallel move.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from hwoas.curve.base import DiscountCurve
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.linalg import lu_factor, lu_solve
from hwoas.pricing.bonds import CallableBond
from hwoas.pricing.callable_bond import model_dirty_price

KEYS = (1.0, 2.0, 3.0)      # key tenors and maturities of the hedge swaps, years


# -- central differences ---------------------------------------------------------------------------
def dv01(down: float, up: float, bp: float) -> float:
    return (down - up) / (2 * bp)


def effective_duration(down: float, base: float, up: float, bp: float) -> float:
    return (down - up) / (2 * bp / 1e4 * base)


def effective_convexity(down: float, base: float, up: float, bp: float) -> float:
    return (down + up - 2 * base) / ((bp / 1e4) ** 2 * base)


# -- curve moves -----------------------------------------------------------------------------------
class BumpedCurve:
    """Curve with zero rates raised by bp * w(t); w = 1 (key None) or the triangular weight of one key tenor."""

    def __init__(self, base: DiscountCurve, bp: float, key: float | None = None) -> None:
        self.base, self.d, self.key = base, bp / 1e4, key

    def df(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        w = 1.0 if self.key is None else np.interp(t, KEYS, [float(k == self.key) for k in KEYS])
        return self.base.df(t) * np.exp(-self.d * w * t)


# -- bond ------------------------------------------------------------------------------------------
def bumped_price(model: HullWhite, bond: CallableBond, spread: float, bp: float, key: float | None = None,
                 callable_: bool = True) -> float:
    """Dirty price after moving the curve of `model` by `bp`; `spread` is the OAS as a decimal."""
    moved = HullWhite(BumpedCurve(model.curve, bp, key), model.a, model.sigma)
    return model_dirty_price(moved, bond, spread, callable_)


@dataclass(frozen=True)
class BondRisk:
    price: float         # dirty, per 100
    duration: float      # effective, years
    convexity: float     # effective
    dv01: float          # price points per bp


def bond_risk(model: HullWhite, bond: CallableBond, spread: float, callable_: bool = True, bp: float = 25.0) -> BondRisk:
    """Parallel-move risk at a fixed OAS. `callable_=False` gives the same bond without the call."""
    down, base, up = (bumped_price(model, bond, spread, move, callable_=callable_) for move in (-bp, 0.0, bp))
    return BondRisk(base, effective_duration(down, base, up, bp), effective_convexity(down, base, up, bp), dv01(down, up, bp))


def key_rate_dv01s(price: Callable[[DiscountCurve], float], curve: DiscountCurve, bp: float = 10.0) -> np.ndarray:
    """DV01 to each key tenor of anything that `price(curve)` can value."""
    return np.array([dv01(price(BumpedCurve(curve, -bp, k)), price(BumpedCurve(curve, bp, k)), bp) for k in KEYS])


def vega(model: HullWhite, bond: CallableBond, spread: float) -> float:
    """Price points per +1 bp of sigma, at a fixed OAS."""
    up, down = (model_dirty_price(HullWhite(model.curve, model.a, model.sigma + d), bond, spread) for d in (1e-4, -1e-4))
    return (up - down) / 2


# -- hedge -----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ParSwap:
    """Annual SOFR swap struck at par on `curve`, whole years to maturity, notional 100."""
    years: int
    rate: float

    @classmethod
    def at_par(cls, curve: DiscountCurve, years: float) -> ParSwap:
        t = np.arange(1, int(years) + 1)
        return cls(int(years), float((1 - curve.df(years)) / curve.df(t).sum()))

    def fixed_leg(self, curve: DiscountCurve) -> float:
        """Fixed coupons plus 100 at maturity. Its DV01 is what the payer of fixed gains per +1 bp."""
        t = np.arange(1, self.years + 1)
        return 100 * float(self.rate * curve.df(t).sum() + curve.df(self.years))

    def pay_fixed_value(self, curve: DiscountCurve) -> float:
        return 100 - self.fixed_leg(curve)


def hedge_ratios(bond_dv01s: np.ndarray, swap_dv01s: np.ndarray) -> np.ndarray:
    """Pay-fixed swap notionals per unit of bond face that offset every key-rate DV01 of the bond.

    swap_dv01s[i, j]: DV01 of the fixed leg of swap j to key tenor i.
    """
    return lu_solve(lu_factor(swap_dv01s), bond_dv01s)
