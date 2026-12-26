"""Price a callable bond with the PDE and solve for its OAS."""

from __future__ import annotations

from dataclasses import dataclass

from hwoas.curve.sofr_curve import year
from hwoas.numerics.roots import brent
from hwoas.pricing.bonds import SETTLEMENT, CallableBond
from hwoas.pricing.pde import Grid, cashflow, issuer_call, issuer_call_notice, solve


def bond_events(model, bond: CallableBond, spread: float, callable_: bool = True):
    """PDE events of the bond. With notice_days > 0 the call decision is taken on the notice date, against
    the redemption amount discounted from the call date at the model rate plus `spread`."""
    dates, amounts = bond.cashflows()
    cf = {d: a for d, a in zip(dates, amounts)}
    events = []
    calls = set(bond.call_dates) if callable_ else set()
    for d in sorted(set(dates) | calls):
        if d in calls and d != dates[-1]:
            # called at par plus accrued; on a coupon date the coupon is paid either way
            coupon = cf.get(d, 0.0)
            strike = bond.call_price + (0.0 if d in cf else bond.accrued(d))
            if bond.notice_days == 0:
                events.append(issuer_call(year(d), strike, coupon, bond.call_threshold))
            else:
                if coupon:
                    events.append(cashflow(year(d), coupon))
                events.append(issuer_call_notice(year(bond.notice_date(d)), year(d), strike + coupon,
                                                 model, spread, bond.call_threshold))
        else:
            events.append(cashflow(year(d), cf[d]))
    return events


def model_dirty_price(model, bond: CallableBond, spread: float = 0.0, callable_: bool = True,
                      grid: Grid = Grid()) -> float:
    """Dirty price per 100 on the settlement date: PDE value at t = 0, carried to settlement."""
    pv0 = solve(model, bond_events(model, bond, spread, callable_), spread, grid)
    return pv0 / float(model.P0(year(SETTLEMENT)))


def market_dirty_price(bond: CallableBond, clean: float) -> float:
    return clean + bond.accrued(SETTLEMENT)


@dataclass
class OASResult:
    oas_bp: float
    clean_price: float
    callable_price_at_oas: float     # dirty, = market dirty price
    bullet_price_at_oas: float       # dirty, same bond without the call
    option_value: float              # bullet - callable (points per 100)


XTOL = 1e-12      # Brent tolerance on the spread (decimal), i.e. 1e-8 bp


def solve_oas(model, bond: CallableBond, clean: float, grid: Grid = Grid()) -> OASResult:
    target = market_dirty_price(bond, clean)
    s = brent(lambda s: model_dirty_price(model, bond, s, True, grid) - target, -0.02, 0.05, xtol=XTOL)
    bullet = model_dirty_price(model, bond, s, False, grid)
    return OASResult(1e4 * s, clean, target, bullet, bullet - target)


def solve_z_spread(model, bond: CallableBond, clean: float, grid: Grid = Grid()) -> float:
    """Z-spread in bp: the constant spread s over the curve at which the bond without the call
    (cash flows discounted at P(0,t) e^{-s t}) reprices to the market dirty price."""
    target = market_dirty_price(bond, clean)
    s = brent(lambda s: model_dirty_price(model, bond, s, False, grid) - target, -0.02, 0.05, xtol=XTOL)
    return 1e4 * s
