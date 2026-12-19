"""Price a callable bond with the PDE and solve for its OAS."""

from __future__ import annotations

from dataclasses import dataclass

from hwoas.curve.sofr_curve import year
from hwoas.numerics.roots import illinois
from hwoas.pricing.bonds import SETTLEMENT, CallableBond
from hwoas.pricing.pde import Grid, cashflow, issuer_call, solve


def bond_events(bond: CallableBond, callable_: bool = True):
    dates, amounts = bond.cashflows()
    cf = {d: a for d, a in zip(dates, amounts)}
    events = []
    calls = set(bond.call_dates) if callable_ else set()
    for d in sorted(set(dates) | calls):
        if d in calls and d != dates[-1]:
            # called at par plus accrued; on a coupon date the coupon is paid either way
            coupon = cf.get(d, 0.0)
            strike = bond.call_price + (0.0 if d in cf else bond.accrued(d))
            events.append(issuer_call(year(d), strike, coupon))
        else:
            events.append(cashflow(year(d), cf[d]))
    return events


def model_dirty_price(model, bond: CallableBond, spread: float = 0.0, callable_: bool = True,
                      grid: Grid = Grid()) -> float:
    """Dirty price per 100 on the settlement date: PDE value at t = 0, carried to settlement."""
    pv0 = solve(model, bond_events(bond, callable_), spread, grid)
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


def solve_oas(model, bond: CallableBond, clean: float, grid: Grid = Grid()) -> OASResult:
    target = market_dirty_price(bond, clean)
    s = illinois(lambda s: model_dirty_price(model, bond, s, True, grid) - target, -0.02, 0.05, tol=1e-9)
    bullet = model_dirty_price(model, bond, s, False, grid)
    return OASResult(1e4 * s, clean, target, bullet, bullet - target)
