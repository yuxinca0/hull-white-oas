"""Tests for hwoas.pricing (Crank-Nicolson PDE, callable bond, OAS).

V2 known answers: zero-coupon bond = curve P(0,T); bullet bond = sum of discounted cash
flows; European option on the coupon bond = Jamshidian closed form; a bond with one call
date = bullet - that option. Convergence: errors fall at second order under grid refinement.
"""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs, futures_inputs, year
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.linalg import solve_tridiagonal
from hwoas.pricing import pde
from hwoas.pricing.bonds import SETTLEMENT, days_30_360, load_deep_dive
from hwoas.pricing.callable_bond import bond_events, market_dirty_price, model_dirty_price, solve_oas, solve_z_spread
from hwoas.pricing.pde import Event, Grid, cashflow, issuer_call, solve

SIGMA, A = 0.012175, 0.03


@pytest.fixture(scope="module")
def hw():
    ci = formal_inputs()
    res = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    return HullWhite(res, A, SIGMA)


@pytest.fixture(scope="module")
def bond():
    return load_deep_dive()


def flows_after(bond, t_exp):
    dates, amt = bond.cashflows()
    t = np.array([year(d) for d in dates])
    keep = t > t_exp
    return t[keep], amt[keep]


def test_30_360():
    assert days_30_360(date(2026, 9, 28), date(2026, 11, 24)) == 56
    assert days_30_360(date(2027, 3, 28), date(2027, 9, 28)) == 180


@pytest.mark.bloomberg
def test_accrued_and_dirty_price(bond):
    b, p = bond
    assert SETTLEMENT == date(2026, 11, 24)
    assert b.accrued(SETTLEMENT) == pytest.approx(5.0 * 56 / 360)
    assert market_dirty_price(b, p["hp_mid"]) == pytest.approx(99.3805 + 0.777777777778)


@pytest.mark.bloomberg
def test_zero_coupon_bond_matches_curve(hw):
    T = year(date(2029, 9, 28))
    assert solve(hw, [cashflow(T, 1.0)]) == pytest.approx(float(hw.P0(T)), abs=1e-8)


@pytest.mark.bloomberg
def test_bullet_bond_matches_discounted_cash_flows(hw, bond):
    b, _ = bond
    dates, amt = b.cashflows()
    closed = sum(a * float(hw.P0(year(d))) for d, a in zip(dates, amt))
    pde = solve(hw, [cashflow(year(d), a) for d, a in zip(dates, amt)])
    assert pde == pytest.approx(closed, abs=1e-6)


def european_events(bond, t_exp, strike, call=True):
    t, c = flows_after(bond, t_exp)
    payoff = (lambda V, x: np.maximum(V - strike, 0.0)) if call else (lambda V, x: np.maximum(strike - V, 0.0))
    return [cashflow(ti, ci) for ti, ci in zip(t, c)] + [Event(t_exp, payoff, kink=True)]


@pytest.mark.bloomberg
@pytest.mark.parametrize("call", [True, False])
def test_european_coupon_bond_option_matches_jamshidian(hw, bond, call):
    b, _ = bond
    t_exp = year(date(2027, 9, 28))                 # first call date, after that coupon
    t, c = flows_after(b, t_exp)
    closed = hw.coupon_bond_option(t_exp, t, c, 100.0, call=call)
    pde = solve(hw, european_events(b, t_exp, 100.0, call))
    assert pde == pytest.approx(closed, abs=1e-4)   # default grid; error ~3e-5 per 100


@pytest.mark.bloomberg
def test_one_call_date_equals_bullet_minus_call_option(hw, bond):
    b, _ = bond
    d = date(2027, 9, 28)
    t_exp = year(d)
    dates, amt = b.cashflows()
    events = [cashflow(year(x), a) for x, a in zip(dates, amt) if x != d]
    events.append(issuer_call(t_exp, 100.0, coupon=2.5))
    callable_ = solve(hw, events)
    bullet = sum(a * float(hw.P0(year(x))) for x, a in zip(dates, amt))
    t, c = flows_after(b, t_exp)
    option = hw.coupon_bond_option(t_exp, t, c, 100.0, call=True)
    assert callable_ == pytest.approx(bullet - option, abs=1e-4)


@pytest.mark.bloomberg
def test_one_call_date_with_notice_matches_closed_form(hw, bond):
    """One call date t_c decided at t_n < t_c. The issuer holds an option, expiry t_n, to exchange 100 paid at
    t_c for the later flows. P(t_n,t_i|x) / P(t_n,t_c|x) falls in x, so Jamshidian's split applies: calls on
    P(.,t_i) struck at K_i units of P(.,t_c), each priced by Black's formula."""
    b = replace(bond[0], call_dates=[date(2027, 9, 28)])
    tn, tc = year(date(2027, 9, 21)), year(date(2027, 9, 28))
    t, c = flows_after(b, tc)
    ratio = lambda x: hw.zcb(tn, t, x) / hw.zcb(tn, tc, x)
    K = ratio(brentq(lambda x: c @ ratio(x) - 100.0, -0.2, 0.2, xtol=1e-14))
    sd = np.sqrt(hw.y(tn)) * (hw.G(tn, t) - hw.G(tn, tc))
    P, Pc = hw.P0(t), float(hw.P0(tc))
    h = np.log(P / (K * Pc)) / sd + 0.5 * sd
    option = float(c @ (P * ndtr(h) - K * Pc * ndtr(h - sd)))
    dates, amt = b.cashflows()
    bullet = sum(a * float(hw.P0(year(d))) for d, a in zip(dates, amt))
    errs = [abs(solve(hw, bond_events(hw, b, 0.0), grid=g) - (bullet - option))
            for g in (Grid(m=100, dt_max=1 / 24), Grid(m=200, dt_max=1 / 48), Grid())]
    assert errs[-1] < 1e-4
    assert errs[0] / errs[1] > 3                       # about 4 at second order


@pytest.mark.bloomberg
def test_notice_dates(bond):
    b, _ = bond
    assert b.notice_days == 5
    assert [b.notice_date(d) for d in b.call_dates] == [
        date(2027, 9, 21), date(2027, 12, 21), date(2028, 3, 21), date(2028, 6, 21),
        date(2028, 9, 21), date(2028, 12, 20), date(2029, 3, 21), date(2029, 6, 21)]


@pytest.mark.bloomberg
@pytest.mark.slow
def test_zero_notice_reproduces_v1_oas(bond):
    """notice_days = 0 on the futures curve is tag v1.0-callable-bond (23.2374 bp at sigma 121.754 bp)."""
    b, p = bond
    ci = futures_inputs()
    m = HullWhite(bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff), A, 0.01217540)
    assert solve_oas(m, replace(b, notice_days=0), p["hp_mid"]).oas_bp == pytest.approx(23.2374, abs=2e-3)


@pytest.mark.bloomberg
@pytest.mark.slow
def test_oas_rises_with_notice(hw, bond):
    """Longer notice = the issuer decides with less information, so the option is worth less."""
    b, p = bond
    g = Grid(m=200, dt_max=2 / 365)
    oas = [solve_oas(hw, replace(b, notice_days=n), p["hp_mid"], g).oas_bp for n in (0, 5, 10)]
    assert oas[0] < oas[1] < oas[2]


@pytest.mark.bloomberg
def test_second_order_convergence(hw, bond):
    """Error vs the Jamshidian price falls ~4x each time dx and dt are halved."""
    b, _ = bond
    t_exp = year(date(2027, 9, 28))
    t, c = flows_after(b, t_exp)
    exact = hw.coupon_bond_option(t_exp, t, c, 100.0, call=True)
    errs = []
    for m, dt in [(50, 1 / 12), (100, 1 / 24), (200, 1 / 48)]:
        errs.append(abs(solve(hw, european_events(b, t_exp, 100.0), grid=Grid(m=m, dt_max=dt)) - exact))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert orders.min() > 1.7


@pytest.mark.bloomberg
def test_price_matches_the_project_tridiagonal_solver(hw, bond, monkeypatch):
    """Same price with the project's LU without pivoting in place of SciPy's banded solver."""
    g, events = Grid(m=200, dt_max=2 / 365), bond_events(hw, bond[0], 0.0)
    scipy_price = solve(hw, events, grid=g)
    calls = []

    def project_solver(_, bands, rhs):
        calls.append(1)
        return solve_tridiagonal(bands[2, :-1], bands[1], bands[0, 1:], rhs)

    monkeypatch.setattr(pde, "solve_banded", project_solver)
    assert solve(hw, events, grid=g) == pytest.approx(scipy_price, abs=1e-10)
    assert calls


@pytest.mark.bloomberg
def test_implicit_euler_is_first_order(hw):
    """theta = 1 on a zero-coupon bond: the error halves with dt; Crank-Nicolson is far more accurate."""
    T = year(date(2029, 9, 28))
    grids = [Grid(m=200, dt_max=1 / 12, theta=1.0), Grid(m=200, dt_max=1 / 24, theta=1.0), Grid(m=200, dt_max=1 / 24)]
    euler, euler_half, cn = (abs(solve(hw, [cashflow(T, 100.0)], grid=g) - 100 * float(hw.P0(T))) for g in grids)
    assert euler / euler_half == pytest.approx(2.0, abs=0.1)
    assert cn < euler_half / 50


@pytest.mark.bloomberg
def test_observer_sees_every_step_and_event(hw, bond):
    """Backward in time; the last observed value at x = 0 is the price; observing does not change it."""
    g, events, seen = Grid(m=100, dt_max=1 / 12), bond_events(hw, bond[0], 0.0), []
    price = solve(hw, events, grid=g, observe=lambda t, x, V, event: seen.append((t, V[50], event)))
    times = [t for t, _, _ in seen]
    assert times == sorted(times, reverse=True) and times[-1] == 0.0
    assert [e for _, _, e in seen if e] == sorted(events, key=lambda e: e.t)[::-1]
    assert seen[-1][1] == price == solve(hw, events, grid=g)


@pytest.mark.bloomberg
def test_callable_le_bullet_and_bermudan_ge_european(hw, bond):
    b, _ = bond
    callable_ = model_dirty_price(hw, b, 0.0, True)
    bullet = model_dirty_price(hw, b, 0.0, False)
    assert callable_ < bullet
    # the issuer's Bermudan right is worth at least the single first-call European right
    t_exp = year(date(2027, 9, 28))
    t, c = flows_after(b, t_exp)
    euro = hw.coupon_bond_option(t_exp, t, c, 100.0, call=True) / float(hw.P0(year(SETTLEMENT)))
    assert bullet - callable_ >= euro - 1e-6


@pytest.mark.bloomberg
@pytest.mark.slow
def test_oas_reprices_market_price(hw, bond):
    b, p = bond
    r = solve_oas(hw, b, p["hp_mid"])
    assert model_dirty_price(hw, b, r.oas_bp / 1e4, True) == pytest.approx(market_dirty_price(b, p["hp_mid"]), abs=1e-6)
    assert 0 < r.oas_bp < 100
    assert r.option_value > 0


@pytest.mark.bloomberg
@pytest.mark.slow
def test_z_spread_matches_discounted_cash_flows(hw, bond):
    b, p = bond
    z = solve_z_spread(hw, b, p["hp_mid"]) / 1e4
    dates, amt = b.cashflows()
    closed = sum(a * float(hw.P0(year(d))) * np.exp(-z * year(d)) for d, a in zip(dates, amt))
    closed /= float(hw.P0(year(SETTLEMENT)))
    assert closed == pytest.approx(market_dirty_price(b, p["hp_mid"]), abs=1e-6)
    assert 1e4 * z > solve_oas(hw, b, p["hp_mid"]).oas_bp       # option cost > 0


@pytest.mark.bloomberg
def test_z_spread_matches_the_pde_without_the_call(hw, bond):
    """Second method: the PDE with the call removed, at the Z-spread from discounted cash flows."""
    b, p = bond
    z = solve_z_spread(hw, b, p["hp_mid"]) / 1e4
    assert model_dirty_price(hw, b, z, False) == pytest.approx(market_dirty_price(b, p["hp_mid"]), abs=1e-6)
