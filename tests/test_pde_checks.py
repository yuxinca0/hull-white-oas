"""Edge values in the PDE solver, call rules, notice-date calibration and the stored results of scripts/checks/pde_checks.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pde_checks as pc
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from hwoas.curve.sofr_curve import year
from hwoas.model.calibration import model_normal_vol
from hwoas.pricing.callable_bond import bond_events
from hwoas.pricing.pde import Grid, cashflow, solve
from hwoas.study import load_study

ROOT = Path(__file__).resolve().parents[1]
COARSE = Grid(m=100, dt_max=4 / 365)


@pytest.fixture(scope="module")
def market():
    st = load_study()
    return st.curve, st.bond, st.prices["hp_mid"], st.cal, st.model


@pytest.mark.bloomberg
@pytest.mark.slow
def test_closed_form_edges_price_the_bullet(market):
    """Domain of only 1.5 standard deviations: exact edge values still give the discounted cash flows."""
    _, bond, _, _, hw = market
    dates, amounts = bond.cashflows()
    flows = [(year(d), a) for d, a in zip(dates, amounts)]
    edges = lambda t, x: np.array([sum(a * float(hw.zcb(t, T, z)) for T, a in flows if T > t + 1e-12) for z in x])
    exact = sum(a * float(hw.P0(T)) for T, a in flows)
    assert solve(hw, [cashflow(T, a) for T, a in flows], grid=Grid(m=100, n_sd=1.5), edges=edges) == pytest.approx(exact, abs=1e-5)


@pytest.mark.bloomberg
def test_edge_condition_does_not_matter_at_six_standard_deviations(market):
    _, bond, _, _, hw = market
    ev = bond_events(hw, bond, 0.002)
    g = Grid(m=200, dt_max=2 / 365)
    linear, closed = solve(hw, ev, 0.002, g), solve(hw, ev, 0.002, g, pc.closed_form_edges(hw, bond, 0.002))
    assert closed == pytest.approx(linear, abs=1e-9)


@pytest.mark.bloomberg
def test_jump_times_are_the_fomc_days_and_two_swap_knots(market):
    curve, bond, *_ = market
    t = pc.jump_times(curve, year(bond.coupon_dates[-1]))
    assert len(t) == 10 and t == sorted(t) and t[-1] < 3.0


@pytest.mark.bloomberg
def test_forward_start_vol_reduces_to_the_spot_start_formula(market):
    *_, cal, hw = market
    for w in cal.swaptions:
        assert pc.forward_start_normal_vol(hw, w.expiry, w.expiry, w.pay_times, w.taus) == pytest.approx(model_normal_vol(hw, w), rel=1e-5)


@pytest.mark.bloomberg
def test_forward_start_vol_matches_scipy_quad(market):
    """Benchmark: the payoff is zero below its kink z*, so quad integrates the smooth part from z* on."""
    *_, cal, hw = market
    w = cal.swaptions[0]
    t = w.expiry - 7 / 365
    A = float(w.taus @ hw.P0(w.pay_times))
    K = float(hw.P0(w.expiry) - hw.P0(w.pay_times[-1])) / A
    sd = np.sqrt(hw.y(t))
    swap = lambda z: float(hw.zcb(t, w.expiry, z * sd) - hw.zcb(t, w.pay_times[-1], z * sd)
                           - K * (w.taus @ hw.zcb(t, w.pay_times, z * sd)))
    z_star = brentq(swap, -3, 3, xtol=1e-14)
    price = float(hw.P0(t)) * quad(lambda z: swap(z) * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi), z_star, 8, epsabs=1e-15)[0]
    assert pc.forward_start_normal_vol(hw, t, w.expiry, w.pay_times, w.taus) == pytest.approx(
        price / (A * np.sqrt(t / (2 * np.pi))), rel=2e-6)


@pytest.mark.bloomberg
def test_critical_rates_match_the_stored_boundary(market):
    _, bond, clean, _, hw = market
    b = pd.read_csv(ROOT / "results" / "call_boundary.csv")
    oas = pd.read_csv(ROOT / "results" / "oas_deep_dive.csv").set_index("price_source").loc["BVAL mid (HP)", "oas_bp"]
    x = pc.critical_x(hw, bond, oas / 1e4)
    assert len(x) == 8
    assert np.array([x[t] for t in sorted(x)]) == pytest.approx(b.sort_values("notice_years")["x_star"].to_numpy(), abs=1e-4)


@pytest.mark.bloomberg
@pytest.mark.slow
def test_optimal_rule_gives_the_lowest_oas(market):
    """The issuer's optimal rule minimizes the bond value, so any other rule needs a higher OAS at the same price."""
    _, bond, clean, _, hw = market
    oas = lambda r, v, base=None: pc.rule_oas(hw, bond, clean, r, v, base, COARSE)
    base = oas("base", 0.0)
    assert oas("probability", 1.0) == pytest.approx(base, abs=1e-8)
    assert base < oas("probability", 0.9) < oas("probability", 0.5)
    assert base < oas("cost", 0.25, base) < oas("cost", 0.375, base)
    assert oas("swap", 0.0) > base and oas("swap", 50.0) > base


def test_stored_pde_checks():
    read = lambda f: pd.read_csv(ROOT / "results" / f"{f}.csv")
    prod = read("oas_deep_dive").set_index("price_source").loc["BVAL mid (HP)", "oas_bp"]
    b = read("pde_boundary").set_index("n_sd")
    assert b.loc[6.0].drop("m").to_numpy() == pytest.approx(prod, abs=1e-4)
    assert (b["oas_linear_bp"] - b["oas_closed_form_bp"]).abs().loc[3.0:].max() < 2e-4
    assert read("pde_jump_nodes")["change_bp"].abs().max() < 1e-3
    k = read("pde_kink_repairs")
    for (averaging, _), g in k.groupby(["cell_averaging", "rannacher"]):
        e = g["option_error"].abs().to_numpy()
        ratios = e[:-1] / e[1:]
        assert (ratios.min() > 3.8 and ratios.max() < 4.2) if averaging else (ratios.max() > 5)
    n = read("notice_calibration")
    assert n["oas_bp"].iloc[0] == pytest.approx(prod, abs=1e-3) and n["change_bp"].between(-0.2, 0).all()
    c = read("call_behaviour")
    assert (c.loc[c["rule"] != "base", "change_bp"] > 0).all()
    assert (c.loc[c.groupby(["rule", "value"])["oas_bp"].idxmin(), "bond"] == "FHLB 5 09/28/29").all()
    m = read("pde_method_comparison").set_index(["method", "grid"])["error_bp"].abs()
    assert m["PDE", 400] < 0.03 and m["quadrature", 401] < 0.002
