"""OAS definition, Treasury benchmark, input times and the stored results of scripts/oas_checks.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

from hwoas.curve.sofr_curve import swaps, year
from hwoas.model.hull_white import HullWhite
from hwoas.pricing.bonds import SETTLEMENT
from hwoas.pricing.callable_bond import market_dirty_price, model_dirty_price, solve_z_spread
from hwoas.pricing.pde import Grid

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("oas_checks", ROOT / "scripts" / "oas_checks.py")
oc = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = oc        # dataclasses look their module up there
spec.loader.exec_module(oc)
COARSE = Grid(m=100, dt_max=4 / 365)
FIRST = "FHLB 5 09/28/29"
read = lambda f: pd.read_csv(ROOT / "results" / f"{f}.csv")


@pytest.fixture(scope="module")
def market():
    ci, curve, bonds, cal = oc.setup()
    return ci, curve, bonds, cal, HullWhite(curve, cal.a, cal.sigma)


def test_z_spread_matches_scipy_brentq(market):
    *_, bonds, _, hw = market
    for b, p in bonds:
        dates, amounts = b.cashflows()
        t = np.array([year(d) for d in dates])
        f = lambda s: amounts @ (hw.P0(t) * np.exp(-s * t)) / float(hw.P0(year(SETTLEMENT))) - market_dirty_price(b, p["mid"])
        assert solve_z_spread(hw, b, p["mid"]) == pytest.approx(1e4 * brentq(f, -0.02, 0.05, xtol=1e-14), abs=1e-7)


def test_semiannual_spread_discounts_like_the_continuous_spread(market):
    _, curve, bonds, *_ = market
    b, T = bonds[0][0], year(bonds[0][0].coupon_dates[-1])
    z, s = float(curve.zero(T)), 0.002
    y = 2 * (np.exp(z / 2) - 1) + oc.semiannual_bp(curve, b, 1e4 * s) / 1e4
    assert (1 + y / 2) ** (-2 * T) == pytest.approx(np.exp(-(z + s) * T), rel=1e-13)


def test_price_falls_strictly_with_the_spread(market):
    *_, bonds, _, hw = market
    for b, _ in bonds:
        p = [model_dirty_price(hw, b, s, True, COARSE) for s in np.arange(-0.02, 0.0501, 0.005)]
        assert np.diff(p).max() < 0


def test_treasury_curve_reprices_the_par_yields():
    c = oc.treasury_curve()
    P = c.df(np.arange(1, 7) / 2)
    assert 2 * (1 - P[-1]) / P.sum() == pytest.approx(0.0469, abs=1e-12)          # 3Y par yield, 11/23/2026
    assert np.abs(c.residuals).max() < 1e-12


def test_three_pm_curve_reprices_the_oas1_quotes(market):
    ci, *_ = market
    c, ois, quotes = oc.shifted_curve(ci, oc.three_pm_shift()), {s.label: s for s in swaps("ois")}, oc.read_oas1()
    for k in ("6M", "1Y", "2Y", "3Y", "5Y"):
        assert ois[k].rate(c.df(ois[k].times)) == pytest.approx(quotes[k], abs=1e-10)


def test_futures_place_oas1_at_3pm_and_icvs_later():
    """The 1Y rate implied by SR3 settlements (3PM) is the OAS1 quote to its rounding; the one implied by the HP bid is the ICVS quote."""
    icvs = next(s for s in swaps("ois") if s.label == "1Y").quote
    settle, bid, oas1 = oc.implied_1y("settlement_price"), oc.implied_1y("bid_price"), oc.read_oas1()["1Y"]
    assert abs(settle - oas1) < 0.5e-4 and abs(bid - icvs) < 0.5e-4
    assert icvs - settle > 2e-4


def test_stored_oas_checks():
    prod = read("oas_deep_dive").set_index("price_source").loc["BVAL mid (HP)"]
    d = read("oas_definition").set_index("bond")
    assert d.loc[FIRST, "oas_bp"] == pytest.approx(prod["oas_bp"], abs=1e-3)
    assert d.loc[FIRST, "z_spread_bp"] == pytest.approx(prod["z_spread_bp"], abs=1e-3)
    assert d["option_cost_as_price"].to_numpy() == pytest.approx(d["option_value"].to_numpy(), abs=1e-3)
    assert (d["oas_from_settlement_bp"] - d["oas_bp"]).between(0, 0.1).all()
    assert (read("oas_monotonicity")["dirty_price"].diff().dropna() < 0).all()
    b = read("oas_benchmark")
    assert (b.loc[b.groupby("benchmark")["oas_bp"].idxmin(), "bond"] == FIRST).all()
    u = read("oas_uncertainty")
    assert u.loc[0, FIRST] == pytest.approx(prod["oas_bp"], abs=1e-3)
    assert (u["lowest"] == FIRST).all() and u["gap_to_second_bp"].min() > 2.5
    assert (read("oas_timing")["lowest"] == FIRST).all()
