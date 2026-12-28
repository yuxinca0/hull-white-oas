"""Tests for hwoas.numerics.roots.brent (Brent's method), with scipy.optimize.brentq as benchmark."""

import math

import pytest
from scipy.optimize import brentq

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.roots import brent
from hwoas.pricing.bonds import load_deep_dive
from hwoas.pricing.callable_bond import market_dirty_price, model_dirty_price
from hwoas.pricing.pde import Grid

CASES = [
    (lambda x: x ** 3 - 2 * x - 5, 2.0, 3.0),                 # polynomial
    (lambda x: (x - 1.0) * (x + 2.0) * (x - 3.5), 0.0, 2.0),  # polynomial, interior simple root
    (lambda x: math.exp(x) - 3.0, -5.0, 5.0),                 # monotone
    (lambda x: math.atan(x - 0.7), -10.0, 50.0),              # monotone, flat far from the root
    (lambda x: x - math.cos(x), 0.0, 1.0),
    (lambda x: (x - 0.3) ** 3 + 1e-3 * (x - 0.3), -1.0, 2.0),   # nearly flat near the root
]


@pytest.mark.parametrize("f, lo, hi", CASES)
def test_brent_matches_scipy_brentq(f, lo, hi):
    r = brent(f, lo, hi, xtol=1e-14)
    assert r == pytest.approx(brentq(f, lo, hi, xtol=1e-14), abs=1e-13)
    assert lo <= r <= hi


def test_brent_known_root():
    assert brent(lambda x: x ** 3 - 2 * x - 5, 2.0, 3.0) == pytest.approx(2.0945514815423265, abs=1e-12)
    assert brent(lambda x: x * x - 2.0, 0.0, 2.0) == pytest.approx(math.sqrt(2.0), abs=1e-12)


def test_brent_root_at_end_point():
    f = lambda x: x * x - 4.0
    assert brent(f, 2.0, 5.0) == 2.0
    assert brent(f, -1.0, 2.0) == 2.0


def test_brent_bracket_order_does_not_matter():
    f = lambda x: math.exp(x) - 3.0
    assert brent(f, 5.0, -5.0) == pytest.approx(math.log(3.0), abs=1e-12)


def test_brent_same_sign_raises():
    with pytest.raises(ValueError):
        brent(lambda x: x ** 3 - 2 * x - 5, 3.0, 4.0)


def test_brent_xtol_is_respected():
    f = lambda x: math.exp(x) - 3.0
    for xtol in (1e-4, 1e-8, 1e-12):
        assert abs(brent(f, -5.0, 5.0, xtol=xtol) - math.log(3.0)) <= xtol


@pytest.mark.bloomberg
@pytest.mark.slow
def test_oas_brent_agrees_with_brentq():
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    hw = HullWhite(curve, 0.03, 0.012175)
    bond, px = load_deep_dive()
    target = market_dirty_price(bond, px["hp_mid"])
    g = Grid(m=100, dt_max=4 / 365)                           # coarse grid: same root problem, faster
    g_fn = lambda s: model_dirty_price(hw, bond, s, True, g) - target
    s_brent = brent(g_fn, -0.02, 0.05, xtol=1e-12)
    s_ref = brentq(g_fn, -0.02, 0.05, xtol=1e-12)
    assert 1e4 * abs(s_brent - s_ref) < 1e-6                  # bp
