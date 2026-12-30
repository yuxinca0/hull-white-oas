"""Agency MBS: random numbers, rate paths, prepayment model, cash flows, OAS. No licensed data except in the last test."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from hwoas.mbs.inputs import INPUTS, SEEDS, load_setup
from hwoas.mbs.passthrough import Collateral, _lagged_rate, cash_flows
from hwoas.mbs.prepayment import from_vector, load_model, size_class
from hwoas.mbs.rates import brownian_bridge, draw_shocks, rate_paths, sobol_normals, spot_swap_rate
from hwoas.mbs.valuation import Market, Setup, pay_up, pricers
from hwoas.model.hull_white import HullWhite


class FlatCurve:
    def __init__(self, rate=0.045):
        self.rate = rate

    def df(self, t):
        return np.exp(-self.rate * np.asarray(t, dtype=float))


NO_PREPAYMENT = replace(load_model(), turnover=0.0, refi_max=0.0)
TBA = Collateral("tba", 6.5, 7.2, 350, 4, 4, 101.0)
POOL = Collateral("pool", 6.5, 7.4, 310, 36, 1, 102.5)
MARKET = Market(17 / 365, 63 / 365, 9, 7.2, np.full(24, 7.0), 11)


def setup(**changes):
    return replace(Setup(FlatCurve(), 0.04, 0.0117, MARKET, load_model(), TBA, POOL, n_paths=256), **changes)


def test_brownian_bridge_is_orthogonal():
    b = brownian_bridge(37)
    np.testing.assert_allclose(b @ b.T, np.eye(37), atol=1e-12)
    np.testing.assert_allclose(b[0], 1 / np.sqrt(37))            # the first normal sets the end point


def test_discount_factors_reprice_the_curve():
    s = setup()
    t = s.times
    model = HullWhite(s.curve, s.a, s.sigma)
    means = [rate_paths(model, draw_shocks(s.a, s.sigma, t, sobol_normals(1024, len(t) - 1, k))).discount.mean(axis=0) for k in range(4)]
    np.testing.assert_allclose(np.mean(means, axis=0), model.P0(t), atol=1.5e-3)


def test_simulated_swaption_matches_jamshidian():
    model = HullWhite(FlatCurve(), 0.04, 0.0117)
    pay, tau = 5 + np.arange(1.0, 11), np.ones(10)
    p = model.P0(np.r_[5.0, pay])
    strike = (p[0] - p[-1]) / p[1:].sum()
    values = []
    for seed in range(8):
        shocks = draw_shocks(model.a, model.sigma, np.linspace(0, 5, 21), sobol_normals(1024, 20, seed))
        paths = rate_paths(model, shocks, tenors=(10,))
        x = shocks.g[:, -1] + 0.5 * model.sigma ** 2 * model.G(0.0, 5.0) ** 2
        annuity = sum(model.zcb(5.0, s, x) for s in pay)
        values.append(np.mean(np.maximum(paths.swap[10][:, -1] - strike, 0) * annuity * paths.discount[:, -1]))
    assert np.mean(values) == pytest.approx(model.swaption(5.0, pay, tau, strike), rel=5e-3)


def test_zero_volatility_gives_forward_rates():
    model = HullWhite(FlatCurve(), 0.04, 1e-12)
    paths = rate_paths(model, draw_shocks(0.04, 1e-12, np.array([0.0, 1.0, 5.0]), sobol_normals(8, 2, 0)))
    np.testing.assert_allclose(paths.swap[10], spot_swap_rate(FlatCurve(), 10), atol=1e-9)


def test_smm_rises_with_incentive_and_falls_with_burnout():
    m = load_model()
    x = np.linspace(-3, 3, 61)
    s = m.smm(x, 0.0, 40, 5, 3)
    assert np.all(np.diff(s) > 0) and s.min() > 0 and s.max() < 1
    burnt = replace(m, burnout=0.4).smm(x, 1.0, 40, 5, 3)
    assert np.all(burnt < s)


def test_small_loans_refinance_less_and_move_more():
    m = load_model()
    small, large = size_class(175_000), size_class(500_000)
    assert (small, large) == (1, 4)
    assert m.smm(np.array([1.5]), 0.0, 40, 5, small) < m.smm(np.array([1.5]), 0.0, 40, 5, large)
    assert m.smm(np.array([-2.0]), 0.0, 40, 5, small) > m.smm(np.array([-2.0]), 0.0, 40, 5, large)
    ratio = m.with_size_ratio(small, large, refi=0.33, turnover=1.0)
    assert ratio.size_refi[small] / ratio.size_refi[large] == pytest.approx(0.33)
    assert ratio.size_turnover[small] == ratio.size_turnover[large]


def test_scaled_multiplies_the_two_levels():
    m = from_vector(np.zeros(19))
    k = m.scaled(0.9, 0.6)
    assert (k.turnover, k.refi_max) == pytest.approx((0.9 * m.turnover, 0.6 * m.refi_max))


def test_lagged_rate_uses_history_before_today():
    rate, history = np.array([[7.2, 7.3, 7.4]]), np.array([6.5, 6.9, 7.1])
    assert _lagged_rate(rate, history, 0)[0] == _lagged_rate(rate, history, 1)[0] == 7.2      # this month and next: today's rate
    assert _lagged_rate(rate, history, 2)[0] == 7.3                                           # column 1
    assert _lagged_rate(rate, history, -1) == 6.9                                             # one month before the trade month


def test_cash_flows_without_prepayment_are_an_annuity():
    f = cash_flows(TBA, NO_PREPAYMENT, np.full((2, TBA.wam + 1), 7.2), MARKET.history, 11)
    r = TBA.wac / 1200
    payment = r / (1 - (1 + r) ** -TBA.wam)
    balance = np.r_[1.0, 1 - np.cumsum(f.principal[0, 1:])]
    np.testing.assert_allclose(f.principal.sum(axis=1), 1.0)
    np.testing.assert_allclose(f.principal[0, 1:] + balance[:-1] * r, payment, rtol=1e-9)
    np.testing.assert_allclose(f.cash[0, 1:], f.principal[0, 1:] + balance[:-1] * TBA.coupon / 1200)
    assert f.cpr(12) == 0


def test_oas_without_volatility_and_prepayment_is_the_static_spread():
    s = setup(sigma=1e-9, prepayment=NO_PREPAYMENT, n_paths=8)
    p = pricers(s, 0)[0]
    t, cash = p.paths.times, p.flows.cash[0]

    def static(z):
        return 100 * cash @ np.exp(-0.045 * t - z * (t - MARKET.settle)) / np.exp(-0.045 * MARKET.settle) - 6.5 * 9 / 360

    assert p.oas(TBA.price) == pytest.approx(brentq(lambda z: static(z) - TBA.price, -0.1, 0.15), abs=1e-8)
    assert p.clean(p.oas(TBA.price)) == pytest.approx(TBA.price, abs=1e-6)


def test_identical_collateral_has_no_pay_up():
    r = pay_up(setup(pool=TBA), seeds=range(2))
    assert r.pay_up.mean == pytest.approx(0, abs=1e-9) and r.oas_gap.mean == pytest.approx(0, abs=1e-6)


@pytest.mark.skipif(not INPUTS.exists(), reason="private/mbs/inputs.yaml is not available")
def test_base_case_regression():
    s = load_setup()
    assert (s.a, 1e4 * s.sigma) == pytest.approx((0.0391, 117.2), abs=0.05)
    r = pay_up(s, SEEDS)
    assert r.pay_up.mean == pytest.approx(47.7, abs=0.05) and r.oas_gap.mean == pytest.approx(0.44, abs=0.05)
    assert 2 * r.pay_up.se < 1 and 2 * r.oas_gap.se < 1
