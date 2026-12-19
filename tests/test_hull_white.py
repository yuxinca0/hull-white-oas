"""Tests for hwoas.model (Hull-White closed forms, Jamshidian swaption, sigma calibration).

Benchmark for the swaption: direct numerical integration over x_T under the T-forward
measure (scipy.integrate.quad), independent of the Jamshidian decomposition.
"""

from datetime import date

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs
from hwoas.marketdata.vols import atm_normal_vol, read_vcub
from hwoas.model.calibration import calibrate_sigma, coterminal_swaptions
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.roots import illinois, newton_1d

CALLS = [date(2027, 9, 28), date(2027, 12, 28), date(2028, 3, 28), date(2028, 6, 28),
         date(2028, 9, 28), date(2028, 12, 28), date(2029, 3, 28), date(2029, 6, 28)]
END = date(2029, 9, 28)


@pytest.fixture(scope="module")
def curve():
    ci = formal_inputs()
    return bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)


@pytest.fixture(scope="module")
def hw(curve):
    return HullWhite(curve, 0.03, 0.012)


def test_bond_reconstruction_fits_curve(hw):
    T = np.array([0.5, 1.0, 2.7, 10.0, 30.0])
    assert np.allclose(hw.zcb(0.0, T, 0.0), hw.P0(T), rtol=1e-14)


def test_zcb_option_put_call_parity(hw):
    T, S, K = 0.85, 2.85, 0.92
    lhs = hw.zcb_option(T, S, K, True) - hw.zcb_option(T, S, K, False)
    assert lhs == pytest.approx(hw.P0(S) - K * hw.P0(T), abs=1e-14)


def forward_measure_price(hw, T, t, c):
    """P(0,T) E^T[(1 - sum c_i P(T,t_i|x))^+], x_T ~ N(m, y(T)) under the T-forward measure."""
    a, s = hw.a, hw.sigma
    m = quad(lambda u: np.exp(-a * (T - u)) * (hw.y(u) - s * s * hw.G(u, T)), 0.0, T, epsabs=1e-14)[0]
    sd = np.sqrt(hw.y(T))
    payoff = lambda x: max(1.0 - c @ hw.zcb(T, t, x), 0.0) * norm.pdf(x, m, sd)
    return hw.P0(T) * quad(payoff, m - 12 * sd, m + 12 * sd, epsabs=1e-13, limit=400)[0]


@pytest.mark.parametrize("i", [0, 3, 7])
def test_jamshidian_matches_numerical_integration(hw, i):
    sw = coterminal_swaptions(CALLS, END)[i]
    K = sw.forward_rate(hw) + 0.002
    c = K * sw.taus
    c[-1] += 1.0
    jam = hw.swaption(sw.expiry, sw.pay_times, sw.taus, K, payer=True)
    assert jam == pytest.approx(forward_measure_price(hw, sw.expiry, sw.pay_times, c), rel=1e-7)


def test_atm_payer_equals_receiver(hw):
    sw = coterminal_swaptions(CALLS, END)[0]
    K = sw.forward_rate(hw)
    p = hw.swaption(sw.expiry, sw.pay_times, sw.taus, K, payer=True)
    r = hw.swaption(sw.expiry, sw.pay_times, sw.taus, K, payer=False)
    assert p == pytest.approx(r, rel=1e-10)


def test_vcub_interpolation_hits_grid():
    E, T, V = read_vcub()
    assert V.shape == (19, 12)
    assert atm_normal_vol(1.0, 2.0) == pytest.approx(V[4, 1])          # 1Y x 2Y = 120.35 bp
    assert atm_normal_vol(1.0, 2.0) == pytest.approx(0.012035)
    assert atm_normal_vol(0.5, 0.25) == pytest.approx(V[2, 0])         # tenor below 1Y -> 1Y column


def test_sigma_calibration(curve):
    cal = calibrate_sigma(curve, 0.03, coterminal_swaptions(CALLS, END))
    assert 0.0115 < cal.sigma < 0.0130
    assert cal.rmse_bp < 2.0
    assert np.abs(cal.model_vols - cal.market_vols).max() < 2.5e-4


def test_root_finders():
    f = lambda x: x ** 3 - 2 * x - 5
    r = 2.0945514815423265
    assert newton_1d(f, lambda x: 3 * x * x - 2, 2.0) == pytest.approx(r, abs=1e-14)
    assert illinois(f, 2.0, 3.0) == pytest.approx(r, abs=1e-11)
    with pytest.raises(ValueError):
        illinois(f, 3.0, 4.0)
