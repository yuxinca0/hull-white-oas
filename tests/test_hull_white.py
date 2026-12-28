"""Tests for hwoas.model (Hull-White closed forms, Jamshidian swaption, mean reversion and sigma calibration).

Benchmark for the swaption: direct numerical integration over x_T under the T-forward
measure (scipy.integrate.quad), independent of the Jamshidian decomposition.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.stats import norm

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs
from hwoas.marketdata.vols import atm_normal_vol, read_vcub
from hwoas.model.calibration import (
    calibrate,
    calibrate_mean_reversion,
    calibrate_sigma,
    coterminal_swaptions,
    model_normal_vol,
    vcub_swaptions,
)
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.roots import newton_1d

CALLS = [date(2027, 9, 28), date(2027, 12, 28), date(2028, 3, 28), date(2028, 6, 28),
         date(2028, 9, 28), date(2028, 12, 28), date(2029, 3, 28), date(2029, 6, 28)]
END = date(2029, 9, 28)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def curve():
    ci = formal_inputs()
    return bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)


@pytest.fixture(scope="module")
def hw(curve):
    return HullWhite(curve, 0.03, 0.012)


@pytest.mark.bloomberg
def test_bond_reconstruction_fits_curve(hw):
    T = np.array([0.5, 1.0, 2.7, 10.0, 30.0])
    assert np.allclose(hw.zcb(0.0, T, 0.0), hw.P0(T), rtol=1e-14)


@pytest.mark.bloomberg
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


@pytest.mark.bloomberg
@pytest.mark.parametrize("i", [0, 3, 7])
def test_jamshidian_matches_numerical_integration(hw, i):
    sw = coterminal_swaptions(CALLS, END)[i]
    K = sw.forward_rate(hw) + 0.002
    c = K * sw.taus
    c[-1] += 1.0
    jam = hw.swaption(sw.expiry, sw.pay_times, sw.taus, K, payer=True)
    assert jam == pytest.approx(forward_measure_price(hw, sw.expiry, sw.pay_times, c), rel=1e-7)


@pytest.mark.bloomberg
def test_atm_payer_equals_receiver(hw):
    sw = coterminal_swaptions(CALLS, END)[0]
    K = sw.forward_rate(hw)
    p = hw.swaption(sw.expiry, sw.pay_times, sw.taus, K, payer=True)
    r = hw.swaption(sw.expiry, sw.pay_times, sw.taus, K, payer=False)
    assert p == pytest.approx(r, rel=1e-10)


@pytest.mark.bloomberg
def test_vcub_interpolation_hits_grid():
    E, T, V = read_vcub()
    assert V.shape == (19, 12)
    assert atm_normal_vol(1.0, 2.0) == pytest.approx(V[4, 1])          # 1Y x 2Y = 120.35 bp
    assert atm_normal_vol(1.0, 2.0) == pytest.approx(0.012035)
    assert atm_normal_vol(0.5, 0.25) == pytest.approx(V[2, 0])         # tenor below 1Y -> 1Y column


@pytest.mark.bloomberg
def test_sigma_calibration(curve):
    cal = calibrate_sigma(curve, 0.03, coterminal_swaptions(CALLS, END))
    assert 0.0115 < cal.sigma < 0.0130
    assert cal.rmse_bp < 2.0
    assert np.abs(cal.model_vols - cal.market_vols).max() < 2.5e-4


def with_model_vols(curve, a, sigmas):
    """The 12 VCUB swaptions with their vols replaced by Hull-White vols (one sigma per expiry)."""
    sws = vcub_swaptions()
    return [replace(s, market_vol=model_normal_vol(HullWhite(curve, a, sigmas[i // 3]), s)) for i, s in enumerate(sws)]


@pytest.mark.bloomberg
def test_vcub_swaptions_read_the_quoted_cells():
    sws = vcub_swaptions()
    assert [s.label for s in sws[:4]] == ["9M x 1Y", "9M x 2Y", "9M x 3Y", "1Y x 1Y"]
    quoted = [125.14, 120.61, 115.42, 126.45, 120.35, 115.39, 118.80, 113.49, 109.91, 112.00, 107.52, 104.39]
    assert np.allclose([1e4 * s.market_vol for s in sws], quoted, atol=1e-10)
    assert [len(s.taus) for s in sws] == [1, 2, 3] * 4


@pytest.mark.bloomberg
@pytest.mark.parametrize("a", [0.02, 0.0854, 0.15])
def test_mean_reversion_recovered_from_model_vols(curve, a):
    """V2: vols produced by the model with a known a and four different sigmas."""
    sig = np.array([0.0125, 0.0130, 0.0128, 0.0121])
    fit = calibrate_mean_reversion(curve, with_model_vols(curve, a, sig))
    assert fit.a == pytest.approx(a, rel=1e-6)
    assert np.allclose(fit.sigmas, sig, rtol=1e-6)


@pytest.mark.bloomberg
def test_sigma_recovered_from_model_vols(curve):
    m = HullWhite(curve, 0.0854, 0.0131)
    sws = [replace(s, market_vol=model_normal_vol(m, s)) for s in coterminal_swaptions(CALLS, END)]
    assert calibrate_sigma(curve, 0.0854, sws).sigma == pytest.approx(0.0131, rel=1e-9)


@pytest.mark.bloomberg
@pytest.mark.slow
@pytest.mark.parametrize("by_expiry", [True, False])
def test_mean_reversion_matches_scipy_least_squares(curve, by_expiry):
    """Benchmark: scipy.optimize.least_squares on the market vols; the start value does not matter."""
    sws = vcub_swaptions()
    k = 4 if by_expiry else 1

    def resid(p):
        return [1e4 * (model_normal_vol(HullWhite(curve, p[0], p[1 + (i // 3 if by_expiry else 0)] / 100), s) - s.market_vol)
                for i, s in enumerate(sws)]

    ref = least_squares(resid, [0.05] + [1.2] * k, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    for a0 in (0.01, 0.2):
        fit = calibrate_mean_reversion(curve, sws, by_expiry, a0=a0)
        assert fit.a == pytest.approx(ref.x[0], rel=1e-5)
        assert fit.rmse_bp == pytest.approx(np.sqrt(np.mean(ref.fun ** 2)), rel=1e-8)


@pytest.mark.bloomberg
def test_mean_reversion_needs_two_tenors(curve):
    with pytest.raises(ValueError):
        calibrate_mean_reversion(curve, vcub_swaptions(("1Y", "2Y"), (2,)))


@pytest.mark.bloomberg
@pytest.mark.slow
def test_production_calibration(curve):
    cal = calibrate(curve, CALLS, END)
    assert cal.a == cal.a_fit.a == pytest.approx(0.0854, abs=5e-4)
    assert cal.a_fit.rmse_bp < 0.5
    assert cal.sigma == calibrate_sigma(curve, cal.a, coterminal_swaptions(CALLS, END)).sigma
    assert cal.rmse_bp < 1.3


@pytest.mark.bloomberg
@pytest.mark.slow
def test_stored_mean_reversion_results(curve):
    d = pd.read_csv(ROOT / "results" / "mean_reversion.csv").set_index("case")
    assert d.loc["near cells (used)", "a"] == pytest.approx(calibrate(curve, CALLS, END).a, abs=1e-4)
    drop = d[d.index.str.contains("without")]
    assert len(drop) == 7 and drop["a"].between(0.079, 0.092).all()


def test_root_finders():
    f = lambda x: x ** 3 - 2 * x - 5
    r = 2.0945514815423265
    assert newton_1d(f, lambda x: 3 * x * x - 2, 2.0) == pytest.approx(r, abs=1e-14)
