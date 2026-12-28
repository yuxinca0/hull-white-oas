"""Tests for hwoas.model.gaussian and hwoas.pricing.quadrature (time-dependent volatility, two factors).

Benchmarks: the one-factor closed forms and PDE of the production model, scipy.integrate.dblquad for the two-factor
swaption, scipy.optimize.least_squares for the two-factor fit.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import dblquad
from scipy.optimize import least_squares
from scipy.stats import norm

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs, year
from hwoas.model.calibration import A_EXPIRIES, calibrate, model_normal_vol, vcub_swaptions
from hwoas.model.gaussian import GaussianModel, calibrate_scale, cholesky, fit_two_factor
from hwoas.model.hull_white import HullWhite
from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive
from hwoas.pricing.callable_bond import solve_oas
from hwoas.pricing.pde import Grid
from hwoas.pricing.quadrature import QuadraturePricer, solve_oas_quadrature

ROOT = Path(__file__).resolve().parents[1]
COV = np.array([[1.25e-4, -1.2e-4], [-1.2e-4, 3.3e-4]])       # test values
A2 = (0.01, 0.13)


@pytest.fixture(scope="module")
def curve():
    ci = formal_inputs()
    return bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)


@pytest.fixture(scope="module")
def bond():
    return load_deep_dive()


@pytest.fixture(scope="module")
def cal(curve, bond):
    return calibrate(curve, bond[0].call_dates, date(2029, 9, 28))


@pytest.fixture(scope="module")
def degenerate(curve, cal):
    """Two factors with equal mean reversion and variances that add to sigma^2: the one-factor model in disguise."""
    return GaussianModel(curve, (cal.a, cal.a + 1e-7), cal.sigma ** 2 * np.array([[0.5, -0.1], [-0.1, 0.7]]))


def test_cholesky():
    assert np.allclose(cholesky(COV), np.linalg.cholesky(COV), rtol=1e-14)
    with pytest.raises(ValueError):
        cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))


@pytest.mark.bloomberg
def test_one_factor_equals_hull_white(curve, cal):
    m, hw = GaussianModel(curve, cal.a, cal.sigma ** 2), HullWhite(curve, cal.a, cal.sigma)
    assert m.y(1.7)[0, 0] == pytest.approx(hw.y(1.7), rel=1e-13)
    assert m.zcb(0.9, 2.8, np.array([[0.01]]))[0] == pytest.approx(hw.zcb(0.9, 2.8, 0.01), rel=1e-13)
    for s in cal.swaptions:
        for payer in (True, False):
            K = 0.045
            assert (m.swaption(s.expiry, s.pay_times, s.taus, K, payer)
                    == pytest.approx(hw.swaption(s.expiry, s.pay_times, s.taus, K, payer), rel=1e-10))


@pytest.mark.bloomberg
def test_piecewise_scale_is_consistent(curve, cal):
    """Splitting a constant scale changes nothing; the variance accumulates across a change of scale."""
    one = GaussianModel(curve, cal.a, cal.sigma ** 2)
    assert GaussianModel(curve, cal.a, cal.sigma ** 2, [0.5, 1.0], [1, 1, 1]).y(2.0) == pytest.approx(one.y(2.0), rel=1e-13)
    m = GaussianModel(curve, A2, COV, [0.7, 1.4], [0.8, 1.3, 1.0])
    e = np.exp(-m.a * 1.1)
    assert np.allclose(m.y(2.0), e[:, None] * m.y(0.9) * e + m.cond_cov(0.9, 2.0), rtol=1e-12)


@pytest.mark.bloomberg
@pytest.mark.slow
def test_two_factor_swaption_matches_dblquad(curve):
    m = GaussianModel(curve, A2, COV, [0.5], [1.2, 0.9])
    s = vcub_swaptions(("1Y",), (3,))[0]
    K = s.forward_rate(m) + 0.002
    c = K * s.taus
    c[-1] += 1.0
    L = cholesky(m.y(s.expiry))

    def f(u, v):
        x = L @ np.array([u, v])
        return max(1.0 - sum(ci * m.zcb(s.expiry, t, x) for ci, t in zip(c, s.pay_times)), 0.0) * norm.pdf(u) * norm.pdf(v)

    ref = float(m.P0(s.expiry)) * dblquad(f, -8, 8, -8, 8, epsabs=1e-8, epsrel=1e-6)[0]
    assert m.swaption(s.expiry, s.pay_times, s.taus, K) == pytest.approx(ref, rel=1e-4)


@pytest.mark.bloomberg
def test_two_factor_swaption_put_call_parity(curve):
    m = GaussianModel(curve, A2, COV)
    s = vcub_swaptions(("2Y",), (5,))[0]
    K = 0.05
    diff = m.swaption(s.expiry, s.pay_times, s.taus, K) - m.swaption(s.expiry, s.pay_times, s.taus, K, payer=False)
    assert diff == pytest.approx(s.annuity(m) * (s.forward_rate(m) - K), abs=1e-12)


@pytest.mark.bloomberg
def test_degenerate_two_factor_swaptions(cal, degenerate):
    assert np.allclose([model_normal_vol(degenerate, s) for s in cal.swaptions], cal.model_vols, rtol=1e-6)


@pytest.mark.bloomberg
def test_scale_calibration_is_exact(curve, cal):
    for a, cov in ((cal.a, cal.sigma ** 2), (A2, COV)):
        m = calibrate_scale(curve, a, cov, cal.swaptions)
        assert np.allclose([model_normal_vol(m, s) for s in cal.swaptions], cal.market_vols, atol=1e-10)


@pytest.mark.bloomberg
@pytest.mark.slow
def test_two_factor_fit_matches_scipy(curve):
    sws = vcub_swaptions(A_EXPIRIES, (1, 2, 3, 5, 10))
    f = fit_two_factor(curve, sws)

    def resid(p):
        c = p[1] * p[2] * p[3]
        m = GaussianModel(curve, (0.001, p[0]), 1e-4 * np.array([[p[1] ** 2, c], [c, p[2] ** 2]]))
        return [1e4 * (model_normal_vol(m, s) - s.market_vol) for s in sws]

    ref = least_squares(resid, [0.15, 1.2, 1.7, -0.6], bounds=([0.01, 0.1, 0.1, -0.99], [2, 5, 5, 0.99]),
                        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    assert f.rmse_bp == pytest.approx(np.sqrt(np.mean(ref.fun ** 2)), rel=1e-7)
    assert np.allclose([f.a[1], *(100 * f.sigma), f.rho], ref.x, rtol=1e-3)


@pytest.mark.bloomberg
def test_quadrature_bullet_is_exact(curve, bond, cal):
    """Without the call the price is the discounted cash flows."""
    b, s = bond[0], 0.002
    d, c = b.cashflows()
    ref = sum(a * float(curve.df(year(t))) * np.exp(-s * year(t)) for t, a in zip(d, c)) / float(curve.df(year(SETTLEMENT)))
    for m in (GaussianModel(curve, cal.a, cal.sigma ** 2), GaussianModel(curve, A2, COV)):
        assert QuadraturePricer(m, b).dirty_price(s, callable_=False) == pytest.approx(ref, abs=1e-6)


@pytest.mark.bloomberg
@pytest.mark.slow
def test_quadrature_matches_pde(curve, bond, cal):
    """Production OAS by a second method: PDE on m = 200 and 400, Richardson-extrapolated, against quadrature."""
    b, px = bond
    hw = HullWhite(curve, cal.a, cal.sigma)
    lo, hi = (solve_oas(hw, b, px["hp_mid"], Grid(m=m, dt_max=dt / 365)).oas_bp for m, dt in ((200, 2), (400, 1)))
    oas, _ = solve_oas_quadrature(GaussianModel(curve, cal.a, cal.sigma ** 2), b, px["hp_mid"])
    assert oas == pytest.approx(hi + (hi - lo) / 3, abs=1e-3)


@pytest.mark.bloomberg
def test_degenerate_two_factor_oas(curve, bond, cal, degenerate):
    b, px = bond
    one = solve_oas_quadrature(GaussianModel(curve, cal.a, cal.sigma ** 2), b, px["hp_mid"])[0]
    assert solve_oas_quadrature(degenerate, b, px["hp_mid"])[0] == pytest.approx(one, abs=2e-3)


@pytest.mark.bloomberg
def test_quadrature_rejects_unsupported_bonds(curve, bond, cal):
    m = GaussianModel(curve, cal.a, cal.sigma ** 2)
    for b in (replace(bond[0], notice_days=0), replace(bond[0], call_threshold=0.5)):
        with pytest.raises(ValueError):
            QuadraturePricer(m, b)


def test_stored_calibration_alternatives():
    d = pd.read_csv(ROOT / "results" / "calibration_alternatives.csv").set_index("case")
    prod = pd.read_csv(ROOT / "results" / "oas_deep_dive.csv").set_index("price_source").loc["BVAL mid (HP)", "oas_bp"]
    assert d["oas_bp"].iloc[0] == pytest.approx(prod, abs=0.03)          # PDE grid error 0.02 bp
    assert (d["rmse_coterminal_bp"].iloc[1:] < 1e-3).all()
    assert d["oas_change_bp"].between(-0.6, 0).all()
