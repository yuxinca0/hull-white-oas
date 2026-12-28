"""Tests for hwoas.curve.instruments and the SOFR market-data inputs."""

import numpy as np
import pytest

from hwoas.curve.instruments import OISSwap, SOFRFuture, equal_step, fixed_forward
from hwoas.curve.sofr_curve import futures, last_fixing_forward


def fd_grad(inst, P, h=1e-7):
    g = np.empty(len(P))
    for k in range(len(P)):
        up, dn = P.copy(), P.copy()
        up[k] += h
        dn[k] -= h
        g[k] = (inst.rate(up) - inst.rate(dn)) / (2 * h)
    return g


def test_future_gradients():
    fixing = SOFRFuture("fixing", -0.2, 0.05, 0.25, 0.04, realized_growth=1.008)
    forward = SOFRFuture("forward", 0.3, 0.55, 0.25, 0.04)
    for inst, P in ((fixing, np.array([0.998])), (forward, np.array([0.987, 0.976]))):
        assert np.allclose(inst.rate_grad(P), fd_grad(inst, P), rtol=1e-7)


def test_swap_gradient_with_payment_delay():
    sw = OISSwap("2Y", starts=[0.005, 1.0], ends=[1.0, 2.0], pays=[1.01, 2.01], taus=[1.01, 1.02], quote=0.045)
    P = np.exp(-0.045 * sw.times)
    assert np.allclose(sw.rate_grad(P), fd_grad(sw, P), rtol=1e-7)


def test_swap_without_delay_is_textbook_formula():
    # FixedIncome ch.11: S = (1 - P(T_N)) / sum tau_n P(T_n+1)
    sw = OISSwap("2Y", [0.0, 1.0], [1.0, 2.0], [1.0, 2.0], [1.0, 1.0], 0.0)
    P = np.exp(-np.array([0.0, 0.035, 0.068]))           # times 0, 1, 2
    assert sw.rate(P) == pytest.approx((1 - P[2]) / (P[1] + P[2]), rel=1e-14)


@pytest.mark.bloomberg
def test_sep26_contract_reproduces_bloomberg_stub():
    """Realized SOFR + settlement 96.0650 -> stub 3.98831% (Bloomberg 3.98829%), P(12/16) = 0.997458."""
    u26 = futures()[0]
    assert u26.label == "SR3 Sep26" and u26.start < 0
    n_rest = 23   # 11/23 -> 12/16
    stub = (u26.realized_growth ** -1 * (1 + u26.quote * u26.accrual) - 1) * 360 / n_rest
    assert stub == pytest.approx(0.0398831, abs=5e-8)      # our value
    assert stub == pytest.approx(0.0398829, abs=3e-7)      # Bloomberg member rate
    # with P(12/16) from the stub, the futures equation holds exactly
    P = np.array([1 / (1 + stub * n_rest / 360)])
    assert P[0] == pytest.approx(0.997458, abs=5e-7)
    assert u26.rate(P) == pytest.approx(u26.quote, abs=1e-15)


@pytest.mark.bloomberg
def test_convexity_adjustments_from_bloomberg():
    conv = {f.label: f.convexity * 1e4 for f in futures()}
    assert conv["SR3 Sep26"] == 0.0
    assert conv["SR3 Dec26"] == pytest.approx(0.047, abs=1e-3)
    assert conv["SR3 Mar27"] == pytest.approx(0.181, abs=1e-3)
    assert conv["SR3 Jun27"] == pytest.approx(0.390, abs=1e-3)


def test_constraints():
    TR = lambda f: np.cumsum(np.r_[0.0, f])               # knots at 0,1,2,3 with forwards f
    c = equal_step("eq", 0.0, 1.0, 2.0, 3.0)
    assert c.coeffs @ TR([0.03, 0.04, 0.05]) == pytest.approx(0.0, abs=1e-16)
    assert c.coeffs @ TR([0.03, 0.04, 0.06]) == pytest.approx(-0.01)
    ff = fixed_forward("s0", 0.0, 0.5, 0.04)
    assert ff.coeffs @ np.array([0.0, 0.02]) - ff.target == pytest.approx(0.0, abs=1e-16)


@pytest.mark.bloomberg
def test_last_fixing_as_continuous_forward():
    # SOFR 3.92% (ACT/360, one day) -> 365 ln(1 + 0.0392/360)
    assert last_fixing_forward() == pytest.approx(365 * np.log1p(0.0392 / 360), rel=1e-15)
    assert last_fixing_forward() == pytest.approx(0.039742, abs=1e-6)
