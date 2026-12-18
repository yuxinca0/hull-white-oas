"""Tests for hwoas.curve.interpolation.

The knots use the 14 Treasury tenors of the project data, with simple made-up
rates: these tests check mathematical properties of the interpolator, not the
market curve.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from hwoas.curve.interpolation import TRInterpolator
from hwoas.marketdata.treasury import TENORS

T = np.array([years for _, years in TENORS.values()])  # 1M, 1.5M, ..., 30Y
R = np.array([4.20, 4.25, 4.30, 4.35, 4.35, 4.45, 4.55, 4.60, 4.70, 4.75, 4.80, 4.90, 5.30, 5.25]) / 100
TR = T * R


@pytest.fixture
def interp():
    return TRInterpolator(T, TR, cutoff=3.0)


def test_passes_through_knots(interp):
    assert np.allclose(interp.tr(T), TR, atol=1e-14)


def test_linear_between_short_end_knots(interp):
    mid = 0.5 * (T[6] + T[7])  # between 1Y and 2Y
    assert interp.tr(mid) == pytest.approx(0.5 * (TR[6] + TR[7]), abs=1e-14)


def test_short_end_forward_is_piecewise_constant(interp):
    slope = (TR[7] - TR[6]) / (T[7] - T[6])  # 1Y to 2Y
    t = np.linspace(T[6], T[7], 7, endpoint=False)
    assert np.allclose(interp.forward(t), slope, atol=1e-14)


def test_short_end_matches_np_interp(interp):
    t = np.linspace(T[0], 3.0, 301)
    assert np.allclose(interp.tr(t), np.interp(t, T, TR), rtol=0, atol=1e-15)


def test_short_end_forward_right_continuous_at_knots(interp):
    short = T[T < 3.0]
    nxt = T[1 : len(short) + 1]
    slopes_right = (np.interp(nxt, T, TR) - np.interp(short, T, TR)) / (nxt - short)
    assert np.allclose(interp.forward(short), slopes_right, rtol=0, atol=1e-13)


def test_forward_continuous_at_cutoff(interp):
    eps = 1e-9
    jump = interp.forward(3.0 + eps) - interp.forward(3.0 - eps)
    assert abs(jump) < 1e-8


def test_forward_flat_at_last_knot(interp):
    h = 1e-4
    slope_of_forward = (interp.forward(30.0) - interp.forward(30.0 - h)) / h
    assert abs(slope_of_forward) < 1e-5


@pytest.mark.parametrize("t_end", [0.05, 0.1, 0.25, 1.7, 3.0, 4.2, 12.0, 30.0, 35.0])
def test_forward_integrates_to_tr(interp, t_end):
    breaks = [x for x in T if x < t_end]
    integral, _ = quad(lambda u: float(interp.forward(u)), 0.0, t_end, points=breaks, limit=200)
    assert integral == pytest.approx(float(interp.tr(t_end)), abs=1e-10)


def test_left_extrapolation_keeps_zero_rate_flat(interp):
    t = np.array([0.01, 0.05, 0.08])  # all before the first knot (1M)
    assert np.allclose(interp.tr(t) / t, R[0], atol=1e-14)


def test_right_extrapolation_keeps_forward_flat(interp):
    assert np.allclose(interp.forward([31.0, 40.0]), interp.forward(30.0), atol=1e-14)


def test_no_cutoff_means_linear_everywhere():
    lin = TRInterpolator(T, TR, cutoff=None)
    mid = 0.5 * (T[-2] + T[-1])
    assert lin.tr(mid) == pytest.approx(0.5 * (TR[-2] + TR[-1]), abs=1e-14)


@pytest.mark.parametrize(
    "T_bad, TR_bad, cutoff, message",
    [
        (T[::-1], TR, 3.0, "strictly increasing"),
        (T, TR[:-1], 3.0, "same length"),
        (T, TR, 4.0, "must be one of the knots"),
        (T, TR, T[0], "must not be the first knot"),
    ],
)
def test_bad_inputs_raise(T_bad, TR_bad, cutoff, message):
    with pytest.raises(ValueError, match=message):
        TRInterpolator(T_bad, TR_bad, cutoff=cutoff)
