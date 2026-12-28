"""Tests for hwoas.pricing.risk: formulas on known functions, a bond with a closed form, and the swap hedge."""

import numpy as np
import pytest

from hwoas.curve.sofr_curve import year
from hwoas.pricing.bonds import SETTLEMENT
from hwoas.pricing.risk import (
    KEYS,
    BumpedCurve,
    ParSwap,
    bond_risk,
    dv01,
    effective_convexity,
    effective_duration,
    hedge_ratios,
    key_rate_dv01s,
)
from hwoas.study import load_study


class FlatCurve:
    def df(self, t):
        return np.exp(-0.04 * np.asarray(t, dtype=float))


def test_central_differences_are_exact_for_a_quadratic_price():
    """P(y) = 100 (1 - D y + C y^2 / 2) has duration D and convexity C; DV01 = D P / 10,000."""
    D, C, bp = 1.7, -50.0, 25.0
    down, base, up = (100 * (1 - D * y + C * y * y / 2) for y in (-bp / 1e4, 0.0, bp / 1e4))
    assert effective_duration(down, base, up, bp) == pytest.approx(D, rel=1e-12)
    assert effective_convexity(down, base, up, bp) == pytest.approx(C, rel=1e-8)
    assert dv01(down, up, bp) == pytest.approx(D * 100 / 1e4, rel=1e-12)


def test_par_swap_is_worth_zero_and_payer_gains_when_rates_rise():
    curve = FlatCurve()
    for n in KEYS:
        swap = ParSwap.at_par(curve, n)
        assert abs(swap.pay_fixed_value(curve)) < 1e-12
        assert swap.pay_fixed_value(BumpedCurve(curve, 10)) > 0 > swap.pay_fixed_value(BumpedCurve(curve, -10))


def test_hedge_offsets_every_key_rate():
    """Synthetic bond: a 5% annual three-year bond on a flat curve; hedged DV01 is zero at each key tenor."""
    curve, t = FlatCurve(), np.arange(1, 4)
    bond = key_rate_dv01s(lambda c: float(5 * c.df(t).sum() + 100 * c.df(3)), curve)
    swaps = np.column_stack([key_rate_dv01s(ParSwap.at_par(curve, n).fixed_leg, curve) for n in KEYS])
    assert np.abs(bond - swaps @ hedge_ratios(bond, swaps)).max() < 1e-15


@pytest.mark.bloomberg
def test_bond_without_the_call_matches_its_closed_form():
    """Zero-rate moves of a fixed cash flow: duration = PV-weighted time from settlement, convexity = PV-weighted
    time squared (differences of order bp^2)."""
    st, s = load_study(), 0.0023
    dates, amounts = st.bond.cashflows()
    t = np.array([year(d) for d in dates])
    tau = t - year(SETTLEMENT)
    pv = amounts * st.model.P0(t) * np.exp(-s * t)
    k = bond_risk(st.model, st.bond, s, callable_=False)
    assert k.duration == pytest.approx(pv @ tau / pv.sum(), rel=2e-5)
    assert k.convexity == pytest.approx(pv @ tau ** 2 / pv.sum(), rel=2e-3)
