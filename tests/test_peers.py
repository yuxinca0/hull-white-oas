"""Peer FHLB callables: short final coupon and repricing at the solved OAS and Z-spread."""

import numpy as np
import pytest

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs, year
from hwoas.model.hull_white import HullWhite
from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive, load_peers
from hwoas.pricing.callable_bond import market_dirty_price, model_dirty_price, solve_oas, solve_z_spread

SIGMA, A = 0.012175, 0.03

pytestmark = pytest.mark.bloomberg


@pytest.fixture(scope="module")
def peers():
    return load_peers()


@pytest.fixture(scope="module")
def hw():
    ci = formal_inputs()
    return HullWhite(bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff), A, SIGMA)


def test_peer_terms_loaded(peers):
    assert [b.name for b, _ in peers] == ["FHLB 4.5 08/27/29", "FHLB 5.22 08/29/29", "FHLB 5 06/29/29"]
    for b, px in peers:
        assert px["bid"] < px["mid"] < px["ask"]
        assert b.notice_days == 5
        assert len(b.call_dates) >= 7 and b.call_dates[-1] < b.coupon_dates[-1]


def test_short_final_coupon_30_360(peers):
    by = {b.name: b for b, _ in peers}
    _, a = by["FHLB 5.22 08/29/29"].cashflows()          # 03/29/29 -> 08/29/29 = 150 days
    assert a[-1] == pytest.approx(100 + 5.22 * 150 / 360)
    _, a = by["FHLB 5 06/29/29"].cashflows()             # 03/29/29 -> 06/29/29 = 90 days
    assert a[-1] == pytest.approx(100 + 5.0 * 90 / 360)
    _, a = by["FHLB 4.5 08/27/29"].cashflows()           # on cycle: every coupon is 2.25
    assert np.allclose(a[:-1], 2.25) and a[-1] == pytest.approx(102.25)


def test_deep_dive_cash_flows_unchanged():
    b, _ = load_deep_dive()
    _, a = b.cashflows()
    assert np.allclose(a, [2.5] * 5 + [102.5])


@pytest.mark.slow
@pytest.mark.parametrize("i", range(3))
def test_peer_reprices_at_oas_and_z_spread(hw, peers, i):
    b, px = peers[i]
    target = market_dirty_price(b, px["mid"])
    r = solve_oas(hw, b, px["mid"])
    assert model_dirty_price(hw, b, r.oas_bp / 1e4) == pytest.approx(target, abs=1e-6)
    z = solve_z_spread(hw, b, px["mid"]) / 1e4
    dates, amt = b.cashflows()
    closed = sum(a * float(hw.P0(year(d))) * np.exp(-z * year(d)) for d, a in zip(dates, amt))
    assert closed / float(hw.P0(year(SETTLEMENT))) == pytest.approx(target, abs=1e-6)
    assert 1e4 * z > r.oas_bp                              # option cost > 0
