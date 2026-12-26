"""Least-squares line, input data and stored results of scripts/pricing_analysis.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hwoas.numerics.regression import fit_line
from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive, load_peers

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
import pricing_analysis as pa  # noqa: E402


@pytest.fixture(scope="module")
def comp():
    return pd.read_csv(RES / "pricing_comparables.csv").set_index("bond")


@pytest.fixture(scope="module")
def est():
    return pd.read_csv(RES / "pricing_estimates.csv").set_index(["case", "method"])


def test_fit_line_matches_numpy_polyfit(comp):
    d = comp.query("role == 'comparable'")
    for axis in pa.AXES:
        b1, b0 = np.polyfit(d[axis], d["oas_bp"], 1)
        assert fit_line(d[axis], d["oas_bp"]) == pytest.approx((b0, b1), rel=1e-10)


def test_fit_line_exact_and_residuals_orthogonal():
    x = np.array([1.0, 2.0, 4.0, 7.0])
    assert fit_line(x, 3 - 2 * x) == pytest.approx((3, -2), abs=1e-12)
    y = np.array([1.0, 3.0, 2.0, 8.0])
    b0, b1 = fit_line(x, y)
    r = y - b0 - b1 * x
    assert abs(r.sum()) < 1e-12 and abs(r @ x) < 1e-12


@pytest.mark.parametrize("x, y", [([1.0], [1.0]), ([1.0, 1.0], [1.0, 2.0]), ([1.0, 2.0], [1.0])])
def test_fit_line_rejects_bad_input(x, y):
    with pytest.raises(ValueError):
        fit_line(x, y)


def test_history_agrees_with_valuation_date_prices():
    h = pd.read_csv(pa.BLOOMBERG / "fhlb_bval_history_2026-10-30_2026-11-23.csv")
    assert (h.groupby("name").size() == 16).all() and h["name"].nunique() == 6
    assert (h["bval_bid"] < h["bval_ask"]).all()
    h = h[h["date"] == "2026-11-23"].set_index("name")
    main, px = load_deep_dive()
    for b, p in [(main, px)] + load_peers() + pa.load_extended_peers():
        assert (h.loc[b.name, "bval_bid"], h.loc[b.name, "bval_ask"]) == (p["bid"], p["ask"])


def test_extended_peers_terms():
    for b, _ in pa.load_extended_peers():
        assert b.notice_days == 5 and len(b.call_dates) == 8
        assert b.call_dates[0] > SETTLEMENT and b.call_dates[-1] < b.coupon_dates[-1]
        _, a = b.cashflows()
        assert np.allclose(a[:-1], 50 * b.coupon) and a[-1] == pytest.approx(100 + 50 * b.coupon)


def test_target_price_is_not_an_input(comp):
    """Changing the target's own OAS leaves its fitted OAS unchanged."""
    names = list(comp.index)
    t = comp.copy()
    t.loc[names[0], "oas_bp"] += 50
    a, b = (pa.line_estimate(x, "moneyness_bp", names[0], names[1:])[2] for x in (comp, t))
    assert a == b


def test_stored_results_are_consistent(comp, est):
    peers = pd.read_csv(RES / "relative_value.csv").set_index("bond")
    for c in ("oas_bp", "moneyness_bp", "effective_duration"):
        assert np.allclose(comp.loc[peers.index, c], peers[c], atol=1e-3)
    names = list(comp.index)
    oas = pa.line_estimate(comp, "moneyness_bp", names[0], names[1:])[2]
    assert est.loc[("sigma x 1", "line on moneyness_bp"), "oas_bp"] == pytest.approx(oas, abs=1e-3)
    assert est.loc[("sigma x 1", "closest comparable"), "clean_price"] == pytest.approx(
        comp.loc[pa.CLOSEST, "target_price_at_this_oas"], abs=1e-4)


def test_leave_one_out_errors_within_half_bid_ask():
    d = pd.read_csv(RES / "pricing_leave_one_out.csv").query("axis == 'moneyness_bp'")
    assert len(d) == 5 and (d["price_error"].abs() < d["half_bid_ask"]).all()


def test_estimate_barely_depends_on_sigma(est):
    p = est.xs("line on moneyness_bp", level="method")["clean_price"]
    assert p.max() - p.min() < 0.03


def test_challenge_quotes_fall_on_both_sides_of_the_peers():
    d = pd.read_csv(RES / "pricing_challenges.csv").set_index("quote")
    assert abs(d.loc[99.25, "implied_oas_bp"] - d.loc[99.25, "fitted_oas_bp"]) < 1
    assert d.loc[99.0, "implied_oas_bp"] > d.loc[99.0, "peer_oas_max_bp"]
