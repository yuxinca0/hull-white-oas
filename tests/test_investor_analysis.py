"""Issuer call threshold, key-rate hedge and the stored results of scripts/investor_analysis.py."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hwoas.model.hull_white import HullWhite
from hwoas.pricing.callable_bond import model_dirty_price

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("investor_analysis", ROOT / "scripts" / "investor_analysis.py")
ia = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ia)


@pytest.fixture(scope="module")
def market():
    return ia.setup()


def test_call_threshold_moves_price_from_optimal_call_to_bullet(market):
    """Price rises with the threshold; a threshold that is never reached gives the bond without the call
    (production grid; cell averaging on the notice dates leaves a second-order difference of 5e-5)."""
    curve, sigma, bonds = market
    b, hw = bonds[0][0], HullWhite(curve, ia.A, sigma)
    p = [model_dirty_price(hw, replace(b, call_threshold=th), 0.0, True) for th in (0.0, 0.25, 0.5, 1e6)]
    assert p[0] < p[1] < p[2] < p[3]
    assert p[3] == pytest.approx(model_dirty_price(hw, b, 0.0, False), abs=1e-4)


def test_key_rate_bumps_sum_to_parallel_shift(market):
    curve = market[0]
    t = np.array([0.3, 1.0, 1.7, 2.4, 3.0, 4.0])
    total = sum(np.log(ia.BumpedCurve(curve, 10, k).df(t) / curve.df(t)) for k in ia.KEYS)
    assert np.allclose(total, np.log(ia.BumpedCurve(curve, 10).df(t) / curve.df(t)), atol=1e-14)


def test_switch_uses_tradable_sides():
    rob = pd.DataFrame([("base", s, b, v) for b, q in {"main": (30, 24, 17), "peer": (34, 29, 23)}.items()
                        for s, v in zip(("bid", "mid", "ask"), q)], columns=["case", "price", "bond", "oas_bp"])
    r = ia.switches(rob, "main").iloc[0]
    assert (r["buy_new_bp"], r["switch_bp"], r["mid_bp"]) == (6, -7, 5)


def test_hedge_leaves_only_negative_convexity():
    """The matched swaps remove the first-order loss: the hedged position loses in both directions."""
    p = pd.read_csv(ROOT / "results" / "hedged_pnl.csv").set_index("shift_bp")
    assert abs(p.loc[0, "net_usd"]) < 1
    assert (p["net_usd"].drop(0) < 0).all()
    assert (p["net_usd"].drop(0).abs() < 0.45 * p["bond_usd"].drop(0).abs()).all()


def test_stored_results_are_consistent():
    res = ROOT / "results"
    rv = pd.read_csv(res / "relative_value.csv").set_index("bond")
    peers = pd.read_csv(res / "peer_oas.csv").query("price_source == 'BVAL mid (HP)'").set_index("bond")
    assert np.allclose(rv["oas_bp"], peers.loc[rv.index, "oas_bp"], atol=2e-3)
    risk = pd.read_csv(res / "risk_deep_dive.csv").set_index("bond")
    assert rv["effective_duration"].iloc[0] == pytest.approx(risk.loc["callable", "effective_duration"], abs=1e-3)
    h = pd.read_csv(res / "hedge_deep_dive.csv").set_index("measure")["value"]
    assert sum(h[f"key_rate_duration_{k}y"] for k in (1, 2, 3)) == pytest.approx(h["effective_duration"], abs=1e-3)
    rob = pd.read_csv(res / "ranking_robustness.csv").query("price == 'mid'")
    lowest = rob.loc[rob.groupby("case")["oas_bp"].idxmin(), "bond"]
    assert set(lowest) == {"FHLB 5 09/28/29"}
