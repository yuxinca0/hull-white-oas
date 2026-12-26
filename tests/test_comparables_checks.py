"""Line fit on other dates and assumptions: the stored results of scripts/comparables_checks.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import comparables_checks as cc                                    # noqa: E402

read = lambda f: pd.read_csv(ROOT / "results" / f"{f}.csv")


def test_line_matches_numpy_polyfit():
    t = pd.DataFrame({"x": [0.0, 1.0, 2.0, 4.0], "oas_bp": [5.0, 4.0, 3.5, 1.0]}, index=list("abcd"))
    s, res, slope = cc.line(t, "x", list("abc"), "d")
    b1, b0 = np.polyfit(t["x"][:3], t["oas_bp"][:3], 1)
    assert (s, slope) == pytest.approx((b0 + 4 * b1, b1), rel=1e-12)
    assert res == pytest.approx(np.abs(t["oas_bp"][:3] - b0 - b1 * t["x"][:3]).max(), rel=1e-12)


def test_valuation_date_agrees_with_the_production_line():
    prod = read("pricing_estimates").query("case == 'sigma x 1'").set_index("method")
    h = read("comparables_history").query("date == '2026-11-23'").set_index("axis")
    for axis in cc.AXES:
        assert h.loc[axis, "line_oas_bp"] == pytest.approx(prod.loc[f"line on {axis}", "oas_bp"], abs=0.03)
        assert h.loc[axis, "target_richer_by"] == pytest.approx(99.3805 - prod.loc[f"line on {axis}", "clean_price"], abs=1e-3)


def test_moneyness_beats_duration_on_every_date():
    e = read("comparables_history").pivot(index="date", columns="axis", values="loo_rms_price")
    assert len(e) == 16 and (e["moneyness_bp"] < e["effective_duration"]).all()


def test_richness_is_largest_on_the_valuation_date():
    r = read("comparables_history").query("axis == 'moneyness_bp'").set_index("date")["target_richer_by"]
    assert r.idxmax() == "2026-11-23" and r["2026-11-20"] < 0.02


def test_target_is_the_richest_under_every_assumption():
    a = read("comparables_assumptions")
    assert a["order"].nunique() == 1 and a["target_richer_by_bp"].between(6.5, 8.5).all()
    base = a.iloc[0]
    rules = read("call_behaviour").query("bond == 'FHLB 5 09/28/29' and rule == 'swap' and value == 0")
    assert a.set_index("case").loc["call rule: swap 0", cc.TARGET] == pytest.approx(rules["oas_bp"].iloc[0], abs=0.03)
    assert base[cc.TARGET] == pytest.approx(22.688, abs=1e-3)


def test_subsets_that_bracket_the_target_agree():
    s = read("comparables_subsets")
    p = s.loc[s["target_inside_range"], "clean_price"]
    assert p.max() - p.min() < 0.015
