"""scripts/price_bond.py: agreement with the stored results, and the rich / cheap wording."""

from pathlib import Path

import pandas as pd
import price_bond as pb
import pytest

from hwoas.pricing.risk import KEYS
from hwoas.study import load_study

ROOT = Path(__file__).resolve().parents[1]


def read(name: str, index: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / f"{name}.csv").set_index(index)


@pytest.mark.bloomberg
@pytest.mark.slow
def test_report_at_the_bval_mid_equals_the_stored_results():
    study = load_study()
    r = pb.analyse(study, study.prices["hp_mid"])
    oas = read("oas_deep_dive", "price_source").loc["BVAL mid (HP)"]
    assert (r.spread.oas_bp, r.z_spread_bp) == pytest.approx((oas["oas_bp"], oas["z_spread_bp"]), abs=1e-3)
    risk = read("risk_deep_dive", "bond").loc["callable"]
    assert r.risk.duration == pytest.approx(risk["effective_duration"], abs=1e-3)
    assert r.risk.convexity == pytest.approx(risk["effective_convexity"], abs=1e-2)
    hedge = read("hedge_deep_dive", "measure")["value"]                      # USD 10 million face
    assert 10 * r.hedge == pytest.approx([hedge[f"swap_notional_{int(k)}y"] for k in KEYS], abs=1e-3)
    assert r.vega * 1e5 == pytest.approx(hedge["vega"], abs=0.1)
    line = read("pricing_estimates", "case").loc["sigma x 1"].set_index("method").loc["line on moneyness_bp"]
    assert (r.value.fair_oas_bp, r.value.fair_price) == pytest.approx((line["oas_bp"], line["clean_price"]), abs=1e-3)
    loo = read("pricing_leave_one_out", "axis").loc["moneyness_bp", "price_error"]
    assert r.value.largest_miss == pytest.approx(loo.abs().max(), abs=1e-4)
    text = pb.render(study, r, 10)
    assert "OAS 22.7 bp" in text and "DV01 $1,665" in text and "quote is rich: +0.125" in text


def test_verdict():
    value = pb.Value(fair_oas_bp=30.0, fair_price=99.25, largest_miss=0.03)
    assert [value.verdict(p) for p in (99.40, 99.27, 99.10)] == ["rich", "in line", "cheap"]
