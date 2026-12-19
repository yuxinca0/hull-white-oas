"""Street-convention yields and durations (pricing/conventions.py)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive
from hwoas.pricing.conventions import (flows_to, modified_duration, price_from_yield, yield_from_price,
                                       yield_to_worst)

BOND, PX = load_deep_dive()
DIRTY = PX["hp_mid"] + BOND.accrued(SETTLEMENT)


def test_flows_to_maturity_match_bond_cash_flows():
    n, cf = flows_to(BOND, date(2029, 9, 28))
    assert np.allclose(cf, BOND.cashflows()[1]) and n[0] == pytest.approx(124 / 180)   # 11/24/26 -> 3/28/27


def test_flows_to_mid_period_call_include_accrued():
    n, cf = flows_to(BOND, date(2027, 12, 28))       # 3 months after the 9/28/27 coupon
    assert np.allclose(cf, [2.5, 2.5, 101.25])


@pytest.mark.parametrize("end", [date(2027, 9, 28), date(2029, 9, 28)])
def test_yield_round_trip_and_duration(end):
    n, cf = flows_to(BOND, end)
    y = yield_from_price(n, cf, DIRTY)
    assert price_from_yield(n, cf, y) == pytest.approx(DIRTY, abs=1e-9)
    h = 1e-5
    fd = -(price_from_yield(n, cf, y + h) - price_from_yield(n, cf, y - h)) / (2 * h * DIRTY)
    assert modified_duration(n, cf, y) == pytest.approx(fd, rel=1e-7)


def test_yield_to_worst_picks_maturity_below_par_and_first_call_above():
    assert yield_to_worst(BOND, DIRTY)[0] == date(2029, 9, 28)                          # clean 99.38
    assert yield_to_worst(BOND, 101.0 + BOND.accrued(SETTLEMENT))[0] == date(2027, 9, 28)


def test_effective_duration_column_matches_risk_results():
    from pathlib import Path
    res = Path(__file__).resolve().parents[1] / "results"
    d = pd.read_csv(res / "duration_comparison.csv").set_index("shift_bp")
    r = pd.read_csv(res / "risk_deep_dive.csv").set_index("bond")
    assert d.loc[0, "effective_duration"] == pytest.approx(r.loc["callable", "effective_duration"], abs=1e-3)
