import pandas as pd
import pytest

from hwoas.marketdata.treasury import TENORS, extract_trade_date, filter_point_in_time

T = pd.Timestamp("2026-11-23")


def make_raw(dates, value=4.0):
    idx = pd.to_datetime(dates)
    return pd.DataFrame({c: value for c in TENORS}, index=idx)


def test_no_rows_after_trade_date():
    raw = make_raw(["2026-11-20", "2026-11-23", "2026-11-24"])
    hist = filter_point_in_time(raw, T)
    assert hist.index.max() == T
    assert len(hist) == 2


def test_extract_converts_percent_to_decimal():
    hist = make_raw(["2026-11-23"], value=4.5)
    curve = extract_trade_date(hist, T)
    assert len(curve) == len(TENORS)
    assert curve["par_yield"].eq(0.045).all()
    assert curve["tenor_years"].is_monotonic_increasing


def test_missing_trade_date_raises():
    hist = make_raw(["2026-11-20"])
    with pytest.raises(ValueError, match="No curve"):
        extract_trade_date(hist, T)


def test_missing_value_raises():
    hist = make_raw(["2026-11-23"])
    hist.iloc[0, 3] = float("nan")
    with pytest.raises(ValueError, match="Missing yields"):
        extract_trade_date(hist, T)
