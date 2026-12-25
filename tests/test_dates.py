"""Tests for hwoas.dates: calendar, rolling and swap schedules against Bloomberg (SWPM, ICVS)."""

from datetime import date

import pytest

from hwoas.curve.sofr_curve import replication_inputs
from hwoas.dates import (act360, add_business_days, fd_holidays, is_business_day, modified_following,
                         subtract_business_days, swap_schedule)
from hwoas.marketdata import sofr as md

EFFECTIVE = date(2026, 11, 25)


def test_holidays_2026_2027():
    h26, h27 = fd_holidays(2026), fd_holidays(2027)
    assert date(2026, 11, 26) in h26          # Thanksgiving
    assert date(2026, 11, 11) in h26          # Veterans Day (no SOFR fixing)
    assert date(2026, 10, 12) in h26          # Columbus Day (no SOFR fixing)
    assert date(2026, 12, 25) in h26
    assert date(2027, 11, 25) in h27          # Thanksgiving: 1Y swap rolls to 11/26
    assert date(2027, 6, 18) not in h27       # Juneteenth on Saturday is not observed (Fed)


def test_subtract_business_days():
    assert subtract_business_days(date(2027, 9, 28), 5) == date(2027, 9, 21)     # no holiday
    assert subtract_business_days(date(2028, 12, 28), 5) == date(2028, 12, 20)   # skips Christmas (Monday)
    assert subtract_business_days(date(2027, 11, 27), 5) == date(2027, 11, 19)   # from a Saturday, skips Thanksgiving
    assert subtract_business_days(date(2027, 9, 28), 0) == date(2027, 9, 28)
    with pytest.raises(ValueError):
        subtract_business_days(date(2027, 9, 28), -1)


def test_spot_date_and_rolls():
    assert add_business_days(date(2026, 11, 23), 2) == EFFECTIVE
    assert modified_following(date(2026, 12, 25)) == date(2026, 12, 28)   # 1M swap
    assert modified_following(date(2027, 9, 25)) == date(2027, 9, 27)     # 10M swap
    assert modified_following(date(2027, 10, 31)) == date(2027, 10, 29)   # month end: back
    assert not is_business_day(date(2027, 11, 25))


def test_swpm_1y_and_2y_schedules():
    (s, e, p), = swap_schedule(EFFECTIVE, 1, "YR")
    assert (s, e, p) == (date(2026, 11, 25), date(2027, 11, 26), date(2027, 11, 30))
    assert (e - s).days == 366
    periods = swap_schedule(EFFECTIVE, 2, "YR")
    assert periods[1] == (date(2027, 11, 26), date(2028, 11, 27), date(2028, 11, 29))
    assert (periods[1][1] - periods[1][0]).days == 367
    assert act360(*periods[0][:2]) == pytest.approx(366 / 360)


def test_18m_has_front_stub():
    periods = swap_schedule(EFFECTIVE, 18, "MO")
    assert [p[:2] for p in periods] == [(date(2026, 11, 25), date(2027, 5, 25)),
                                        (date(2027, 5, 25), date(2028, 5, 25))]


@pytest.mark.parametrize("version", ["futures_ois", "ois"])
def test_knot_dates_match_bloomberg(version):
    inputs = replication_inputs(version)
    assert inputs.knot_dates == list(md.read_stripped(version)["date"])
