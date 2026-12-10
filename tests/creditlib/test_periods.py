from datetime import date
from decimal import Decimal as D

import pytest

from creditlib.periods import DayCount, Frequency, add_months, due_dates, is_leap_year, months_between, year_fraction


def test_leap_years():
    assert is_leap_year(2024) and is_leap_year(2000)
    assert not is_leap_year(1900) and not is_leap_year(2023)


def test_add_months_clamps_to_month_end():
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 3, 15), -3) == date(2023, 12, 15)
    assert add_months(date(2024, 11, 30), 14) == date(2026, 1, 30)


def test_months_between_counts_completed_months():
    assert months_between(date(2024, 1, 15), date(2024, 3, 14)) == 1
    assert months_between(date(2024, 1, 15), date(2024, 3, 15)) == 2
    assert months_between(date(2024, 1, 31), date(2024, 2, 29)) == 1
    with pytest.raises(ValueError):
        months_between(date(2024, 2, 1), date(2024, 1, 1))


def test_year_fraction_conventions():
    start, end = date(2024, 1, 1), date(2024, 3, 1)
    assert year_fraction(start, end) == D(60) / D(365)
    assert year_fraction(start, end, DayCount.ACT_360) == D(60) / D(360)
    assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), DayCount.THIRTY_360) == D(60) / D(360)
    with pytest.raises(ValueError):
        year_fraction(end, start)


def test_due_dates_monthly_do_not_drift():
    dates = due_dates(date(2024, 1, 31), 4)
    assert dates == [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31), date(2024, 4, 30)]


def test_due_dates_biweekly_and_quarterly():
    assert due_dates(date(2024, 1, 5), 3, Frequency.BIWEEKLY) == [date(2024, 1, 5), date(2024, 1, 19), date(2024, 2, 2)]
    assert due_dates(date(2024, 1, 15), 2, Frequency.QUARTERLY) == [date(2024, 1, 15), date(2024, 4, 15)]
    assert due_dates(date(2024, 1, 15), 0) == []
