"""Calendar helpers: payment frequencies, month arithmetic and day-count conventions."""
from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import Decimal
from enum import Enum


class Frequency(Enum):
    """How often installments fall due. The value is the number of periods per year."""

    WEEKLY = 52
    BIWEEKLY = 26
    MONTHLY = 12
    QUARTERLY = 4
    ANNUAL = 1

    @property
    def periods_per_year(self) -> int:
        return self.value


#: Months between installments for the month-based frequencies.
_MONTH_STEP = {Frequency.MONTHLY: 1, Frequency.QUARTERLY: 3, Frequency.ANNUAL: 12}
#: Days between installments for the week-based frequencies.
_DAY_STEP = {Frequency.WEEKLY: 7, Frequency.BIWEEKLY: 14}


class DayCount(Enum):
    """Day-count conventions used to turn a date range into a fraction of a year."""

    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"


def is_leap_year(year: int) -> bool:
    """Gregorian leap year: divisible by 4, except centuries not divisible by 400."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1]


def add_months(start: date, months: int) -> date:
    """Move ``start`` by a whole number of months (negative moves back).

    The day of month is kept when it exists in the target month and clamped to
    the month's last day otherwise, so Jan 31 + 1 month is Feb 28 (Feb 29 in a
    leap year).
    """
    index = start.year * 12 + (start.month - 1) + months
    year, month0 = divmod(index, 12)
    month = month0 + 1
    return date(year, month, min(start.day, days_in_month(year, month)))


def days_between(start: date, end: date) -> int:
    """Actual calendar days from ``start`` to ``end`` (negative if end is earlier)."""
    return (end - start).days


def months_between(start: date, end: date) -> int:
    """Whole months completed from ``start`` to ``end``.

    A month counts as completed once the same day of month is reached (or the
    month's last day, when the start day does not exist in that month).
    Raises ValueError if ``end`` is before ``start``.
    """
    if end < start:
        raise ValueError("end must not be before start")
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if add_months(start, months) > end:
        months -= 1
    return months


def year_fraction(start: date, end: date, convention: DayCount = DayCount.ACT_365) -> Decimal:
    """Fraction of a year between two dates under a day-count convention.

    ACT/365 and ACT/360 divide actual days by 365 or 360. 30/360 uses the US
    bond basis: a start day of 31 becomes 30, and an end day of 31 becomes 30
    when the (adjusted) start day is 30. The result is not rounded.
    Raises ValueError if ``end`` is before ``start``.
    """
    if end < start:
        raise ValueError("end must not be before start")
    if convention is DayCount.ACT_365:
        return Decimal(days_between(start, end)) / Decimal(365)
    if convention is DayCount.ACT_360:
        return Decimal(days_between(start, end)) / Decimal(360)
    d1 = min(start.day, 30)
    d2 = 30 if end.day == 31 and d1 == 30 else end.day
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return Decimal(days) / Decimal(360)


def due_dates(first_due: date, count: int, frequency: Frequency = Frequency.MONTHLY) -> list[date]:
    """The first ``count`` due dates starting at ``first_due``.

    Month-based frequencies are always computed from ``first_due`` (not from
    the previous date), so a loan first due on the 31st returns to the 31st in
    long months instead of drifting to the 28th. Raises ValueError if
    ``count`` is negative.
    """
    if count < 0:
        raise ValueError("count must not be negative")
    if frequency in _MONTH_STEP:
        step = _MONTH_STEP[frequency]
        return [add_months(first_due, i * step) for i in range(count)]
    step_days = _DAY_STEP[frequency]
    return [first_due + timedelta(days=i * step_days) for i in range(count)]
