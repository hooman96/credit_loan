from datetime import date
from decimal import Decimal as D

import pytest

from creditlib.amortization import amortize, balance_after, build_schedule, level_payment, present_value, total_interest, total_paid
from creditlib.periods import Frequency


def test_level_payment_known_values():
    assert level_payment("10000", "0.06", 36) == D("304.22")
    assert level_payment("200000", "0.065", 360) == D("1264.14")
    assert level_payment("1200", "0", 12) == D("100.00")


@pytest.mark.parametrize("args", [("0", "0.05", 12), ("1000", "-0.01", 12), ("1000", "0.05", 0)])
def test_level_payment_rejects_bad_inputs(args):
    with pytest.raises(ValueError):
        level_payment(*args)


def test_schedule_retires_balance_exactly():
    s = build_schedule("10000", "0.06", 36)
    assert len(s) == 36
    assert s[0].interest == D("50.00") and s[0].principal == D("254.22")
    assert s[-1].balance == D("0")
    assert s[-1].payment == D("304.18")
    assert sum(r.principal for r in s) == D("10000")
    assert total_interest(s) == D("951.88")
    assert total_paid(s) == D("10951.88")


def test_schedule_due_dates():
    s = build_schedule("1000", "0.12", 3, first_due=date(2024, 1, 31))
    assert [r.due_date for r in s] == [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31)]
    assert build_schedule("1000", "0.12", 3)[0].due_date is None


def test_biweekly_schedule_uses_26_periods_per_year():
    s = build_schedule("2600", "0.26", 2, Frequency.BIWEEKLY)
    assert s[0].interest == D("26.00")


def test_amortize_rejects_payment_below_interest():
    with pytest.raises(ValueError):
        amortize("10000", "0.12", "100")


def test_balance_after():
    s = build_schedule("10000", "0.06", 36)
    assert balance_after(s, 0) == D("10000")
    assert balance_after(s, 1) == D("9745.78")
    with pytest.raises(ValueError):
        balance_after(s, 37)


def test_present_value_of_rounded_up_payment():
    assert present_value("304.22", "0.06", 36) == D("10000.02")  # 304.22 is 304.2193 rounded up
