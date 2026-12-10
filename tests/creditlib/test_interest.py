from datetime import date
from decimal import Decimal as D

import pytest

from creditlib.interest import apr, compound_amount, effective_annual_rate, periodic_rate, simple_interest
from creditlib.periods import DayCount


def test_periodic_rate():
    assert periodic_rate("0.12", 12) == D("0.01")
    with pytest.raises(ValueError):
        periodic_rate("-0.01", 12)


def test_simple_interest_act_365_and_360():
    assert simple_interest("10000", "0.05", date(2024, 1, 1), date(2024, 3, 1)) == D("82.19")
    assert simple_interest("10000", "0.05", date(2024, 1, 1), date(2024, 3, 1), DayCount.ACT_360) == D("83.33")


def test_compound_amount_monthly():
    assert compound_amount("1000", "0.05", 10, 12) == D("1647.01")
    assert compound_amount("1000", "0.05", 0, 12) == D("1000.00")


def test_effective_annual_rate():
    assert effective_annual_rate("0.12", 12) == D("0.1268")


def test_apr_matches_note_rate_without_fees():
    assert apr("10000", "304.22", 36) == D("0.0600")


def test_apr_with_withheld_fee_is_higher():
    assert apr("9800", "304.22", 36) > D("0.0600")


def test_apr_zero_and_negative():
    assert apr("1200", "100", 12) == D("0")
    with pytest.raises(ValueError):
        apr("1200", "99", 12)
