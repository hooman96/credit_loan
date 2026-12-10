from decimal import Decimal as D

import pytest

from creditlib.money import (
    BANKERS_POLICY, format_money, rate_from_percent, require_positive, round_money, split_evenly, to_decimal,
)


def test_to_decimal_accepts_str_int_decimal():
    assert to_decimal(" 12.50 ") == D("12.50")
    assert to_decimal(7) == D(7)
    assert to_decimal(D("1.1")) == D("1.1")


@pytest.mark.parametrize("bad", [1.5, True, None, [1]])
def test_to_decimal_rejects_non_numbers_by_type(bad):
    with pytest.raises(TypeError):
        to_decimal(bad)


@pytest.mark.parametrize("bad", ["abc", "NaN", "Infinity"])
def test_to_decimal_rejects_bad_strings(bad):
    with pytest.raises(ValueError):
        to_decimal(bad)


def test_round_money_is_half_up_by_default():
    assert round_money("2.345") == D("2.35")
    assert round_money("-2.345") == D("-2.35")
    assert round_money("2.345", BANKERS_POLICY) == D("2.34")


def test_require_positive_rejects_zero():
    with pytest.raises(ValueError):
        require_positive("0", "x")


def test_rate_from_percent():
    assert rate_from_percent("6.5") == D("0.065")


def test_split_evenly_gives_leftover_cents_to_first_parts():
    assert split_evenly("100", 3) == [D("33.34"), D("33.33"), D("33.33")]
    assert sum(split_evenly("10.01", 4)) == D("10.01")
    with pytest.raises(ValueError):
        split_evenly("1", 0)


def test_format_money():
    assert format_money("1234.5") == "$1,234.50"
    assert format_money("-0.456") == "-$0.46"
