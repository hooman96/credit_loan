from datetime import date
from decimal import Decimal as D

import pytest

from creditlib.amortization import build_schedule
from creditlib.prepayment import PenaltyTerms, Strategy, apply_prepayment, interest_saved, periods_to_payoff, prepayment_penalty


def test_penalty_window_is_exclusive_at_end():
    terms = PenaltyTerms(rate=D("0.02"), window_months=24)
    assert prepayment_penalty("5000", 23, terms) == D("100.00")
    assert prepayment_penalty("5000", 24, terms) == D("0.00")


def test_shorten_keeps_payment_and_finishes_early():
    s = build_schedule("10000", "0.06", 36)
    r = apply_prepayment(s, 12, "2000", "0.06")
    assert r[:12] == s[:12]
    assert len(r) == 29
    assert all(row.payment == D("304.22") for row in r[12:-1])
    assert r[-1].balance == D("0")
    assert interest_saved(s, r) == D("218.89")


def test_recast_keeps_term_and_lowers_payment():
    s = build_schedule("10000", "0.06", 36, first_due=date(2024, 1, 31))
    r = apply_prepayment(s, 12, "2000", "0.06", Strategy.RECAST)
    assert len(r) == 36
    assert r[12].payment == D("215.58")
    assert r[12].due_date == date(2025, 1, 31) and r[13].due_date == date(2025, 2, 28)
    assert r[-1].balance == D("0")


def test_prepayment_must_be_less_than_balance():
    s = build_schedule("1000", "0.06", 12)
    with pytest.raises(ValueError):
        apply_prepayment(s, 6, "1000", "0.06")


def test_periods_to_payoff():
    assert periods_to_payoff("10000", "0.06", "304.22") == 36
    with pytest.raises(ValueError):
        periods_to_payoff("10000", "0.12", "100")
