from datetime import date
from decimal import Decimal as D

import pytest

from creditlib.ledger import EntryKind, LoanLedger


def funded():
    led = LoanLedger("L1", "0.0365")
    led.disburse(date(2024, 1, 1), "10000")
    return led


def test_interest_accrues_on_principal_act_365():
    led = funded()
    assert led.accrue_interest(date(2024, 1, 31)) == D("30.00")
    assert led.balances.interest == D("30.00")


def test_payment_accrues_then_allocates():
    led = funded()
    led.assess_fee(date(2024, 1, 15), "25", "late")
    a = led.post_payment(date(2024, 1, 31), "500")
    assert a.applied == {"fees": D("25"), "interest": D("30.00"), "principal": D("445.00")}
    assert led.balances.principal == D("9555.00")
    assert [e.kind for e in led.entries] == [EntryKind.DISBURSEMENT, EntryKind.FEE, EntryKind.INTEREST, EntryKind.PAYMENT]


def test_payoff_amount_does_not_mutate():
    led = funded()
    assert led.payoff_amount(date(2024, 1, 31)) == D("10030.00")
    assert led.balances.interest == D("0")
    assert len(led.entries) == 1


def test_overpayment_rejected_without_posting():
    led = funded()
    with pytest.raises(ValueError):
        led.post_payment(date(2024, 1, 31), "10030.01")
    assert len(led.entries) == 1


def test_backdated_postings_and_double_disbursement_rejected():
    led = funded()
    led.accrue_interest(date(2024, 2, 1))
    with pytest.raises(ValueError):
        led.assess_fee(date(2024, 1, 20), "25")
    with pytest.raises(ValueError):
        led.disburse(date(2024, 3, 1), "100")


def test_history_filter():
    led = funded()
    led.post_payment(date(2024, 1, 31), "100")
    assert [e.kind for e in led.history(EntryKind.PAYMENT)] == [EntryKind.PAYMENT]
