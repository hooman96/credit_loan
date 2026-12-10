from decimal import Decimal as D

import pytest

from creditlib.allocation import Balances, allocate_payment


def owed():
    return Balances(fees=D("25"), interest=D("50"), principal=D("1000"))


def test_default_waterfall_fees_interest_principal():
    a = allocate_payment("100", owed())
    assert a.applied == {"fees": D("25"), "interest": D("50"), "principal": D("25")}
    assert a.remaining == Balances(D("0"), D("0"), D("975"))
    assert a.unapplied == D("0")


def test_partial_payment_stops_in_first_bucket():
    a = allocate_payment("10", owed())
    assert a.applied["fees"] == D("10") and a.applied["interest"] == D("0")


def test_custom_order_and_overpayment():
    a = allocate_payment("1100", owed(), order=("principal", "interest", "fees"))
    assert a.applied["principal"] == D("1000")
    assert a.unapplied == D("25")
    assert a.total_applied == D("1075")


def test_invalid_inputs():
    with pytest.raises(ValueError):
        allocate_payment("-1", owed())
    with pytest.raises(ValueError):
        allocate_payment("1", owed(), order=("fees", "fees", "principal"))
    with pytest.raises(ValueError):
        Balances(fees=D("-1"))
