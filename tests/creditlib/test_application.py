from decimal import Decimal as D

import pytest

from creditlib.application import ApplicationError, parse_application


def raw(**over):
    base = {"applicant_id": "A-1", "amount": "12,000.00", "term_months": "36", "annual_income": "60000",
            "credit_score": "720", "purpose": " Auto ", "monthly_debts": "450.50"}
    base.update(over)
    return base


def test_parse_valid_application():
    app = parse_application(raw())
    assert app.amount == D("12000.00") and app.term_months == 36 and app.credit_score == 720
    assert app.purpose == "auto" and app.monthly_debts == D("450.50")
    assert app.gross_monthly_income == D("5000")


def test_monthly_debts_default_zero():
    r = raw()
    del r["monthly_debts"]
    assert parse_application(r).monthly_debts == D("0")


@pytest.mark.parametrize("field,value", [
    ("amount", "0"), ("amount", "10.001"), ("amount", "abc"), ("term_months", "361"), ("term_months", "3.5"),
    ("credit_score", "299"), ("purpose", "vacation"), ("monthly_debts", "-1"), ("applicant_id", "  "),
])
def test_invalid_fields_name_the_field(field, value):
    with pytest.raises(ApplicationError) as err:
        parse_application(raw(**{field: value}))
    assert err.value.field == field


def test_missing_field_reported_before_invalid_value():
    r = raw(amount="abc")
    del r["purpose"]
    with pytest.raises(ApplicationError) as err:
        parse_application(r)
    assert err.value.field == "purpose"
