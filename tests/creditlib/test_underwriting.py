from decimal import Decimal as D

import pytest

from creditlib.application import parse_application
from creditlib.underwriting import (
    EligibilityRules, ScoreBand, band_for, debt_to_income, evaluate, max_affordable_payment, max_loan_amount, priced_rate,
)


@pytest.mark.parametrize("score,band", [
    (300, ScoreBand.POOR), (579, ScoreBand.POOR), (580, ScoreBand.FAIR), (669, ScoreBand.FAIR),
    (670, ScoreBand.GOOD), (740, ScoreBand.VERY_GOOD), (799, ScoreBand.VERY_GOOD), (800, ScoreBand.EXCEPTIONAL),
    (850, ScoreBand.EXCEPTIONAL),
])
def test_band_floors_are_inclusive(score, band):
    assert band_for(score) is band


def test_band_for_rejects_bad_scores():
    with pytest.raises(ValueError):
        band_for(851)
    with pytest.raises(TypeError):
        band_for(True)


def test_priced_rate():
    assert priced_rate("0.08", 810) == D("0.0750")
    assert priced_rate("0.08", 600) == D("0.0950")
    assert priced_rate("0.002", 810) == D("0")


def test_dti_and_affordability():
    assert debt_to_income("1500", "4000") == D("0.3750")
    assert debt_to_income("1", "3") == D("0.3333")
    assert max_affordable_payment("5000", "500", "0.36") == D("1300.00")
    assert max_affordable_payment("1000", "500", "0.36") == D("0")
    assert max_loan_amount("5000", "500", "0.36", "0.06", 60) == D("67243.22")
    with pytest.raises(ValueError):
        debt_to_income("100", "0")


def app(**over):
    raw = {"applicant_id": "A", "amount": "10000", "term_months": "36", "annual_income": "60000",
           "credit_score": "700", "purpose": "auto", "monthly_debts": "500"}
    raw.update(over)
    return parse_application(raw)


def test_evaluate_approves_and_prices():
    d = evaluate(app(), "0.06")
    assert d.approved and d.reasons == ()
    assert d.rate == D("0.06") and d.payment == D("304.22")
    assert d.dti == D("0.1608")


def test_evaluate_collects_every_failed_rule():
    d = evaluate(app(credit_score="590", amount="60000", term_months="120", annual_income="14000"), "0.06")
    assert not d.approved
    assert d.reasons == ("score_below_minimum", "amount_out_of_range", "term_too_long", "income_below_minimum",
                         "dti_too_high")


def test_evaluate_custom_rules():
    assert not evaluate(app(), "0.06", EligibilityRules(max_dti=D("0.15"))).approved
