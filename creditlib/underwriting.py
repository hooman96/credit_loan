"""Underwriting: credit-score bands, debt-to-income, affordability and eligibility."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from enum import Enum
from typing import Optional

from .amortization import level_payment, present_value
from .application import MAX_SCORE, MIN_SCORE, LoanApplication
from .money import ZERO, Number, RoundingPolicy, require_non_negative, require_positive, round_money

RATIO_PLACES = Decimal("0.0001")
FLOOR_CENTS = RoundingPolicy(places=2, mode=ROUND_DOWN)
BASIS_POINT = Decimal("0.0001")


class ScoreBand(Enum):
    POOR = "poor"
    FAIR = "fair"
    GOOD = "good"
    VERY_GOOD = "very_good"
    EXCEPTIONAL = "exceptional"


#: Lowest score in each band, highest band first. Bands are inclusive of their floor.
BAND_FLOORS: tuple[tuple[int, ScoreBand], ...] = (
    (800, ScoreBand.EXCEPTIONAL),
    (740, ScoreBand.VERY_GOOD),
    (670, ScoreBand.GOOD),
    (580, ScoreBand.FAIR),
    (MIN_SCORE, ScoreBand.POOR),
)

#: Rate adjustment in basis points added to the base rate for each band.
RATE_ADJUSTMENT_BPS: dict[ScoreBand, int] = {
    ScoreBand.EXCEPTIONAL: -50,
    ScoreBand.VERY_GOOD: -25,
    ScoreBand.GOOD: 0,
    ScoreBand.FAIR: 150,
    ScoreBand.POOR: 400,
}


def band_for(score: int) -> ScoreBand:
    """Band for a credit score. Raises TypeError for non-integers (bools included)
    and ValueError outside 300..850 inclusive."""
    if isinstance(score, bool) or not isinstance(score, int):
        raise TypeError("score must be an int")
    if not MIN_SCORE <= score <= MAX_SCORE:
        raise ValueError(f"score must be between {MIN_SCORE} and {MAX_SCORE}, got {score}")
    for floor, band in BAND_FLOORS:
        if score >= floor:
            return band
    raise AssertionError("unreachable: BAND_FLOORS covers the valid range")


def priced_rate(base_rate: Number, score: int) -> Decimal:
    """Base annual rate plus the band's adjustment. Never below zero."""
    base = require_non_negative(base_rate, "base_rate")
    rate = base + RATE_ADJUSTMENT_BPS[band_for(score)] * BASIS_POINT
    return max(rate, ZERO)


def debt_to_income(monthly_debts: Number, gross_monthly_income: Number) -> Decimal:
    """Monthly debt payments divided by gross monthly income, rounded half-up to 4 places.

    Raises ValueError for negative debts or non-positive income.
    """
    debts = require_non_negative(monthly_debts, "monthly_debts")
    income = require_positive(gross_monthly_income, "gross_monthly_income")
    return (debts / income).quantize(RATIO_PLACES, rounding=ROUND_HALF_UP)


def max_affordable_payment(gross_monthly_income: Number, monthly_debts: Number, max_dti: Number) -> Decimal:
    """Largest new monthly payment that keeps DTI at or under ``max_dti``.

    Rounded down to cents and never negative.
    """
    income = require_positive(gross_monthly_income, "gross_monthly_income")
    debts = require_non_negative(monthly_debts, "monthly_debts")
    limit = require_non_negative(max_dti, "max_dti")
    room = income * limit - debts
    return round_money(max(room, ZERO), FLOOR_CENTS)


def max_loan_amount(
    gross_monthly_income: Number, monthly_debts: Number, max_dti: Number, annual_rate: Number, term_months: int
) -> Decimal:
    """Largest monthly-payment loan the borrower can afford, rounded down to cents. Zero when
    there is no payment room."""
    payment = max_affordable_payment(gross_monthly_income, monthly_debts, max_dti)
    if payment == 0:
        return round_money(0)
    return present_value(payment, annual_rate, term_months, policy=FLOOR_CENTS)


@dataclass(frozen=True)
class EligibilityRules:
    min_score: int = 620
    max_dti: Decimal = Decimal("0.43")
    min_amount: Decimal = Decimal("1000")
    max_amount: Decimal = Decimal("50000")
    max_term_months: int = 84
    min_annual_income: Decimal = Decimal("15000")


@dataclass(frozen=True)
class Decision:
    """Underwriting outcome. ``reasons`` lists every rule that failed, in rule order.

    ``rate`` and ``payment`` are the priced annual rate and the level monthly
    payment of the requested loan, and ``dti`` the debt-to-income ratio
    including that payment.
    """

    approved: bool
    reasons: tuple[str, ...]
    rate: Decimal
    payment: Decimal
    dti: Decimal


def evaluate(app: LoanApplication, base_rate: Number, rules: Optional[EligibilityRules] = None) -> Decision:
    """Check an application against ``rules`` (defaults when None) and price it.

    Rules, each adding its reason code when it fails: score below
    ``min_score`` ("score_below_minimum"); amount outside ``min_amount`` to
    ``max_amount`` inclusive ("amount_out_of_range"); term longer than
    ``max_term_months`` ("term_too_long"); annual income below
    ``min_annual_income`` ("income_below_minimum"); DTI including the new
    payment above ``max_dti`` ("dti_too_high"). All rules are checked.
    """
    rules = rules or EligibilityRules()
    rate = priced_rate(base_rate, app.credit_score)
    payment = level_payment(app.amount, rate, app.term_months)
    dti = debt_to_income(app.monthly_debts + payment, app.gross_monthly_income)
    reasons = []
    if app.credit_score < rules.min_score:
        reasons.append("score_below_minimum")
    if not rules.min_amount <= app.amount <= rules.max_amount:
        reasons.append("amount_out_of_range")
    if app.term_months > rules.max_term_months:
        reasons.append("term_too_long")
    if app.annual_income < rules.min_annual_income:
        reasons.append("income_below_minimum")
    if dti > rules.max_dti:
        reasons.append("dti_too_high")
    return Decision(approved=not reasons, reasons=tuple(reasons), rate=rate, payment=payment, dti=dti)
