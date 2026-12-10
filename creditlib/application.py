"""Loan applications: the typed record and the parser that builds it from raw input.

Raw input is a mapping of strings (as it arrives from a web form or a CSV
row). ``parse_application`` is the only place that validates it; everything
downstream trusts a ``LoanApplication``.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping

from .money import ZERO, to_decimal

PURPOSES = frozenset({"auto", "debt_consolidation", "home_improvement", "medical", "personal"})
MIN_TERM_MONTHS = 1
MAX_TERM_MONTHS = 360
MIN_SCORE = 300
MAX_SCORE = 850
REQUIRED_FIELDS = ("applicant_id", "amount", "term_months", "annual_income", "credit_score", "purpose")


class ApplicationError(ValueError):
    """A field of a loan application is missing or invalid."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message


@dataclass(frozen=True)
class LoanApplication:
    applicant_id: str
    amount: Decimal
    term_months: int
    annual_income: Decimal
    monthly_debts: Decimal
    credit_score: int
    purpose: str

    @property
    def gross_monthly_income(self) -> Decimal:
        """Annual income divided by 12, not rounded."""
        return self.annual_income / 12


def _text(raw: Mapping[str, object], name: str) -> str:
    value = raw.get(name)
    if value is None:
        raise ApplicationError(name, "is required")
    text = str(value).strip()
    if not text:
        raise ApplicationError(name, "is required")
    return text


def _money(raw: Mapping[str, object], name: str, *, allow_zero: bool) -> Decimal:
    text = _text(raw, name).replace(",", "")
    try:
        value = to_decimal(text)
    except ValueError:
        raise ApplicationError(name, f"is not a number: {text!r}") from None
    if value < 0 or (value == 0 and not allow_zero):
        raise ApplicationError(name, "must be greater than zero" if not allow_zero else "must not be negative")
    if value.as_tuple().exponent < -2:
        raise ApplicationError(name, "must have at most two decimal places")
    return value


def _integer(raw: Mapping[str, object], name: str, low: int, high: int) -> int:
    text = _text(raw, name)
    if not (text.isascii() and text.isdigit()):
        raise ApplicationError(name, f"must be a whole number, got {text!r}")
    value = int(text)
    if not low <= value <= high:
        raise ApplicationError(name, f"must be between {low} and {high}, got {value}")
    return value


def parse_application(raw: Mapping[str, object]) -> LoanApplication:
    """Validate raw form fields and build a ``LoanApplication``.

    Rules: every field in ``REQUIRED_FIELDS`` must be present and non-blank
    (surrounding whitespace is ignored). ``amount`` and ``annual_income`` are
    positive money values with at most two decimal places; commas used as
    thousands separators are accepted. ``monthly_debts`` is optional
    (default 0) and must not be negative. ``term_months`` is a whole number
    from 1 to 360 and ``credit_score`` a whole number from 300 to 850.
    ``purpose`` is matched case-insensitively against ``PURPOSES`` and stored
    lower-case. Presence of every required field is checked first, then
    values are validated, both in ``REQUIRED_FIELDS`` order; the first
    problem raises ``ApplicationError`` naming the field.
    """
    for name in REQUIRED_FIELDS:
        _text(raw, name)
    applicant_id = _text(raw, "applicant_id")
    amount = _money(raw, "amount", allow_zero=False)
    term = _integer(raw, "term_months", MIN_TERM_MONTHS, MAX_TERM_MONTHS)
    income = _money(raw, "annual_income", allow_zero=False)
    score = _integer(raw, "credit_score", MIN_SCORE, MAX_SCORE)
    purpose = _text(raw, "purpose").lower()
    if purpose not in PURPOSES:
        raise ApplicationError("purpose", f"must be one of {sorted(PURPOSES)}, got {purpose!r}")
    if raw.get("monthly_debts") is None or not str(raw.get("monthly_debts")).strip():
        debts = ZERO
    else:
        debts = _money(raw, "monthly_debts", allow_zero=True)
    return LoanApplication(
        applicant_id=applicant_id,
        amount=amount,
        term_months=term,
        annual_income=income,
        monthly_debts=debts,
        credit_score=score,
        purpose=purpose,
    )
