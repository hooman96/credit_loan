"""Loan fees: origination, late charges and returned-payment (NSF) fees."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Optional

from .money import ZERO, Number, require_non_negative, require_positive, round_money


@dataclass(frozen=True)
class FeeSchedule:
    """Fee terms disclosed to the borrower.

    ``origination_rate`` is a fraction of the principal, bounded below by
    ``origination_min`` and above by ``origination_max`` (no cap when None).
    A late fee applies only when a payment is more than ``grace_days`` late,
    and is the greater of ``late_fee_flat`` and ``late_fee_rate`` times the
    past-due amount, never more than the past-due amount itself.
    """

    origination_rate: Decimal = Decimal("0.01")
    origination_min: Decimal = Decimal("0.00")
    origination_max: Optional[Decimal] = None
    late_fee_flat: Decimal = Decimal("25.00")
    late_fee_rate: Decimal = Decimal("0.05")
    grace_days: int = 10
    nsf_fee: Decimal = Decimal("30.00")

    def __post_init__(self) -> None:
        for name in ("origination_rate", "origination_min", "late_fee_flat", "late_fee_rate", "nsf_fee"):
            require_non_negative(getattr(self, name), name)
        if self.origination_max is not None and self.origination_max < self.origination_min:
            raise ValueError("origination_max must not be below origination_min")
        if self.grace_days < 0:
            raise ValueError("grace_days must not be negative")


STANDARD_FEES = FeeSchedule()


def origination_fee(principal: Number, schedule: FeeSchedule = STANDARD_FEES) -> Decimal:
    """Origination fee for ``principal``: rate times principal, rounded half-up to cents,
    then clamped to the schedule's minimum and maximum."""
    p = require_positive(principal, "principal")
    fee = round_money(p * schedule.origination_rate)
    fee = max(fee, schedule.origination_min)
    if schedule.origination_max is not None:
        fee = min(fee, schedule.origination_max)
    return fee


def net_proceeds(principal: Number, schedule: FeeSchedule = STANDARD_FEES) -> Decimal:
    """Amount the borrower actually receives when the origination fee is withheld."""
    p = require_positive(principal, "principal")
    return p - origination_fee(p, schedule)


def late_fee(past_due: Number, days_late: int, schedule: FeeSchedule = STANDARD_FEES) -> Decimal:
    """Late fee for an installment ``days_late`` days past its due date.

    Zero while ``days_late`` is within the grace period (``days_late <=
    grace_days``) or when nothing is past due. Otherwise the greater of the
    flat fee and the percentage fee (rounded half-up to cents), capped at the
    past-due amount. Raises ValueError for a negative amount or day count.
    """
    amount = require_non_negative(past_due, "past_due")
    if days_late < 0:
        raise ValueError("days_late must not be negative")
    if days_late <= schedule.grace_days or amount == 0:
        return ZERO
    fee = max(schedule.late_fee_flat, round_money(amount * schedule.late_fee_rate))
    return min(fee, amount)


def nsf_fee(schedule: FeeSchedule = STANDARD_FEES) -> Decimal:
    """Fee charged when a payment is returned unpaid."""
    return schedule.nsf_fee


@dataclass
class FeeAccumulator:
    """Running total of fees charged against one loan, by fee type."""

    totals: dict[str, Decimal] = field(default_factory=dict)

    def add(self, kind: str, amount: Number) -> Decimal:
        """Record ``amount`` under ``kind`` and return the new total for that kind."""
        value = require_non_negative(amount, "amount")
        self.totals[kind] = self.totals.get(kind, ZERO) + value
        return self.totals[kind]

    @property
    def total(self) -> Decimal:
        return sum(self.totals.values(), ZERO)
