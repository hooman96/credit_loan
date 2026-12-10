"""Level-payment amortization schedules.

Each period's interest is the outstanding balance times the periodic rate,
rounded half-up to cents. The rest of the payment reduces principal. The final
installment is adjusted so the balance lands on exactly zero, which means the
last payment can differ from the others by a few cents.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from typing import Optional, Sequence

from .interest import annuity_factor, periodic_rate
from .money import ZERO, DEFAULT_POLICY, Number, RoundingPolicy, require_positive, round_money
from .periods import Frequency, due_dates


@dataclass(frozen=True)
class Installment:
    """One row of a schedule. ``balance`` is the principal still owed after this payment."""

    number: int
    payment: Decimal
    interest: Decimal
    principal: Decimal
    balance: Decimal
    due_date: Optional[date] = None


def level_payment(
    principal: Number, annual_rate: Number, n_periods: int, frequency: Frequency = Frequency.MONTHLY
) -> Decimal:
    """The level payment that retires ``principal`` over ``n_periods``, rounded half-up to cents.

    A zero rate gives principal divided by the number of periods. Raises
    ValueError for a non-positive principal, a negative rate, or fewer than
    one period.
    """
    p = require_positive(principal, "principal")
    if n_periods < 1:
        raise ValueError("n_periods must be at least 1")
    rate = periodic_rate(annual_rate, frequency.periods_per_year)
    return round_money(p / annuity_factor(rate, n_periods))


def present_value(
    payment: Number,
    annual_rate: Number,
    n_periods: int,
    frequency: Frequency = Frequency.MONTHLY,
    policy: RoundingPolicy = DEFAULT_POLICY,
) -> Decimal:
    """Principal that ``n_periods`` payments of ``payment`` can retire, rounded with ``policy``."""
    pmt = require_positive(payment, "payment")
    rate = periodic_rate(annual_rate, frequency.periods_per_year)
    return round_money(pmt * annuity_factor(rate, n_periods), policy)


def amortize(
    principal: Number,
    annual_rate: Number,
    payment: Number,
    frequency: Frequency = Frequency.MONTHLY,
    max_periods: Optional[int] = None,
    first_number: int = 1,
) -> list[Installment]:
    """Run ``principal`` down with a fixed ``payment`` until it reaches zero.

    The installment that would overpay instead pays exactly the remaining
    balance plus that period's interest. When ``max_periods`` is given, the
    installment numbered ``max_periods`` from the start pays off whatever is
    left. Rows are numbered from ``first_number``.

    Raises ValueError if ``max_periods`` is None and the payment does not
    exceed the first period's interest, since the loan would never pay off.
    """
    balance = require_positive(principal, "principal")
    pmt = require_positive(payment, "payment")
    rate = periodic_rate(annual_rate, frequency.periods_per_year)
    rows: list[Installment] = []
    while balance > 0:
        interest = round_money(balance * rate)
        last = max_periods is not None and len(rows) + 1 == max_periods
        if last or balance + interest <= pmt:
            amount, principal_part = balance + interest, balance
        else:
            amount, principal_part = pmt, pmt - interest
            if principal_part <= 0 and max_periods is None:
                raise ValueError("payment does not cover the periodic interest; the loan never pays off")
        balance -= principal_part
        rows.append(Installment(first_number + len(rows), amount, interest, principal_part, balance))
    return rows


def build_schedule(
    principal: Number,
    annual_rate: Number,
    n_periods: int,
    frequency: Frequency = Frequency.MONTHLY,
    first_due: Optional[date] = None,
) -> list[Installment]:
    """Full level-payment schedule of ``n_periods`` installments.

    When ``first_due`` is given, each installment carries its due date from
    ``periods.due_dates``.
    """
    payment = level_payment(principal, annual_rate, n_periods, frequency)
    rows = amortize(principal, annual_rate, payment, frequency, max_periods=n_periods)
    if first_due is None:
        return rows
    dates = due_dates(first_due, len(rows), frequency)
    return [replace(row, due_date=d) for row, d in zip(rows, dates)]


def total_interest(schedule: Sequence[Installment]) -> Decimal:
    return sum((row.interest for row in schedule), ZERO)


def total_paid(schedule: Sequence[Installment]) -> Decimal:
    return sum((row.payment for row in schedule), ZERO)


def balance_after(schedule: Sequence[Installment], number: int) -> Decimal:
    """Principal owed after installment ``number``.

    ``number`` equal to one less than the first installment's number gives the
    starting principal. Raises ValueError for a number outside the schedule.
    """
    if not schedule:
        raise ValueError("schedule is empty")
    first = schedule[0]
    if number == first.number - 1:
        return first.balance + first.principal
    for row in schedule:
        if row.number == number:
            return row.balance
    raise ValueError(f"no installment numbered {number}")
