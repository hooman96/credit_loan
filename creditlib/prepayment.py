"""Extra principal payments: penalties, recasting and term shortening.

A prepayment is applied immediately after a scheduled installment. The
borrower then either keeps the same payment and finishes early ("shorten"),
or keeps the same end date with a smaller payment ("recast").
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
from typing import Sequence

from .amortization import Installment, amortize, balance_after, level_payment, total_interest
from .money import Number, require_non_negative, require_positive, round_money
from .periods import Frequency, due_dates


class Strategy(Enum):
    SHORTEN = "shorten"
    RECAST = "recast"


@dataclass(frozen=True)
class PenaltyTerms:
    """Prepayment penalty: ``rate`` times the amount prepaid while fewer than
    ``window_months`` whole months have passed since origination."""

    rate: Decimal = Decimal("0.02")
    window_months: int = 24


def prepayment_penalty(prepaid: Number, months_elapsed: int, terms: PenaltyTerms = PenaltyTerms()) -> Decimal:
    """Penalty owed for prepaying ``prepaid`` after ``months_elapsed`` whole months.

    Charged when ``months_elapsed < window_months``; zero from the window's
    last month onward. Rounded half-up to cents. Raises ValueError for a
    negative amount or month count.
    """
    amount = require_non_negative(prepaid, "prepaid")
    if months_elapsed < 0:
        raise ValueError("months_elapsed must not be negative")
    if months_elapsed >= terms.window_months:
        return round_money(0)
    return round_money(amount * terms.rate)


def periods_to_payoff(
    balance: Number, annual_rate: Number, payment: Number, frequency: Frequency = Frequency.MONTHLY
) -> int:
    """Number of payments of ``payment`` needed to retire ``balance``.

    Raises ValueError when the payment never pays the loan off.
    """
    return len(amortize(balance, annual_rate, payment, frequency))


def apply_prepayment(
    schedule: Sequence[Installment],
    after_number: int,
    amount: Number,
    annual_rate: Number,
    strategy: Strategy = Strategy.SHORTEN,
    frequency: Frequency = Frequency.MONTHLY,
) -> list[Installment]:
    """Schedule rows after installment ``after_number`` once ``amount`` is prepaid.

    Rows up to and including ``after_number`` are returned unchanged. The
    remaining rows are rebuilt from the reduced balance: SHORTEN keeps the
    original level payment, RECAST keeps the number of remaining installments
    and recomputes the level payment. When the original schedule has due
    dates, rebuilt rows continue the same calendar, anchored on the first
    installment's due date.

    Raises ValueError for a non-positive amount, an ``after_number`` outside
    the schedule, or an amount that is not less than the balance owed (use a
    payoff for that).
    """
    extra = require_positive(amount, "amount")
    owed = balance_after(schedule, after_number)
    if extra >= owed:
        raise ValueError("prepayment must be less than the balance; use a payoff instead")
    kept = [row for row in schedule if row.number <= after_number]
    remaining = [row for row in schedule if row.number > after_number]
    if not remaining:
        raise ValueError("no installments remain after the prepayment")
    new_balance = owed - extra
    if strategy is Strategy.SHORTEN:
        rebuilt = amortize(new_balance, annual_rate, schedule[0].payment, frequency, first_number=after_number + 1)
    else:
        payment = level_payment(new_balance, annual_rate, len(remaining), frequency)
        rebuilt = amortize(
            new_balance, annual_rate, payment, frequency, max_periods=len(remaining), first_number=after_number + 1
        )
    anchor = schedule[0].due_date
    if anchor is not None:
        dates = due_dates(anchor, len(kept) + len(rebuilt), frequency)[len(kept):]
        rebuilt = [replace(row, due_date=d) for row, d in zip(rebuilt, dates)]
    return kept + rebuilt


def interest_saved(original: Sequence[Installment], revised: Sequence[Installment]) -> Decimal:
    """Total interest of ``original`` minus total interest of ``revised``."""
    return total_interest(original) - total_interest(revised)
