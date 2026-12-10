"""Payment allocation: how a borrower's payment is split across what they owe.

The default waterfall pays outstanding fees first, then accrued interest,
then principal. Anything left after every bucket is paid off is reported as
``unapplied``; deciding what to do with it is the caller's job.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

from .money import ZERO, Number, require_non_negative

BUCKETS = ("fees", "interest", "principal")
DEFAULT_ORDER = BUCKETS


@dataclass(frozen=True)
class Balances:
    """Amounts owed on a loan, by bucket."""

    fees: Decimal = ZERO
    interest: Decimal = ZERO
    principal: Decimal = ZERO

    def __post_init__(self) -> None:
        for name in BUCKETS:
            require_non_negative(getattr(self, name), name)

    @property
    def total(self) -> Decimal:
        return self.fees + self.interest + self.principal

    def get(self, bucket: str) -> Decimal:
        if bucket not in BUCKETS:
            raise KeyError(bucket)
        return getattr(self, bucket)


@dataclass(frozen=True)
class Allocation:
    """Result of applying one payment.

    ``applied`` maps every bucket to the amount applied to it (zero when none),
    ``remaining`` is what is still owed afterwards, and ``unapplied`` is the
    part of the payment that exceeded everything owed.
    """

    applied: dict[str, Decimal]
    remaining: Balances
    unapplied: Decimal

    @property
    def total_applied(self) -> Decimal:
        return sum(self.applied.values(), ZERO)


def validate_order(order: Sequence[str]) -> tuple[str, ...]:
    """Return ``order`` as a tuple, raising ValueError unless it names each bucket exactly once."""
    order = tuple(order)
    if sorted(order) != sorted(BUCKETS):
        raise ValueError(f"order must name each of {BUCKETS} exactly once, got {order}")
    return order


def allocate_payment(
    amount: Number, balances: Balances, order: Sequence[str] = DEFAULT_ORDER
) -> Allocation:
    """Apply ``amount`` to ``balances`` bucket by bucket in ``order``.

    Each bucket is paid in full before the next receives anything. Raises
    ValueError for a negative amount or an invalid order. ``balances`` is not
    modified; the result carries new remaining balances.
    """
    left = require_non_negative(amount, "amount")
    order = validate_order(order)
    applied: dict[str, Decimal] = {bucket: ZERO for bucket in BUCKETS}
    remaining = {bucket: balances.get(bucket) for bucket in BUCKETS}
    for bucket in order:
        portion = min(left, remaining[bucket])
        applied[bucket] = portion
        remaining[bucket] -= portion
        left -= portion
    return Allocation(applied=applied, remaining=Balances(**remaining), unapplied=left)


def payoff_amount(balances: Balances) -> Decimal:
    """Amount needed to bring every bucket to zero."""
    return balances.total
