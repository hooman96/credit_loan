"""Money values and the package-wide rounding policy.

Every monetary amount in creditlib is a ``decimal.Decimal``. Floats are
rejected at the boundary because binary floating point cannot represent most
cent values exactly, and a loan that is off by a cent never reconciles.

Rates are plain decimal fractions: ``Decimal("0.065")`` means 6.5% per year.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

Number = Union[Decimal, int, str]

ZERO = Decimal("0")
CENT = Decimal("0.01")
ONE_HUNDRED = Decimal("100")


def to_decimal(value: Number) -> Decimal:
    """Convert an int, str or Decimal to a finite Decimal.

    Raises TypeError for floats, bools and any other type, and ValueError for
    strings that are not numbers and for NaN or infinity.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(
            f"cannot use {type(value).__name__} as a money or rate value; pass a str, int or Decimal"
        )
    if isinstance(value, Decimal):
        result = value
    else:
        try:
            result = Decimal(value.strip() if isinstance(value, str) else value)
        except InvalidOperation:
            raise ValueError(f"not a number: {value!r}") from None
    if not result.is_finite():
        raise ValueError(f"not a finite number: {value!r}")
    return result


@dataclass(frozen=True)
class RoundingPolicy:
    """How an amount is rounded: number of decimal places and Decimal rounding mode."""

    places: int = 2
    mode: str = ROUND_HALF_UP

    @property
    def quantum(self) -> Decimal:
        return Decimal(1).scaleb(-self.places)

    def apply(self, amount: Decimal) -> Decimal:
        return amount.quantize(self.quantum, rounding=self.mode)


#: Default for every amount a borrower sees: cents, half away from zero.
DEFAULT_POLICY = RoundingPolicy()
#: Banker's rounding, used by some investor reports.
BANKERS_POLICY = RoundingPolicy(mode=ROUND_HALF_EVEN)


def round_money(amount: Number, policy: RoundingPolicy = DEFAULT_POLICY) -> Decimal:
    """Round an amount to the policy's precision (cents, half-up by default)."""
    return policy.apply(to_decimal(amount))


def require_non_negative(amount: Number, name: str) -> Decimal:
    """Return the amount as Decimal, raising ValueError if it is negative."""
    value = to_decimal(amount)
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def require_positive(amount: Number, name: str) -> Decimal:
    """Return the amount as Decimal, raising ValueError unless it is greater than zero."""
    value = to_decimal(amount)
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero, got {value}")
    return value


def rate_from_percent(percent: Number) -> Decimal:
    """Convert a percentage such as ``"6.5"`` to the fraction ``Decimal("0.065")``."""
    return to_decimal(percent) / ONE_HUNDRED


def split_evenly(total: Number, parts: int, policy: RoundingPolicy = DEFAULT_POLICY) -> list[Decimal]:
    """Split ``total`` into ``parts`` amounts that add up exactly to the rounded total.

    The total is first rounded with ``policy``. Leftover smallest units (cents
    by default) go one each to the earliest parts, so ``split_evenly("100", 3)``
    is ``[33.34, 33.33, 33.33]``. Raises ValueError if ``parts`` is less than 1.
    """
    if parts < 1:
        raise ValueError(f"parts must be at least 1, got {parts}")
    rounded = round_money(total, policy)
    quantum = policy.quantum
    units = int(rounded / quantum)
    base, extra = divmod(abs(units), parts)
    sign = -1 if units < 0 else 1
    return [sign * (base + (1 if i < extra else 0)) * quantum for i in range(parts)]


def format_money(amount: Number, symbol: str = "$") -> str:
    """Render an amount for statements, e.g. ``-$1,234.50``. Rounds half-up to cents."""
    value = round_money(amount)
    sign = "-" if value < 0 else ""
    return f"{sign}{symbol}{abs(value):,.2f}"
