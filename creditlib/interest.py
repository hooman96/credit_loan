"""Interest arithmetic: periodic rates, simple and compound interest, APR.

Rates are annual decimal fractions. Intermediate values are kept at full
Decimal precision; only the amounts returned to callers are rounded, and the
docstring of each function says how.
"""
from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from .money import DEFAULT_POLICY, Number, RoundingPolicy, require_non_negative, require_positive, round_money
from .periods import DayCount, year_fraction

RATE_PLACES = Decimal("0.0001")


def periodic_rate(annual_rate: Number, periods_per_year: int) -> Decimal:
    """Nominal annual rate divided evenly across periods. Not rounded.

    Raises ValueError for a negative rate or fewer than one period per year.
    """
    rate = require_non_negative(annual_rate, "annual_rate")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be at least 1")
    return rate / Decimal(periods_per_year)


def simple_interest(
    principal: Number,
    annual_rate: Number,
    start: date,
    end: date,
    convention: DayCount = DayCount.ACT_365,
    policy: RoundingPolicy = DEFAULT_POLICY,
) -> Decimal:
    """Simple interest on ``principal`` from ``start`` to ``end``, rounded with ``policy``.

    Uses ``periods.year_fraction`` for the day count. Raises ValueError for a
    negative principal or rate, or when ``end`` is before ``start``.
    """
    p = require_non_negative(principal, "principal")
    r = require_non_negative(annual_rate, "annual_rate")
    return round_money(p * r * year_fraction(start, end, convention), policy)


def compound_amount(principal: Number, annual_rate: Number, years: int, compounds_per_year: int) -> Decimal:
    """Future value of ``principal`` after whole ``years`` with periodic compounding.

    ``P * (1 + r/n) ** (n * years)`` rounded half-up to cents. Raises
    ValueError for negative inputs or fewer than one compounding per year.
    """
    p = require_non_negative(principal, "principal")
    if years < 0:
        raise ValueError("years must not be negative")
    rate = periodic_rate(annual_rate, compounds_per_year)
    return round_money(p * (1 + rate) ** (compounds_per_year * years))


def effective_annual_rate(nominal_rate: Number, compounds_per_year: int) -> Decimal:
    """Effective annual rate for a nominal rate compounded ``compounds_per_year`` times.

    Rounded half-up to 4 decimal places (hundredths of a percent).
    """
    rate = periodic_rate(nominal_rate, compounds_per_year)
    return ((1 + rate) ** compounds_per_year - 1).quantize(RATE_PLACES, rounding=ROUND_HALF_UP)


def annuity_factor(rate: Decimal, n_periods: int) -> Decimal:
    """Present value of 1 paid at the end of each of ``n_periods`` periods at ``rate``.

    Equals ``n_periods`` when the rate is zero. Not rounded.
    """
    if n_periods < 1:
        raise ValueError("n_periods must be at least 1")
    if rate == 0:
        return Decimal(n_periods)
    return (1 - (1 + rate) ** -n_periods) / rate


def apr(amount_financed: Number, payment: Number, n_periods: int, periods_per_year: int = 12) -> Decimal:
    """Annual percentage rate implied by a level payment stream.

    Finds the periodic rate at which ``n_periods`` payments of ``payment`` have
    a present value equal to ``amount_financed`` (bisection), multiplies it by
    ``periods_per_year`` and rounds half-up to 4 decimal places. Returns 0
    when the payments add up to exactly the amount financed. Raises ValueError
    when they add up to less (a negative APR) or for non-positive inputs.
    """
    financed = require_positive(amount_financed, "amount_financed")
    pmt = require_positive(payment, "payment")
    if n_periods < 1:
        raise ValueError("n_periods must be at least 1")
    total = pmt * n_periods
    if total < financed:
        raise ValueError("payments total less than the amount financed")
    if total == financed:
        return Decimal("0").quantize(RATE_PLACES, rounding=ROUND_HALF_UP)
    low, high = Decimal("0"), Decimal("1")
    for _ in range(100):
        mid = (low + high) / 2
        if pmt * annuity_factor(mid, n_periods) > financed:
            low = mid
        else:
            high = mid
    return ((low + high) / 2 * periods_per_year).quantize(RATE_PLACES, rounding=ROUND_HALF_UP)
