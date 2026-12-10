"""A small loan ledger: disbursement, daily simple interest, fees and payments.

Interest accrues on outstanding principal only (never on fees or unpaid
interest), using simple interest between accrual dates. Every posting is an
immutable ``LedgerEntry`` that records the balances right after it, so the
history can be replayed or printed as a statement.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Optional, Sequence

from .allocation import DEFAULT_ORDER, Allocation, Balances, allocate_payment
from .interest import simple_interest
from .money import Number, require_non_negative, require_positive
from .periods import DayCount


class EntryKind(Enum):
    DISBURSEMENT = "disbursement"
    INTEREST = "interest"
    FEE = "fee"
    PAYMENT = "payment"


@dataclass(frozen=True)
class LedgerEntry:
    on: date
    kind: EntryKind
    amount: Decimal
    balances: Balances
    memo: str = ""


class LoanLedger:
    """Postings for one loan, in date order.

    Postings must not go back in time: each one must be dated on or after the
    previous posting, otherwise ValueError is raised and nothing changes.
    """

    def __init__(self, loan_id: str, annual_rate: Number, convention: DayCount = DayCount.ACT_365) -> None:
        self.loan_id = loan_id
        self.annual_rate = require_non_negative(annual_rate, "annual_rate")
        self.convention = convention
        self._entries: list[LedgerEntry] = []
        self._balances = Balances()
        self._accrued_through: Optional[date] = None

    @property
    def balances(self) -> Balances:
        return self._balances

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    @property
    def last_posting_date(self) -> Optional[date]:
        return self._entries[-1].on if self._entries else None

    def _check_date(self, on: date) -> None:
        last = self.last_posting_date
        if last is not None and on < last:
            raise ValueError(f"posting dated {on} is before the last posting on {last}")

    def _post(self, on: date, kind: EntryKind, amount: Decimal, balances: Balances, memo: str = "") -> LedgerEntry:
        self._balances = balances
        entry = LedgerEntry(on, kind, amount, balances, memo)
        self._entries.append(entry)
        return entry

    def disburse(self, on: date, amount: Number) -> LedgerEntry:
        """Fund the loan. Allowed once; raises ValueError on a second disbursement."""
        value = require_positive(amount, "amount")
        if self._accrued_through is not None:
            raise ValueError("loan has already been disbursed")
        self._check_date(on)
        self._accrued_through = on
        b = self._balances
        return self._post(on, EntryKind.DISBURSEMENT, value, Balances(b.fees, b.interest, b.principal + value))

    def _interest_until(self, through: date) -> Decimal:
        if self._accrued_through is None:
            raise ValueError("loan has not been disbursed")
        if through < self._accrued_through:
            raise ValueError(f"interest already accrued through {self._accrued_through}")
        return simple_interest(
            self._balances.principal, self.annual_rate, self._accrued_through, through, self.convention
        )

    def accrue_interest(self, through: date) -> Decimal:
        """Accrue interest on principal up to ``through`` and return the amount.

        Posts an INTEREST entry only when the amount is non-zero.
        """
        self._check_date(through)
        amount = self._interest_until(through)
        self._accrued_through = through
        if amount:
            b = self._balances
            self._post(through, EntryKind.INTEREST, amount, Balances(b.fees, b.interest + amount, b.principal))
        return amount

    def assess_fee(self, on: date, amount: Number, memo: str = "") -> LedgerEntry:
        """Add a fee (late, NSF, ...) to the fees bucket."""
        value = require_positive(amount, "amount")
        self._check_date(on)
        b = self._balances
        return self._post(on, EntryKind.FEE, value, Balances(b.fees + value, b.interest, b.principal), memo)

    def payoff_amount(self, on: date) -> Decimal:
        """Everything owed if the loan were paid off on ``on``, including unaccrued interest.

        Does not change the ledger.
        """
        return self._balances.total + self._interest_until(on)

    def post_payment(self, on: date, amount: Number, order: Sequence[str] = DEFAULT_ORDER) -> Allocation:
        """Accrue interest to ``on``, then apply ``amount`` through the allocation waterfall.

        Raises ValueError, before posting anything, if the amount exceeds the
        payoff amount on that date.
        """
        value = require_positive(amount, "amount")
        self._check_date(on)
        if value > self.payoff_amount(on):
            raise ValueError("payment exceeds the payoff amount")
        self.accrue_interest(on)
        allocation = allocate_payment(value, self._balances, order)
        self._post(on, EntryKind.PAYMENT, value, allocation.remaining)
        return allocation

    def history(self, kind: Optional[EntryKind] = None) -> list[LedgerEntry]:
        """Entries in posting order, optionally only those of one kind."""
        return [e for e in self._entries if kind is None or e.kind is kind]
