# creditlib

A small, pure-standard-library Python package for consumer-lending arithmetic:
amortization schedules, interest and APR, fees, payment allocation,
prepayment, underwriting and a loan ledger. Money is always `decimal.Decimal`
and every rounding rule is stated in the docstring of the function that applies it.

This package is a base for an automated code-review dataset experiment:
coding tasks are written against it, and generated changes are tested and
reviewed. It is not used by the rest of this repository.

Run its tests from the repository root:

    python -m pytest -q tests/creditlib
