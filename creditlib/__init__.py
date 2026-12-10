"""creditlib: consumer-lending arithmetic with Decimal money and explicit rounding.

Modules:
    money         Decimal conversion and the rounding policy
    periods       frequencies, month arithmetic, day-count conventions
    interest      periodic rates, simple and compound interest, APR
    amortization  level-payment schedules
    fees          origination, late and NSF fees
    allocation    payment waterfall across fees, interest and principal
    prepayment    extra payments, penalties, recast vs shorten
    application   loan application record and parser
    underwriting  score bands, debt-to-income, affordability, eligibility
    ledger        postings for a single loan
"""

__version__ = "0.1.0"
