from decimal import Decimal as D

import pytest

from creditlib.fees import FeeAccumulator, FeeSchedule, late_fee, net_proceeds, origination_fee


def test_origination_fee_is_clamped():
    sched = FeeSchedule(origination_rate=D("0.02"), origination_min=D("50"), origination_max=D("500"))
    assert origination_fee("1000", sched) == D("50")
    assert origination_fee("10000", sched) == D("200.00")
    assert origination_fee("100000", sched) == D("500")


def test_net_proceeds():
    assert net_proceeds("10000") == D("9900.00")


def test_late_fee_grace_period_is_inclusive():
    assert late_fee("300", 10) == D("0")
    assert late_fee("300", 11) == D("25.00")


def test_late_fee_greater_of_flat_and_percent_capped_at_past_due():
    assert late_fee("1000", 15) == D("50.00")
    assert late_fee("20", 15) == D("20")
    assert late_fee("0", 30) == D("0")


def test_fee_schedule_validation():
    with pytest.raises(ValueError):
        FeeSchedule(grace_days=-1)
    with pytest.raises(ValueError):
        FeeSchedule(origination_min=D("10"), origination_max=D("5"))


def test_fee_accumulator():
    acc = FeeAccumulator()
    acc.add("late", "25")
    assert acc.add("late", "25") == D("50")
    acc.add("nsf", "30")
    assert acc.total == D("80")
