from datetime import date
from decimal import Decimal

import pytest

from ledger import Ledger, parse_amount


def test_parse_amount_plain():
    assert parse_amount(" 12.50 ") == Decimal("12.50")


def test_parse_amount_rejects_text():
    with pytest.raises(ValueError, match="not an amount"):
        parse_amount("abc")


def test_balance_sums_entries():
    ledger = Ledger()
    ledger.add(date(2026, 1, 2), "coffee", "-3.20", "food")
    ledger.add(date(2026, 1, 3), "salary", "1000")
    assert ledger.balance() == Decimal("996.80")


def test_between_keeps_entries_inside():
    ledger = Ledger()
    inside = ledger.add(date(2026, 1, 5), "x", "1")
    ledger.add(date(2026, 2, 1), "y", "2")
    assert ledger.between(date(2026, 1, 1), date(2026, 1, 31)) == [inside]
