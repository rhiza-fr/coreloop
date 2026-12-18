from datetime import date
from decimal import Decimal

import pytest

from ledger import Ledger, parse_amount


def test_between_includes_both_ends():
    ledger = Ledger()
    a = ledger.add(date(2026, 1, 1), "a", "1")
    b = ledger.add(date(2026, 1, 31), "b", "2")
    ledger.add(date(2025, 12, 31), "c", "3")
    ledger.add(date(2026, 2, 1), "d", "4")
    assert ledger.between(date(2026, 1, 1), date(2026, 1, 31)) == [a, b]


def test_between_single_day():
    ledger = Ledger()
    a = ledger.add(date(2026, 3, 3), "a", "1")
    assert ledger.between(date(2026, 3, 3), date(2026, 3, 3)) == [a]


@pytest.mark.parametrize(("text", "value"), [
    ("1,234.50", "1234.50"), ("1,000,000", "1000000"), ("(12.00)", "-12.00"),
    (" (1,234.5) ", "-1234.5"), ("12.50", "12.50"), ("-3", "-3"),
])
def test_parse_amount_formats(text, value):
    assert parse_amount(text) == Decimal(value)


@pytest.mark.parametrize("text", ["abc", "", "(12", "12)"])
def test_parse_amount_rejects(text):
    with pytest.raises(ValueError):
        parse_amount(text)
