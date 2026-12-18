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


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,234.50", Decimal("1234.50")),
        ("1,000,000", Decimal(1000000)),
        ("12.50", Decimal("12.50")),
        ("-3", Decimal(-3)),
        ("0", Decimal(0)),
    ],
)
def test_parse_amount_plain_values(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(12.00)", Decimal("-12.00")),
        ("(3)", Decimal(-3)),
        ("(0.00)", Decimal("0.00")),
    ],
)
def test_parse_amount_accounting_negative(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize("text", ["(12", "12)", "abc", "", "1,2,3.5", "((12))"])
def test_parse_amount_malformed_raises(text):
    with pytest.raises(ValueError, match="not an amount"):
        parse_amount(text)


def test_between_includes_both_endpoints():
    ledger = Ledger()
    first = ledger.add(date(2026, 1, 1), "first", "1")
    mid = ledger.add(date(2026, 1, 15), "mid", "2")
    last = ledger.add(date(2026, 1, 31), "last", "3")
    assert ledger.between(date(2026, 1, 1), date(2026, 1, 31)) == [first, mid, last]


def test_between_single_day_range_matches_that_day():
    ledger = Ledger()
    on_day = ledger.add(date(2026, 3, 5), "x", "7")
    ledger.add(date(2026, 3, 6), "y", "8")
    assert ledger.between(date(2026, 3, 5), date(2026, 3, 5)) == [on_day]


def test_between_preserves_insertion_order():
    ledger = Ledger()
    a = ledger.add(date(2026, 1, 10), "a", "1")
    b = ledger.add(date(2026, 1, 2), "b", "2")
    c = ledger.add(date(2026, 1, 20), "c", "3")
    assert ledger.between(date(2026, 1, 1), date(2026, 1, 31)) == [a, b, c]


def test_between_empty_when_no_entries_in_range():
    ledger = Ledger()
    ledger.add(date(2026, 5, 1), "x", "1")
    assert ledger.between(date(2026, 1, 1), date(2026, 1, 31)) == []


def test_between_keeps_entries_inside():
    ledger = Ledger()
    inside = ledger.add(date(2026, 1, 5), "x", "1")
    ledger.add(date(2026, 2, 1), "y", "2")
    assert ledger.between(date(2026, 1, 1), date(2026, 1, 31)) == [inside]
