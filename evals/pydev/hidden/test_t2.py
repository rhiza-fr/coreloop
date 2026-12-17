from datetime import date
from decimal import Decimal

import pytest

from ledger import Ledger


def write(tmp_path, text):
    p = tmp_path / "l.csv"
    p.write_text(text, encoding="utf-8")
    return p


def test_from_csv_reads_rows(tmp_path):
    p = write(tmp_path, "date,description,amount,category\n2026-01-02,coffee,-3.20,food\n2026-01-03,salary,1000,\n")
    ledger = Ledger.from_csv(p)
    assert isinstance(ledger, Ledger)
    assert [(e.day, e.description, e.amount, e.category) for e in ledger.entries] == [
        (date(2026, 1, 2), "coffee", Decimal("-3.20"), "food"),
        (date(2026, 1, 3), "salary", Decimal("1000"), "misc"),
    ]


def test_from_csv_accepts_str_path(tmp_path):
    p = write(tmp_path, "date,description,amount,category\n2026-01-02,x,1,a\n")
    assert len(Ledger.from_csv(str(p)).entries) == 1


@pytest.mark.parametrize("bad", ["2026-13-02,x,1,a", "2026-01-02,x,abc,a"])
def test_from_csv_bad_row_names_line(tmp_path, bad):
    p = write(tmp_path, f"date,description,amount,category\n2026-01-02,x,1,a\n{bad}\n")
    with pytest.raises(ValueError, match="line 3"):
        Ledger.from_csv(p)


def test_balance_by_category_sorted():
    ledger = Ledger()
    ledger.add(date(2026, 1, 1), "a", "1.5", "zeta")
    ledger.add(date(2026, 1, 1), "b", "2", "alpha")
    ledger.add(date(2026, 1, 1), "c", "-0.5", "zeta")
    ledger.add(date(2026, 1, 1), "d", "4")
    result = ledger.balance_by_category()
    assert result == {"alpha": Decimal("2"), "misc": Decimal("4"), "zeta": Decimal("1.0")}
    assert list(result) == ["alpha", "misc", "zeta"]


def test_balance_by_category_empty():
    assert Ledger().balance_by_category() == {}
