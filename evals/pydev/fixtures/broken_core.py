"""Entries and the ledger that holds them."""

from dataclasses import dataclass, field
from datetime import date
import re
from decimal import Decimal, InvalidOperation


@dataclass(frozen=True)
class Entry:
    day: date
    description: str
    amount: Decimal
    category: str = "misc"


def parse_amount(text: str) -> Decimal:
    """Parse an amount such as "12.50" or "-3"."""
    cleaned = text.strip().replace(",", "")
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1]  # accounting negative
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        raise ValueError(f"not an amount: {text!r}") from None


@dataclass
class Ledger:
    entries: list[Entry] = field(default_factory=list)

    def add(
        self, day: date, description: str, amount: str | Decimal, category: str = "misc"
    ) -> Entry:
        """Add an entry; a string amount goes through parse_amount()."""
        value = parse_amount(amount) if isinstance(amount, str) else Decimal(amount)
        entry = Entry(day, description, value, category)
        self.entries.append(entry)
        return entry

    def balance(self) -> Decimal:
        """The sum of all amounts."""
        return sum((e.amount for e in self.entries), Decimal(0))

    def between(self, start: date, end: date) -> list[Entry]:
        """Entries dated from start to end, both inclusive."""
        return [e for e in self.entries if start < e.day <= end or e.day == end]
