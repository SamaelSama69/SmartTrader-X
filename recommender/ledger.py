"""A local book of holdings, one row per person and platform.

The file stays on this machine. It is a record of what was bought, not an
order, and it is not sent anywhere.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Holding:
    holder: str
    platform: str
    kind: str
    symbol: str
    name: str
    units: float
    average_price: float
    fill_date: str | None = None
    planned_stop: float | None = None
    planned_target: float | None = None

    def __post_init__(self) -> None:
        self.holder = self.holder.strip() or "Primary"
        self.platform = self.platform.strip().lower().replace(" ", "_")
        if self.kind not in ("equity", "fund"):
            raise ValueError(f"unknown holding kind: {self.kind}")
        if self.units <= 0:
            raise ValueError("units must be positive")
        if self.average_price <= 0:
            raise ValueError("average price must be positive")
        if self.planned_stop is not None and self.planned_stop <= 0:
            raise ValueError("planned stop must be positive")
        if self.planned_target is not None and self.planned_target <= 0:
            raise ValueError("planned target must be positive")
        self.symbol = self.symbol.strip().upper()
        if self.kind == "equity" and not (self.symbol.endswith(".NS") or self.symbol.endswith(".BO")):
            self.symbol = f"{self.symbol}.NS"
        self.name = self.name.strip() or self.symbol

    def invested(self) -> float:
        return round(self.units * self.average_price, 2)

    def market_value(self, mark: float) -> float:
        return round(self.units * mark, 2)

    def unrealized(self, mark: float) -> float:
        return round(self.market_value(mark) - self.invested(), 2)


def load_book(path: Path) -> list[Holding]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Holding(**row) for row in payload]


def save_book(path: Path, holdings: list[Holding]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(row) for row in holdings]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def add_or_merge_holding(holdings: list[Holding], added: Holding) -> list[Holding]:
    """Merge identical equity/fund positions with matching research exits.

    Different planned exit levels remain separate lots. Merged holdings preserve
    the earliest known fill date; their weighted average price reflects all units.
    """
    for current in holdings:
        if (
            current.holder == added.holder
            and current.platform == added.platform
            and current.kind == added.kind
            and current.symbol == added.symbol
            and current.planned_stop == added.planned_stop
            and current.planned_target == added.planned_target
        ):
            old_units = current.units
            new_units = added.units
            current.average_price = round(
                (old_units * current.average_price + new_units * added.average_price)
                / (old_units + new_units),
                4,
            )
            current.units = old_units + new_units
            if current.fill_date is None:
                current.fill_date = added.fill_date
            return holdings
    return [*holdings, added]


def replace_holding(holdings: list[Holding], index: int, replacement: Holding) -> list[Holding]:
    """Return holdings with exactly one lot replaced, without mutating the input list."""
    if index < 0 or index >= len(holdings):
        raise IndexError("holding index out of range")
    updated = list(holdings)
    updated[index] = replacement
    return updated


def sample_book() -> list[Holding]:
    """A book with two holders so the page is not empty on a first open."""
    return [
        Holding("Primary", "zerodha", "equity", "RELIANCE", "Reliance", 10, 1280),
        Holding("Primary", "groww", "fund", "122639", "Parag Parikh Flexi Cap Fund - Direct Growth", 40, 80),
        Holding("Family", "angel_one", "equity", "TCS", "TCS", 4, 3500),
        Holding("Family", "zerodha", "fund", "120716", "UTI Nifty 50 Index Fund - Direct Growth", 12, 160),
    ]
