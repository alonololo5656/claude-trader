"""The Broker interface.

The rest of the bot knows only these operations. SimBroker implements them
against a local SQLite file; IBKRBroker against Interactive Brokers. Swapping
brokers is one line in config.yaml.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Literal

Side = Literal["BUY", "SELL"]


@dataclass
class Order:
    symbol: str
    side: Side
    qty: int
    stop_price: float | None = None   # BUY: protective stop placed with the order
    reason: str = ""
    kind: str = "bot"                 # "bot" (Claude's decision) or "stop" (stop-loss exit)


@dataclass
class Fill:
    symbol: str
    side: Side
    qty: int
    price: float
    commission: float
    ts: str
    kind: str = "bot"
    realized_pnl: float | None = None  # on SELL: (fill - avg cost) * qty - commissions

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Position:
    symbol: str
    qty: int
    avg_cost: float
    stop_price: float | None
    opened: str


@dataclass
class Account:
    cash: float
    positions_value: float

    @property
    def equity(self) -> float:
        return self.cash + self.positions_value


class Broker(ABC):
    @abstractmethod
    def get_prices(self, symbols: list[str]) -> dict[str, float]: ...

    @abstractmethod
    def get_account(self) -> Account: ...

    @abstractmethod
    def get_positions(self) -> dict[str, Position]: ...

    @abstractmethod
    def place_order(self, order: Order) -> Fill: ...

    @abstractmethod
    def update_stop(self, symbol: str, stop_price: float) -> None: ...

    def process_stops(self) -> list[Fill]:
        """Simulator only: fire stops the price crossed. A real broker does this itself."""
        return []

    def close(self) -> None:
        pass
