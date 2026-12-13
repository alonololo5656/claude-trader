"""SimBroker: a paper-trading account in a local SQLite file.

Virtual cash starts at BUDGET. Orders fill at the current market price plus
slippage, and pay an IBKR-like commission. Stop-losses are checked against each
day's low: if the price traded through the stop, the position is sold at the
stop (or at the open, if the stock gapped below it).
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ..data import MarketData
from .base import Account, Broker, Fill, Order, Position

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS positions (
    symbol TEXT PRIMARY KEY, qty INTEGER NOT NULL, avg_cost REAL NOT NULL,
    stop_price REAL, opened TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, symbol TEXT, side TEXT, qty INTEGER,
    price REAL, commission REAL, kind TEXT, realized_pnl REAL, reason TEXT);
"""


class SimBroker(Broker):
    def __init__(self, md: MarketData, db_path: str, budget: float, commission_per_share: float = 0.005,
                 min_commission: float = 1.0, slippage_pct: float = 0.05):
        self.md = md
        self.cps, self.min_comm, self.slip = commission_per_share, min_commission, slippage_pct / 100
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path)
        self.db.executescript(SCHEMA)
        if self._meta("cash") is None:
            self._set_meta("cash", budget)
            self._set_meta("starting_cash", budget)
            self.db.commit()

    # ---- helpers ------------------------------------------------------
    def _meta(self, key: str) -> str | None:
        r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def _set_meta(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, str(value)))

    def _now(self) -> str:
        if self.md.live:
            return datetime.now(timezone.utc).isoformat(timespec="seconds")
        return str(self.md.as_of)

    @property
    def cash(self) -> float:
        return float(self._meta("cash"))

    def commission(self, qty: int) -> float:
        return round(max(self.min_comm, qty * self.cps), 2)

    def _price(self, sym: str) -> float:
        p = self.md.price_now(sym)
        if p is None:  # no quote for today: fall back to the last close
            bars = self.md.bars(sym, 1)
            if bars.empty:
                raise ValueError(f"no price for {sym}")
            p = float(bars["Close"].iloc[-1])
        return p

    # ---- Broker interface ---------------------------------------------
    def get_prices(self, symbols: list[str]) -> dict[str, float]:
        out = {}
        for s in symbols:
            try:
                out[s] = self._price(s)
            except ValueError:
                pass
        return out

    def get_positions(self) -> dict[str, Position]:
        rows = self.db.execute("SELECT symbol, qty, avg_cost, stop_price, opened FROM positions")
        return {r[0]: Position(*r) for r in rows}

    def get_account(self) -> Account:
        pos = self.get_positions()
        prices = self.get_prices(list(pos))
        value = sum(p.qty * prices.get(s, p.avg_cost) for s, p in pos.items())
        return Account(cash=self.cash, positions_value=value)

    def place_order(self, order: Order, fill_price: float | None = None) -> Fill:
        if order.qty <= 0:
            raise ValueError("qty must be positive")
        mkt = fill_price if fill_price is not None else self._price(order.symbol)
        price = mkt * (1 + self.slip) if order.side == "BUY" else mkt * (1 - self.slip)
        fee = self.commission(order.qty)
        pos = self.get_positions().get(order.symbol)
        pnl = None

        if order.side == "BUY":
            cost = price * order.qty + fee
            if cost > self.cash + 1e-6:
                raise ValueError(f"insufficient cash: need {cost:.2f}, have {self.cash:.2f} (no margin)")
            if pos:
                raise ValueError(f"already holding {order.symbol}; one entry per symbol")
            self._set_meta("cash", self.cash - cost)
            self.db.execute("INSERT INTO positions VALUES (?,?,?,?,?)",
                            (order.symbol, order.qty, price + fee / order.qty, order.stop_price, self._now()))
        else:
            if not pos or pos.qty < order.qty:
                raise ValueError(f"cannot sell {order.qty} {order.symbol}: not held (no shorting)")
            proceeds = price * order.qty - fee
            pnl = round(proceeds - pos.avg_cost * order.qty, 2)
            self._set_meta("cash", self.cash + proceeds)
            if pos.qty == order.qty:
                self.db.execute("DELETE FROM positions WHERE symbol=?", (order.symbol,))
            else:
                self.db.execute("UPDATE positions SET qty=? WHERE symbol=?", (pos.qty - order.qty, order.symbol))

        fill = Fill(order.symbol, order.side, order.qty, round(price, 4), fee, self._now(), order.kind, pnl)
        self.db.execute(
            "INSERT INTO fills (ts, symbol, side, qty, price, commission, kind, realized_pnl, reason)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (fill.ts, fill.symbol, fill.side, fill.qty, fill.price, fill.commission, fill.kind, pnl, order.reason))
        self.db.commit()
        return fill

    def update_stop(self, symbol: str, stop_price: float) -> None:
        self.db.execute("UPDATE positions SET stop_price=? WHERE symbol=?", (stop_price, symbol))
        self.db.commit()

    def process_stops(self) -> list[Fill]:
        """Fire every stop the price crossed since the last check (completed days + today's price)."""
        checked = self._meta("stops_checked_through") or ""
        fills = []
        for sym, pos in self.get_positions().items():
            if pos.stop_price is None:
                continue
            bars = self.md.bars(sym)
            # completed days not yet checked, from the entry day on. The entry day's full
            # low counts too (conservative: we can't tell if it came before or after the buy).
            bars = bars[[str(d) > checked and str(d) >= pos.opened[:10] for d in bars.index.date]]
            hit = None
            for _, bar in bars.iterrows():
                if bar["Low"] <= pos.stop_price:
                    hit = min(pos.stop_price, float(bar["Open"]))  # gap below the stop fills at the open
                    break
            # Checks during the day: today's low so far counts for positions bought BEFORE today
            # (a dip below the stop between two checks still sells, at the stop price).
            # For a position bought today we can't tell if the low came before the buy, so
            # only the current price counts until the day is complete.
            today = self.md.today_bar(sym)
            if (hit is None and self.md.live and today is not None
                    and pos.opened[:10] < str(self.md.as_of) and float(today["Low"]) <= pos.stop_price):
                hit = min(pos.stop_price, float(today["Open"]))
            now = self.md.price_now(sym)
            if hit is None and now is not None and now <= pos.stop_price:
                hit = now
            if hit is not None:
                fills.append(self.place_order(
                    Order(sym, "SELL", pos.qty, reason=f"stop-loss {pos.stop_price}", kind="stop"), fill_price=hit))
        if self.md.bars("SPY", 1).shape[0]:
            self._set_meta("stops_checked_through", str(self.md.bars("SPY", 1).index[-1].date()))
            self.db.commit()
        return fills

    # ---- reporting ----------------------------------------------------
    def fills(self) -> list[dict]:
        cur = self.db.execute("SELECT ts, symbol, side, qty, price, commission, kind, realized_pnl, reason FROM fills")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur]

    def close(self) -> None:
        self.db.close()
