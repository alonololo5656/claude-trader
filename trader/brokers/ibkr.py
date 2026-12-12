"""IBKRBroker - Interactive Brokers via ib_async (phase 2).

STATUS: written against the ib_async API but NOT yet tested with a real
TWS / IB Gateway. Test it on an IBKR paper account (broker: ibkr_paper) first.

  pip install ib_async
  TWS: File > Global Configuration > API > Settings > "Enable ActiveX and Socket Clients"

Differences from the simulator:
  * A BUY is sent as a market order with an attached STOP order (a "bracket").
    The stop lives at IBKR, so it protects you even while the bot is off.
  * process_stops() does nothing: IBKR fires the stops itself.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .base import Account, Broker, Fill, Order, Position


class IBKRBroker(Broker):
    def __init__(self, host: str, port: int, client_id: int):
        try:
            from ib_async import IB
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Run: pip install ib_async") from e
        self.ib = IB()
        self.ib.connect(host, port, clientId=client_id, timeout=20)
        self._opened: dict[str, str] = {}

    def _contract(self, symbol: str):
        from ib_async import Stock

        c = Stock(symbol, "SMART", "USD")
        self.ib.qualifyContracts(c)
        return c

    def _stop_orders(self) -> dict[str, object]:
        return {t.contract.symbol: t for t in self.ib.openTrades() if t.order.orderType == "STP"}

    def get_prices(self, symbols: list[str]) -> dict[str, float]:
        tickers = self.ib.reqTickers(*[self._contract(s) for s in symbols])
        return {t.contract.symbol: float(t.marketPrice()) for t in tickers if t.marketPrice() == t.marketPrice()}

    def get_account(self) -> Account:
        vals = {v.tag: float(v.value) for v in self.ib.accountValues()
                if v.currency == "USD" and v.tag in ("TotalCashValue", "GrossPositionValue")}
        return Account(cash=vals.get("TotalCashValue", 0.0), positions_value=vals.get("GrossPositionValue", 0.0))

    def get_positions(self) -> dict[str, Position]:
        stops = self._stop_orders()
        out = {}
        for p in self.ib.positions():
            sym = p.contract.symbol
            stop = stops[sym].order.auxPrice if sym in stops else None
            out[sym] = Position(sym, int(p.position), float(p.avgCost), stop, self._opened.get(sym, ""))
        return out

    def place_order(self, order: Order) -> Fill:
        from ib_async import MarketOrder, StopOrder

        contract = self._contract(order.symbol)
        parent = MarketOrder(order.side, order.qty, transmit=order.stop_price is None)
        trade = self.ib.placeOrder(contract, parent)
        if order.side == "BUY" and order.stop_price is not None:
            stop = StopOrder("SELL", order.qty, round(order.stop_price, 2),
                             parentId=trade.order.orderId, tif="GTC", transmit=True)
            self.ib.placeOrder(contract, stop)
        if order.side == "SELL":  # selling the position: cancel its stop
            st = self._stop_orders().get(order.symbol)
            if st:
                self.ib.cancelOrder(st.order)
        while not trade.isDone():
            self.ib.waitOnUpdate(timeout=30)
        s = trade.orderStatus
        if s.status != "Filled":
            raise RuntimeError(f"IBKR order {order.side} {order.symbol} ended as {s.status}")
        fee = sum((f.commissionReport.commission or 0.0) for f in trade.fills)
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if order.side == "BUY":
            self._opened[order.symbol] = ts
        return Fill(order.symbol, order.side, int(s.filled), float(s.avgFillPrice), round(fee, 2), ts, order.kind)

    def update_stop(self, symbol: str, stop_price: float) -> None:
        st = self._stop_orders().get(symbol)
        if not st:
            raise RuntimeError(f"no open stop order for {symbol}")
        st.order.auxPrice = round(stop_price, 2)
        self.ib.placeOrder(st.contract, st.order)  # re-sending an order with the same id modifies it

    def close(self) -> None:
        self.ib.disconnect()
