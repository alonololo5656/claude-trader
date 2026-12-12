"""executor.py - sends only the approved decisions to the broker.

* --dry-run: prints what it WOULD do and touches nothing.
* If one order fails, the rest of the day's orders are cancelled: on errors the
  bot stops instead of improvising.
"""
from __future__ import annotations

from .brokers.base import Broker
from .risk import Verdict


def execute(verdict: Verdict, broker: Broker, dry_run: bool, log=print) -> tuple[list[dict], list[dict]]:
    """Returns (fills, results). results has one row per approved decision."""
    fills, results = [], []
    aborted = None
    for a in verdict.approved:
        d = a.decision
        row = {"symbol": d.symbol.upper(), "action": d.action, "reason": d.reason}
        if aborted:
            results.append({**row, "executed": f"no (aborted: {aborted})"})
            continue
        if dry_run:
            what = (f"{a.order.side} {a.order.qty} {a.order.symbol}" + (f" stop {a.order.stop_price}" if a.order and
                    a.order.stop_price else "")) if a.order else f"MOVE_STOP {d.symbol} -> {a.new_stop}"
            log(f"  [dry-run] would {what}")
            results.append({**row, "qty": a.order.qty if a.order else "", "stop": a.new_stop or
                            (a.order.stop_price if a.order else ""), "executed": "dry-run"})
            continue
        try:
            if a.order:
                f = broker.place_order(a.order)
                fills.append(f.to_dict())
                log(f"  {f.side:<4} {f.qty:>5} {f.symbol:<6} @ {f.price:>9.2f}"
                    + (f"  stop {a.order.stop_price}  (risk ${a.risk_usd:,.0f})" if a.order.stop_price else "")
                    + (f"  P&L ${f.realized_pnl:+,.2f}" if f.realized_pnl is not None else ""))
                results.append({**row, "qty": f.qty, "price": f.price, "stop": a.order.stop_price or "",
                                "executed": "yes", "realized_pnl": f.realized_pnl if f.realized_pnl is not None else ""})
            else:
                broker.update_stop(d.symbol.upper(), a.new_stop)
                log(f"  STOP {d.symbol:<6} raised to {a.new_stop}")
                results.append({**row, "stop": a.new_stop, "executed": "yes"})
        except Exception as e:
            aborted = str(e)
            log(f"  ! order failed, stopping for today: {e}")
            results.append({**row, "executed": f"no (error: {e})"})
    return fills, results
