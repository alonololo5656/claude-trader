"""bot.py - one trading day, start to finish.

  1. Is the market open today?      no -> stop
  2. Stop-losses                    sell whatever crossed its stop
  3. Daily loss check               down 3% since the last run -> no new trades
  4. Screener                       whole pool -> ~30 candidates
  5. Claude                         reads the snapshot, returns JSON decisions
  6. risk.py                        approves or rejects each one
  7. executor                       places the approved orders (or prints them in --dry-run)
  8. Journal + report               JSONL, CSV, daily report vs SPY
"""
from __future__ import annotations

from .brain import Brain
from .brokers.base import Broker
from .config import Config
from .data import MarketData, indicators, screen
from .executor import execute
from .journal import Journal
from .risk import RiskContext, daily_loss_cap, daily_loss_hit, loss_today, open_risk, validate


def position_view(cfg: Config, md: MarketData, broker: Broker) -> dict:
    positions = broker.get_positions()
    prices = broker.get_prices(list(positions))
    out = {}
    for s, p in positions.items():
        px = prices.get(s, p.avg_cost)
        out[s] = {"qty": p.qty, "avg_cost": round(p.avg_cost, 2), "price": round(px, 2),
                  "stop_price": p.stop_price, "pnl_pct": round((px / p.avg_cost - 1) * 100, 2),
                  "value": round(px * p.qty, 2), "opened": p.opened[:10], "sector": cfg.sectors.get(s, ""),
                  "indicators": indicators(md, s)}
    return out


def run_day(cfg: Config, md: MarketData, broker: Broker, brain: Brain, journal: Journal,
            whitelist: list[str], dry_run: bool = False, log=print, news_fn=None) -> dict:
    today = str(md.as_of)
    entry: dict = {"date": today, "brain": brain.name, "dry_run": dry_run, "fills": [], "rejected": []}

    # 1. market open?
    if not md.is_trading_day():
        log(f"{today}: US market closed (weekend/holiday). Nothing to do.")
        return {**entry, "status": "market closed"}

    # 2. stop-losses (a real broker does this itself; the simulator checks here)
    if not dry_run:
        for f in broker.process_stops():
            log(f"  STOP-LOSS SELL {f.qty} {f.symbol} @ {f.price:.2f}  P&L ${f.realized_pnl:+,.2f}")
            entry["fills"].append(f.to_dict())
            journal.trade(date=today, symbol=f.symbol, action="SELL", qty=f.qty, price=f.price, stop="",
                          reason="stop-loss hit", executed="yes (stop)", realized_pnl=f.realized_pnl)

    # 3. account + daily loss check
    acct = broker.get_account()
    positions = broker.get_positions()
    prev_eq = journal.prev_equity(today)
    loss_cap = daily_loss_cap(cfg.budget, cfg.limits.max_daily_loss_pct)
    lost = loss_today(acct.equity, prev_eq)
    halt = daily_loss_hit(acct.equity, prev_eq, cfg.limits.max_daily_loss_pct, cfg.budget)
    if halt:
        log(f"  !! lost ${lost:,.2f} since last run (limit ${loss_cap:,.2f}): no new trades today")
    trades_today = journal.trades_on(today)

    # 4. screener over the whole whitelist
    candidates = screen(md, whitelist, cfg.candidates, cfg.min_dollar_volume)
    for s, ind in candidates.items():
        ind["sector"] = cfg.sectors.get(s, "")
    pos_view = position_view(cfg, md, broker)
    risk_cap = cfg.limits.risk_per_trade_pct / 100 * min(acct.equity, cfg.budget)
    open_risk_usd = sum(max(0.0, (v["price"] - (v["stop_price"] or 0.0)) * v["qty"]) for v in pos_view.values())
    exposure = acct.positions_value

    snapshot = {
        "date": today,
        "market": {s: indicators(md, s) for s in ("SPY", "QQQ", "IWM") if s in md.frames},
        "account": {"budget": cfg.budget, "equity": round(acct.equity, 2), "cash": round(acct.cash, 2),
                    "stock_exposure": round(exposure, 2),
                    "room_under_budget": round(max(0.0, cfg.budget - exposure), 2)},
        "limits": {
            "risk_per_trade_usd": round(risk_cap, 2),
            "max_position_usd": round(cfg.limits.max_position_pct / 100 * cfg.budget, 2),
            "min_stop_distance_pct": cfg.limits.min_stop_distance_pct,
            "max_stop_distance_pct": cfg.limits.max_stop_distance_pct,
            "trades_left_today": 0 if halt else max(0, cfg.limits.max_trades_per_day - trades_today),
            "daily_loss_limit_hit": halt,
            "daily_loss_limit_usd": round(loss_cap, 2),
            "lost_today_usd": round(lost, 2),
            "open_risk_at_stops_usd": round(open_risk_usd, 2),
            "risk_room_for_new_buys_usd": round(max(0.0, loss_cap - lost - open_risk_usd), 2),
        },
        "positions": pos_view,
        "candidates": candidates,
        "your_recent_days": journal.recent_days(5),
    }

    # 4b. news: only Claude reads it (the rules brain ignores it), so only fetch it then
    if news_fn is not None and brain.name == "claude":
        try:
            snapshot["news"] = news_fn(sorted(set(candidates) | set(pos_view)))
            log(f"  News: headlines for {len(snapshot['news'])} symbols")
        except Exception as e:  # no news is fine: decide on prices alone
            log(f"  News unavailable ({type(e).__name__}): deciding on prices alone")
            snapshot["news"] = {}

    # 5. Claude (or the rules baseline). Nothing usable -> do nothing.
    reply = brain.decide(snapshot)
    entry["usage"] = brain.last_usage
    if reply is None:
        log(f"  Brain gave no usable answer ({brain.last_error}). Doing NOTHING today.")
        entry.update(status="no decision", error=brain.last_error)
    else:
        entry["market_view"] = reply.market_view
        entry["decisions"] = [d.model_dump() for d in reply.decisions]
        log(f"  View: {reply.market_view}")

        # 6. risk check
        prices = broker.get_prices(sorted({d.symbol.upper() for d in reply.decisions} | set(positions)))
        ctx = RiskContext(budget=cfg.budget, equity=acct.equity, cash=acct.cash, positions=positions,
                          prices=prices, whitelist=set(whitelist), limits=cfg.limits, trades_today=trades_today,
                          daily_loss_halt=halt, slippage_pct=cfg.slippage_pct,
                          daily_risk_room=max(0.0, loss_cap - lost))
        verdict = validate(reply.decisions, ctx)
        for d, why in verdict.rejected:
            log(f"  REJECTED {d.action} {d.symbol}: {why}")
            entry["rejected"].append({"symbol": d.symbol, "action": d.action, "why": why})
            journal.trade(date=today, symbol=d.symbol.upper(), action=d.action, qty=d.qty, stop=d.stop_loss or "",
                          reason=d.reason, executed=f"no (rejected: {why})")
        for d in reply.decisions:
            if d.action == "HOLD":
                journal.trade(date=today, symbol=d.symbol.upper(), action="HOLD", reason=d.reason, executed="n/a")

        # 7. execute
        fills, results = execute(verdict, broker, dry_run, log)
        entry["fills"] += fills
        for r in results:
            journal.trade(date=today, **r)
        entry["status"] = "ok"

    # 8. journal + equity record (not in dry-run: nothing changed)
    if not dry_run:
        acct = broker.get_account()
        journal.equity(date=today, equity=round(acct.equity, 2), cash=round(acct.cash, 2),
                       exposure=round(acct.positions_value, 2), spy_close=md.price_now("SPY") or "")
    entry["mode"] = getattr(cfg, "mode", "swing")
    journal.day(entry)
    return entry
