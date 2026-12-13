"""risk.py - the gatekeeper. Every decision passes through here before it can trade.

Claude proposes; this file decides. The rules are plain code, so no prompt,
model mistake or odd reply can get around them. A decision that breaks a rule
is REJECTED with a reason (never quietly resized), so the bot is consistent and
every rejection shows up in the journal.

The 2% rule, step by step (BUY):
  risk per share  = entry price - stop price
  max risk ($)    = 2% x account value (capped at the budget)
  max shares      = max risk / risk per share
So a tight stop allows more shares and a wide stop fewer: the loss if the stop
is hit stays about the same. The final size is the smallest of four caps:
  2% risk  |  20% of budget per position  |  room left under the budget  |  cash
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .brain import Decision
from .brokers.base import Order, Position
from .config import Limits


@dataclass
class RiskContext:
    budget: float
    equity: float
    cash: float
    positions: dict[str, Position]
    prices: dict[str, float]
    whitelist: set[str]
    limits: Limits
    trades_today: int = 0           # BUY/SELL already done today (stop exits not counted)
    daily_loss_halt: bool = False   # True once the daily loss limit was hit
    daily_risk_room: float | None = None  # $ that may still be lost today (None = no cap). New BUYs must fit:
                                          # open risk at the stops + the new trade's risk <= this room
    slippage_pct: float = 0.05      # used to estimate the real fill price


@dataclass
class Approved:
    decision: Decision
    order: Order | None = None      # BUY / SELL
    new_stop: float | None = None   # MOVE_STOP
    risk_usd: float | None = None   # BUY: loss if the stop is hit


@dataclass
class Verdict:
    approved: list[Approved] = field(default_factory=list)
    rejected: list[tuple[Decision, str]] = field(default_factory=list)


def max_buy_qty(ctx: RiskContext, price: float, stop: float, exposure: float, cash: float) -> tuple[int, str]:
    """Largest share count allowed by every limit, and the name of the limit that binds."""
    L = ctx.limits
    est = price * (1 + ctx.slippage_pct / 100)
    risk_per_share = est - stop
    caps = {
        f"{L.risk_per_trade_pct}% risk": (L.risk_per_trade_pct / 100) * min(ctx.equity, ctx.budget) / risk_per_share,
        f"{L.max_position_pct}% position cap": (L.max_position_pct / 100) * ctx.budget / est,
        "budget exposure cap": (ctx.budget - exposure) / est,
        "available cash": (cash - 5.0) / est,  # $5 buffer for the commission
    }
    if ctx.daily_risk_room is not None:
        caps["daily loss room"] = (ctx.daily_risk_room - open_risk(ctx)) / risk_per_share
    name = min(caps, key=caps.get)
    return max(0, math.floor(caps[name])), name


def open_risk(ctx: RiskContext) -> float:
    """$ lost if every held position fell to its stop right now (no stop = the whole position)."""
    total = 0.0
    for s, p in ctx.positions.items():
        price = ctx.prices.get(s, p.avg_cost)
        floor = p.stop_price if p.stop_price is not None else 0.0
        total += max(0.0, (price - floor) * p.qty)
    return total


def validate(decisions: list[Decision], ctx: RiskContext) -> Verdict:
    v = Verdict()
    L = ctx.limits
    seen: set[str] = set()
    trades_left = L.max_trades_per_day - ctx.trades_today
    exposure = sum(p.qty * ctx.prices.get(s, p.avg_cost) for s, p in ctx.positions.items())
    cash = ctx.cash

    def reject(d: Decision, why: str) -> None:
        v.rejected.append((d, why))

    # SELLs first (they free cash), then stop moves, then BUYs. HOLD needs nothing.
    order = {"SELL": 0, "MOVE_STOP": 1, "BUY": 2, "HOLD": 3}
    for d in sorted(decisions, key=lambda d: order[d.action]):
        sym = d.symbol.upper().strip()
        if d.action == "HOLD":
            continue
        if sym in seen:
            reject(d, "more than one decision for the same symbol")
            continue
        seen.add(sym)
        if sym not in ctx.whitelist:
            reject(d, "not in the whitelist")
            continue
        price = ctx.prices.get(sym)
        if not price or price <= 0 or not math.isfinite(price):
            reject(d, "no valid price")
            continue
        held = ctx.positions.get(sym)

        if d.action == "MOVE_STOP":
            if not held:
                reject(d, "MOVE_STOP on a symbol not held")
            elif not (0 < d.stop_loss < price):
                reject(d, f"new stop {d.stop_loss} must be below the price {price:.2f}")
            elif held.stop_price is not None and d.stop_loss <= held.stop_price:
                reject(d, f"a stop may only go up (current {held.stop_price})")
            else:
                v.approved.append(Approved(d, new_stop=round(d.stop_loss, 2)))
            continue

        # BUY and SELL are trades
        if ctx.daily_loss_halt:
            reject(d, f"daily loss limit ({L.max_daily_loss_pct}%) hit: no new trades today")
            continue
        if trades_left <= 0:
            reject(d, f"max {L.max_trades_per_day} trades per day reached")
            continue

        if d.action == "SELL":
            if not held:
                reject(d, "not held (no short selling)")
                continue
            if d.qty < 0 or d.qty > held.qty:
                reject(d, f"qty {d.qty} invalid (holding {held.qty})")
                continue
            qty = held.qty if d.qty == 0 else d.qty
            v.approved.append(Approved(d, order=Order(sym, "SELL", qty, reason=d.reason)))
            exposure -= qty * price
            cash += qty * price * (1 - ctx.slippage_pct / 100)
            trades_left -= 1
            continue

        # ---- BUY ----
        if held:
            reject(d, "already holding it (one position per symbol)")
            continue
        if d.stop_loss <= 0 or d.stop_loss >= price:
            reject(d, f"BUY needs a stop_loss below the price {price:.2f}")
            continue
        dist = (price - d.stop_loss) / price * 100
        if dist < L.min_stop_distance_pct or dist > L.max_stop_distance_pct:
            reject(d, f"stop distance {dist:.1f}% outside {L.min_stop_distance_pct}-{L.max_stop_distance_pct}%")
            continue
        if d.qty < 0:
            reject(d, "negative qty")
            continue
        max_qty, binding = max_buy_qty(ctx, price, d.stop_loss, exposure, cash)
        if max_qty < 1:
            reject(d, f"not even 1 share fits ({binding})")
            continue
        if d.qty > max_qty:
            reject(d, f"qty {d.qty} > allowed {max_qty} ({binding})")
            continue
        qty = d.qty or max_qty
        est = price * (1 + ctx.slippage_pct / 100)
        risk_usd = round((est - d.stop_loss) * qty, 2)
        v.approved.append(Approved(d, order=Order(sym, "BUY", qty, stop_price=round(d.stop_loss, 2), reason=d.reason),
                                   risk_usd=risk_usd))
        exposure += qty * est
        cash -= qty * est
        trades_left -= 1
        if ctx.daily_risk_room is not None:
            ctx.daily_risk_room -= risk_usd
    return v


def daily_loss_cap(budget: float, limit_pct: float) -> float:
    """The most the account may lose in one day, in $: limit_pct of the ORIGINAL budget (not of profits)."""
    return limit_pct / 100 * budget


def loss_today(equity_now: float, equity_prev: float | None) -> float:
    """$ lost since the previous run (the start of the day). 0 when flat or up, or on the first run."""
    return max(0.0, equity_prev - equity_now) if equity_prev else 0.0


def daily_loss_hit(equity_now: float, equity_prev: float | None, limit_pct: float, budget: float) -> bool:
    """True once today's loss reaches limit_pct of the original budget (e.g. 3% of $1,000 = $30)."""
    return bool(equity_prev) and loss_today(equity_now, equity_prev) >= daily_loss_cap(budget, limit_pct) - 1e-9
