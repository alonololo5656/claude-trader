"""research.py - which way of trading made the most money, on real past prices?

Compares, with the same $1,000 budget and the same $ limits, fees and slippage:
  swing (daily prices, 12 and 24 months)
    rules bot ........ the bot as it runs today
    SPY hold ......... buy the S&P 500 once and keep it
    trend switch ..... hold SPY while it is above its 200-day average, else long Treasuries (TLT)
  day trading (5-minute prices, the last ~59 days Yahoo keeps)
    ORB 2 a day ...... the day-trading mode as built ($50 risk, 2 trades a day)
    many small ....... up to 8 trades a day, $15 risk each, long + short
    many small long .. the same, long only
    ... and each of those again at $0 commission (most US brokers charge none today)
Simulator only, nothing is traded. Run: python scripts/research.py [--synthetic]
"""
from __future__ import annotations

import argparse
import copy
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trader.bot import run_day  # noqa: E402
from trader.brain import make_brain  # noqa: E402
from trader.brokers.sim import SimBroker  # noqa: E402
from trader.cli import dt_config, dt_pool, load_market  # noqa: E402
from trader.config import load_config  # noqa: E402
from trader.journal import Journal  # noqa: E402

ROWS: list[tuple] = []


def row(name, start, end, final, mdd, trades, fees, note=""):
    ROWS.append((name, f"{start}..{end}", final, final / 1000 - 1, mdd, trades, fees, note))


def drawdown(curve):
    peak, mdd = curve[0], 0.0
    for e in curve:
        peak, mdd = max(peak, e), max(mdd, 1 - e / peak)
    return mdd


def swing(cfg, md, days, label):
    broker = SimBroker(md, ":memory:", cfg.budget, cfg.commission_per_share, cfg.min_commission, cfg.slippage_pct)
    brain = make_brain("rules", cfg.model, cfg.effort, cfg.rules)
    journal = Journal(str(Path("/tmp") / f"research_{label}"))
    curve = [cfg.budget]
    for d in days:
        md.as_of = d
        run_day(cfg, md, broker, brain, journal, cfg.universe(), log=lambda *a, **k: None)
        curve.append(broker.get_account().equity)
    fills = broker.fills()
    closed = [f for f in fills if f["realized_pnl"] is not None]
    row(f"rules bot ({label})", days[0], days[-1], curve[-1], drawdown(curve), len(closed),
        sum(f["commission"] for f in fills))


def hold_and_switch(cfg, md, days, label):
    fee, slip = cfg.min_commission, cfg.slippage_pct / 100
    spy = [md.close_on("SPY", d) for d in days]
    # hold
    p0 = spy[0] * (1 + slip)
    qty = int((1000 - fee) // p0)
    cash = 1000 - fee - qty * p0
    curve = [cash + qty * p for p in spy]
    row(f"SPY hold ({label})", days[0], days[-1], curve[-1], drawdown(curve), 0, fee)
    # trend switch, decided on each day's close, traded at that close (+ slippage, + fees)
    cash, hold, q, fees, switches, curve = 1000.0, None, 0, 0.0, 0, []
    for d in days:
        md.as_of = d
        bars = md.bars("SPY", 260)
        sma = bars["Close"].tail(200).mean() if len(bars) >= 200 else None
        want = "SPY" if sma is None or bars["Close"].iloc[-1] > sma else "TLT"
        if want != hold:
            if hold:
                cash += q * md.close_on(hold, d) * (1 - slip) - fee
                fees += fee
            px = md.close_on(want, d) * (1 + slip)
            q = int((cash - fee) // px)
            cash -= q * px + fee
            fees += fee
            hold, switches = want, switches + 1
        curve.append(cash + q * md.close_on(hold, d))
    row(f"trend switch ({label})", days[0], days[-1], curve[-1], drawdown(curve), switches, fees)


def dip_buy(cfg, md, days, label, sym="SPY"):
    """Buy a short dip in an uptrend: price above its 200-day average and 2-day RSI under 10,
    buy at the close; sell at the close when the price is back above its 5-day average."""
    fee, slip = cfg.min_commission, cfg.slippage_pct / 100
    cash, q, fees, trades, curve = 1000.0, 0, 0.0, 0, []
    for d in days:
        md.as_of = d
        c = md.bars(sym, 260)["Close"]
        px = md.close_on(sym, d)
        if len(c) < 200:
            curve.append(cash + q * px)
            continue
        delta = c.diff().tail(2)
        up, dn = delta.clip(lower=0).mean(), (-delta.clip(upper=0)).mean()
        rsi2 = 100.0 if dn == 0 else 100 - 100 / (1 + up / dn)
        if q == 0 and c.iloc[-1] > c.tail(200).mean() and rsi2 < 10:
            buy = px * (1 + slip)
            q = int((cash - fee) // buy)
            cash -= q * buy + fee
            fees += fee
        elif q and c.iloc[-1] > c.tail(5).mean():
            cash += q * px * (1 - slip) - fee
            fees += fee
            q, trades = 0, trades + 1
        curve.append(cash + q * px)
    row(f"dip buy {sym} ({label})", days[0], days[-1], curve[-1], drawdown(curve), trades, fees)


def intraday(cfg, frames, name, **over):
    from trader.daytrade import backtest

    dtc = dt_config(cfg)
    for k, v in over.items():
        setattr(dtc, k, v)
    t = backtest(dtc, frames)
    eq = [1000.0] + [d["equity"] for d in t.s.days]
    days = [d["day"] for d in t.s.days]
    wins = sum(1 for x in t.s.trades if x["pnl"] > 0)
    row(name, days[0] if days else "-", days[-1] if days else "-", eq[-1], drawdown(eq), len(t.s.trades),
        sum(x["fees"] for x in t.s.trades), f"win {wins / max(1, len(t.s.trades)):.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    # ---- swing, daily prices
    symbols = sorted(set(cfg.universe()) | {"SPY", "TLT", "QQQ"})
    md = load_market(cfg, symbols, args, years=4, cached=True)
    md.live = False
    end = date.today()
    for months, label in ((12, "12m"), (24, "24m")):
        days = md.trading_days(end - timedelta(days=int(months * 30.5)), end)
        if len(days) < 20:
            continue
        hold_and_switch(cfg, md, days, label)
        dip_buy(cfg, md, days, label, "SPY")
        dip_buy(cfg, md, days, label, "QQQ")
        swing(cfg, copy.copy(md), days, label)
        print(f"done {label}", flush=True)

    # ---- day trading, 5-minute prices
    from trader.daytrade import load_intraday, synthetic_intraday

    pool = dt_pool(cfg)
    frames = synthetic_intraday(pool[:8], days=30) if args.synthetic else load_intraday(pool, days=59)
    small = dict(max_trades=8, risk_per_trade_usd=15.0)
    for zero in (False, True):
        tag = " $0 fee" if zero else ""
        fee = dict(commission_per_share=0.0, min_commission=0.0) if zero else {}
        intraday(cfg, frames, f"ORB 2 a day{tag}", **fee)
        intraday(cfg, frames, f"many small{tag}", **small, **fee)
        intraday(cfg, frames, f"many small long{tag}", allow_short=False, **small, **fee)

    print("\n=== Research: $1,000, same limits, fees and slippage ===")
    print(f"{'way':28} {'dates':24} {'final':>10} {'return':>8} {'max dd':>7} {'trades':>6} {'fees':>8}  note")
    for n, dates, final, ret, mdd, tr, fees, note in ROWS:
        print(f"{n:28} {dates:24} ${final:>9,.2f} {ret:>+8.2%} {mdd:>7.1%} {tr:>6} ${fees:>7,.2f}  {note}")


if __name__ == "__main__":
    main()
