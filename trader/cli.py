"""Command line.

  python -m trader init                      open a fresh simulated account with BUDGET
  python -m trader run [--dry-run]           run today's cycle now
  python -m trader run --wait                wait until 10:00 New York, then run (for Task Scheduler)
  python -m trader schedule                  stay running and trade once every trading day
  python -m trader status                    account and positions
  python -m trader report                    the daily report vs SPY
  python -m trader backtest --months 6       replay the last 6 months (--brain rules = free)
  python -m trader chat                      ask the bot questions in plain language (read-only)
  python -m trader update-universe           refresh the S&P 500 list
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path

from .bot import position_view, run_day
from .brain import make_brain
from .brokers.sim import SimBroker
from .config import Config, load_config
from .data import exchange_today, load_synthetic, load_yahoo, next_run, wait_until
from .journal import Journal

LIVE_PHRASE = "I ACCEPT REAL MONEY RISK"
SP500_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"


def live_guard(cfg: Config) -> None:
    """Real money needs two separate, deliberate steps."""
    if cfg.broker != "ibkr_live":
        return
    if os.environ.get("LIVE_TRADING", "").lower() != "true":
        sys.exit("broker is ibkr_live but LIVE_TRADING=true is not set in .env. Refusing to start.")
    print("!" * 60 + "\n  LIVE TRADING WITH REAL MONEY\n" + "!" * 60)
    if not sys.stdin.isatty():
        sys.exit("Live trading needs a typed confirmation. Start it from a terminal (e.g. `schedule`), not a task.")
    if input(f'Type exactly "{LIVE_PHRASE}" to continue: ').strip() != LIVE_PHRASE:
        sys.exit("Confirmation did not match. Not trading.")


def load_market(cfg: Config, symbols: list[str], args, years: int = 2, cached: bool = False):
    if getattr(args, "synthetic", False):
        return load_synthetic(symbols)
    print(f"Downloading prices for {len(symbols)} symbols ...")
    return load_yahoo(symbols, years=years, cache_dir=str(Path(cfg.data_dir) / "cache") if cached else None)


def make_broker(cfg: Config, md):
    if cfg.broker == "sim":
        return SimBroker(md, cfg.sim_db, cfg.budget, cfg.commission_per_share, cfg.min_commission, cfg.slippage_pct)
    from .brokers.ibkr import IBKRBroker

    port = cfg.ibkr_live_port if cfg.broker == "ibkr_live" else cfg.ibkr_paper_port
    return IBKRBroker(cfg.ibkr_host, port, cfg.ibkr_client_id)


def _starting_cash(cfg: Config) -> float:
    if cfg.broker == "sim" and Path(cfg.sim_db).exists():
        import sqlite3

        r = sqlite3.connect(cfg.sim_db).execute("SELECT value FROM meta WHERE key='starting_cash'").fetchone()
        if r:
            return float(r[0])
    return cfg.budget


# ---------------------------------------------------------------------------


def cmd_init(cfg: Config, args) -> None:
    if cfg.broker != "sim":
        sys.exit("init resets the simulator only (broker: sim).")
    if Path(cfg.sim_db).exists() and not args.force:
        sys.exit(f"{cfg.sim_db} exists. Add --force to erase it and start over.")
    for f in (cfg.sim_db, *(Path(cfg.data_dir) / n for n in ("trades.csv", "equity.csv", "journal.jsonl"))):
        Path(f).unlink(missing_ok=True)
    SimBroker(load_synthetic(["SPY"], days=5), cfg.sim_db, cfg.budget).close()
    print(f"Simulated account opened with ${cfg.budget:,.2f} virtual cash.")


def cmd_run(cfg: Config, args) -> None:
    live_guard(cfg)
    _run(cfg, args)


def is_due(cfg: Config, journal: Journal) -> tuple[bool, str]:
    """For cloud schedulers that fire more than once: run only after run_at, and only once a day."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo(cfg.timezone))
    hh, mm = map(int, cfg.run_at.split(":"))
    if (now.hour, now.minute) < (hh, mm):
        return False, f"too early: {now:%H:%M} < {cfg.run_at} {cfg.timezone}"
    if any(r["date"] == str(now.date()) for r in journal.equity_rows()):
        return False, f"already ran today ({now.date()})"
    return True, ""


def _run(cfg: Config, args) -> None:
    if getattr(args, "if_market_open", False):
        from .data import market_open_now

        is_open, why = market_open_now(cfg.timezone)
        if not is_open:
            print(f"Not running: {why}")
            return
    if getattr(args, "if_due", False):
        due, why = is_due(cfg, Journal(cfg.data_dir))
        if not due:
            print(f"Not running: {why}")
            return
    if getattr(args, "wait", False):
        wait_until(cfg.run_at, cfg.timezone)
    if cfg.mode == "daytrade":
        if not args.dry_run:
            inside, why = in_paper_window(cfg, exchange_today(cfg.timezone))
            if not inside:
                print(f"Not trading: {why}")
                return
        return _run_daytrade(cfg, args)
    whitelist = cfg.universe()
    md = load_market(cfg, whitelist, args)
    md.live = True
    md.as_of = exchange_today(cfg.timezone) if not args.synthetic else md.frames["SPY"].index[-1].date()
    if getattr(args, "last_day", False):  # test on a weekend/holiday: replay the last trading day, never trade
        md.as_of = md.frames["SPY"].index[-1].date()
        args.dry_run = True
    if not args.dry_run:
        inside, why = in_paper_window(cfg, md.as_of)
        if not inside:
            print(f"Not trading: {why}")
            if cfg.paper_end and str(md.as_of) > cfg.paper_end:
                write_paper_summary(cfg)
            return
    broker = make_broker(cfg, md)
    brain = make_brain(args.brain or "claude", cfg.model, cfg.effort, cfg.rules)
    if brain.name == "newsgap":
        brain.md, brain.data_dir = md, cfg.data_dir
    journal = Journal(cfg.data_dir)
    print(f"=== {md.as_of}  brain={brain.name}  mode={cfg.mode}  broker={cfg.broker}"
          f"{'  DRY-RUN' if args.dry_run else ''} ===")
    try:
        news_fn = None
        if not args.synthetic:
            from .news import fetch_headlines

            news_fn = fetch_headlines
        run_day(cfg, md, broker, brain, journal, whitelist, dry_run=args.dry_run, news_fn=news_fn)
        if not args.dry_run:
            text = journal.report(str(md.as_of), position_view(cfg, md, broker), _starting_cash(cfg))
            print("\n" + text)
            rep = Path(cfg.data_dir) / "reports" / f"{md.as_of}.txt"
            rep.parent.mkdir(parents=True, exist_ok=True)
            rep.write_text(text, encoding="utf-8")
    finally:
        broker.close()
    if not args.dry_run and cfg.paper_end and str(md.as_of) >= cfg.paper_end:
        write_paper_summary(cfg)


def in_paper_window(cfg: Config, day) -> tuple[bool, str]:
    """The two-week demo test trades only between paper_test.start and .end (inclusive)."""
    d = str(day)
    if cfg.paper_start and d < cfg.paper_start:
        return False, f"the paper test starts on {cfg.paper_start}"
    if cfg.paper_end and d > cfg.paper_end:
        return False, f"the paper test ended on {cfg.paper_end}"
    return True, ""


def window_returns(equity: list[float], days: int = 10) -> list[float]:
    """Return (as a fraction) over every rolling window of `days` trading days.
    equity[0] is the start (before day 1), equity[i] the close of trading day i."""
    return [equity[i + days] / equity[i] - 1 for i in range(len(equity) - days) if equity[i] > 0]


def window_summary(equity: list[float], budget: float, days: int = 10, target_pct: float = 20.0) -> str:
    r = window_returns(equity, days)
    if not r:
        return f"Two-week windows: fewer than {days} trading days, nothing to show."
    s = sorted(r)
    med = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
    target_usd = budget * target_pct / 100
    hits = sum(1 for i in range(len(equity) - days) if equity[i + days] - equity[i] >= target_usd - 1e-9)
    return (f"Every {days}-trading-day window ({len(r)} windows): best {max(r):+.2%}   worst {min(r):+.2%}   "
            f"median {med:+.2%}\n"
            f"Windows that made ${target_usd:,.0f} or more ({target_pct:.0f}% of ${budget:,.0f}): "
            f"{hits} of {len(r)}")


def write_paper_summary(cfg: Config) -> None:
    """Final report of the paper test: start vs end, trades, every day's equity."""
    j = Journal(cfg.data_dir)
    rows = [r for r in j.equity_rows() if (not cfg.paper_start or r["date"] >= cfg.paper_start)
            and (not cfg.paper_end or r["date"] <= cfg.paper_end)]
    out = Path(cfg.data_dir) / "reports" / "paper_test.txt"
    if not rows or out.exists():
        return
    trades = [t for t in j.trade_rows() if cfg.paper_start <= t.get("date", "")[:10] <= (cfg.paper_end or "9999")]
    pnl = [float(t["realized_pnl"]) for t in trades if t.get("realized_pnl") not in (None, "")]
    end_eq = float(rows[-1]["equity"])
    lines = [f"Paper test {cfg.paper_start} .. {cfg.paper_end}  (mode: {cfg.mode})",
             f"Start ${cfg.budget:,.2f}   end ${end_eq:,.2f}   ({end_eq / cfg.budget - 1:+.2%}, "
             f"${end_eq - cfg.budget:+,.2f})",
             f"Closed trades {len(pnl)}   wins {sum(1 for x in pnl if x > 0)}   "
             f"losses {sum(1 for x in pnl if x <= 0)}", "", "Day          equity"]
    lines += [f"{r['date']}   ${float(r['equity']):,.2f}" for r in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_schedule(cfg: Config, args) -> None:
    live_guard(cfg)  # asked once, when the scheduler starts
    args.wait = False
    every = getattr(args, "every", None) or cfg.check_every_minutes
    if every:
        return _schedule_intraday(cfg, args, every)
    print(f"Scheduler on: every US trading day at {cfg.run_at} {cfg.timezone}. Ctrl+C to stop.")
    try:
        while True:
            nxt = next_run(cfg.run_at, cfg.timezone)
            print(f"Next run: {nxt:%Y-%m-%d %H:%M %Z}")
            while (remaining := (nxt - nxt.now(nxt.tzinfo)).total_seconds()) > 0:
                time.sleep(min(remaining, 600))
            try:
                _run(cfg, args)
            except SystemExit as e:
                print(f"run stopped: {e}")
            except Exception as e:  # keep the scheduler alive; the next day is a fresh start
                print(f"run failed: {e}", file=sys.stderr)
            time.sleep(60)
    except KeyboardInterrupt:
        print("Scheduler stopped.")


def _schedule_intraday(cfg: Config, args, every: int) -> None:
    """Check every `every` minutes while the US market is open. Ctrl+C to stop."""
    from .data import market_open_now

    print(f"Scheduler on: every {every} min while the US market is open (09:40-16:00 New York). Ctrl+C to stop.")
    try:
        while True:
            is_open, why = market_open_now(cfg.timezone)
            if is_open:
                try:
                    _run(cfg, args)
                except SystemExit as e:
                    print(f"run stopped: {e}")
                except Exception as e:  # keep the scheduler alive; the next check is a fresh start
                    print(f"run failed: {e}", file=sys.stderr)
                time.sleep(every * 60)
            else:
                print(f"Waiting: {why}")
                time.sleep(15 * 60)
    except KeyboardInterrupt:
        print("Scheduler stopped.")


def cmd_status(cfg: Config, args) -> None:
    whitelist = cfg.universe()
    broker_syms = ["SPY"]
    if cfg.broker == "sim" and Path(cfg.sim_db).exists():
        import sqlite3

        broker_syms += [r[0] for r in sqlite3.connect(cfg.sim_db).execute("SELECT symbol FROM positions")]
    md = load_market(cfg, sorted(set(broker_syms) & (set(whitelist) | {"SPY"})), args)
    md.live = True
    md.as_of = md.frames["SPY"].index[-1].date()
    broker = make_broker(cfg, md)
    acct = broker.get_account()
    start = _starting_cash(cfg)
    print(f"Equity ${acct.equity:,.2f}  cash ${acct.cash:,.2f}  in stocks ${acct.positions_value:,.2f}  "
          f"P&L {acct.equity / start - 1:+.2%}")
    for s, p in position_view(cfg, md, broker).items():
        print(f"  {s:<6} {p['qty']:>5} sh  cost {p['avg_cost']:>8.2f}  now {p['price']:>8.2f}  "
              f"stop {p['stop_price'] or 0:>8.2f}  {p['pnl_pct']:+.2f}%")
    broker.close()


def cmd_report(cfg: Config, args) -> None:
    j = Journal(cfg.data_dir)
    rows = j.equity_rows()
    if not rows:
        sys.exit("No history yet. Run the bot first.")
    print(j.report(rows[-1]["date"], {}, _starting_cash(cfg)))


def cmd_backtest(cfg: Config, args) -> None:
    """Replay the last N months day by day, with the same code as live trading.

    Decision price = that day's open. Stops are checked against each day's low.
    Uses a separate in-memory account; your simulated account is not touched.
    """
    brain_kind = args.brain or "rules"
    whitelist = cfg.universe()
    end = date.today()
    start = end - timedelta(days=int(args.months * 30.5))
    md = load_market(cfg, whitelist, args, years=max(2, int(args.months / 12) + 2), cached=True)
    md.live = False
    days = md.trading_days(start, end)
    if brain_kind == "claude" and not args.yes:
        sys.exit(f"This makes {len(days)} paid Claude API calls (one per trading day). "
                 "Add --yes to confirm, or use --brain rules (free).")
    out_dir = Path(cfg.data_dir) / f"backtest_{brain_kind}_{date.today()}_{args.months}m"
    if out_dir.exists():
        for f in out_dir.iterdir():
            f.unlink()
    journal = Journal(str(out_dir))
    broker = SimBroker(md, ":memory:", cfg.budget, cfg.commission_per_share, cfg.min_commission, cfg.slippage_pct)
    brain = make_brain(brain_kind, cfg.model, cfg.effort, cfg.rules)
    quiet = (lambda *a, **k: None) if not args.verbose else print
    peak, mdd = cfg.budget, 0.0
    curve = [cfg.budget]
    for i, d in enumerate(days):
        md.as_of = d
        run_day(cfg, md, broker, brain, journal, whitelist, log=quiet)
        eq = broker.get_account().equity
        curve.append(eq)
        peak, mdd = max(peak, eq), max(mdd, 1 - eq / peak)
        if i % 10 == 0 or i == len(days) - 1:
            print(f"{d}  equity ${eq:,.2f}  positions {len(broker.get_positions())}")
    fills = broker.fills()
    closed = [f["realized_pnl"] for f in fills if f["realized_pnl"] is not None]
    wins = [x for x in closed if x > 0]
    losses = [x for x in closed if x <= 0]
    spy0, spy1 = md.close_on("SPY", days[0] - timedelta(days=1)), md.close_on("SPY", days[-1])
    final = broker.get_account().equity
    print(f"\n=== Backtest: {brain_kind}, {days[0]} .. {days[-1]} ({len(days)} trading days) ===")
    print(f"Final equity   ${final:,.2f}   ({final / cfg.budget - 1:+.2%})")
    print(f"SPY            {spy1 / spy0 - 1:+.2%}")
    print(f"Max drawdown   {mdd:.2%}")
    print(f"Closed trades  {len(closed)}   win rate {len(wins) / max(1, len(closed)):.0%}   "
          f"profit factor {sum(wins) / max(1e-9, -sum(losses)):.2f}" if closed else "Closed trades  0")
    print(f"Stop-loss exits {sum(1 for f in fills if f['kind'] == 'stop')}   "
          f"commissions ${sum(f['commission'] for f in fills):,.2f}")
    if closed:
        print(f"Avg win ${sum(wins) / max(1, len(wins)):,.2f}   avg loss ${sum(losses) / max(1, len(losses)):,.2f}")
    day_pnl = [b - a for a, b in zip(curve, curve[1:])]
    print(f"Worst day ${min(day_pnl, default=0):+,.2f}   best day ${max(day_pnl, default=0):+,.2f}")
    print(window_summary(curve, cfg.budget))
    print(f"Details: {out_dir}/ (trades.csv, equity.csv, journal.jsonl)")
    print("Note: the pool is TODAY's S&P 500 (survivorship bias), so results look a bit better than reality.")


def dt_config(cfg: Config):
    """Day-trading settings: the same $ limits as the rest of the bot, plus the daytrade section."""
    from .daytrade import DTConfig

    L = cfg.limits
    known = set(DTConfig.__dataclass_fields__)
    extra = {k: v for k, v in cfg.daytrade.items() if k in known and k != "pool"}
    return DTConfig(budget=cfg.budget, risk_per_trade_usd=L.risk_per_trade_pct / 100 * cfg.budget,
                    daily_loss_usd=L.max_daily_loss_pct / 100 * cfg.budget, max_trades=L.max_trades_per_day,
                    commission_per_share=cfg.commission_per_share, min_commission=cfg.min_commission,
                    slippage_pct=cfg.slippage_pct, **extra)


def dt_pool(cfg: Config) -> list[str]:
    pool = cfg.daytrade.get("pool") or ["SPY", "QQQ"]
    if pool == "sp500":
        return cfg.universe()
    return [s.upper() for s in pool]


def cmd_daytrade_backtest(cfg: Config, args) -> None:
    """Replay the day-trading rules on 5-minute bars (Yahoo keeps about 60 days of them)."""
    from .daytrade import backtest, load_intraday, summarize, synthetic_intraday

    dtc = dt_config(cfg)
    if args.no_short:
        dtc.allow_short = False
    pool = dt_pool(cfg)
    if args.synthetic:
        frames = synthetic_intraday(pool[:8], days=30)
    else:
        print(f"Downloading 5-minute bars for {len(pool)} symbols, last {args.days} days ...")
        frames = load_intraday(pool, days=args.days)
    t = backtest(dtc, frames, log=print if args.verbose else None)
    out = Path(cfg.data_dir) / f"daytrade_backtest_{date.today()}"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("trades.csv", t.s.trades), ("days.csv", t.s.days)):
        with (out / name).open("w", newline="", encoding="utf-8-sig") as fh:
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(f"\n=== Day-trading backtest ({'long + short' if dtc.allow_short else 'long only'}, "
          f"${dtc.risk_per_trade_usd:,.0f} per trade, ${dtc.daily_loss_usd:,.0f} a day) ===")
    print(summarize(t))
    print(f"Details: {out}/ (trades.csv, days.csv)")


def _run_daytrade(cfg: Config, args) -> None:
    """One check of the day-trading demo account (simulator only)."""
    from .daytrade import live_step, summarize

    if cfg.broker != "sim":
        sys.exit("Day-trading mode runs in the simulator only (broker: sim).")
    if args.dry_run or getattr(args, "last_day", False):
        print("Day-trading mode: test run, nothing traded. Use `daytrade-backtest` to see how the rules do.")
        return
    path = Path(cfg.data_dir) / "daytrade.json"
    print(f"=== {exchange_today(cfg.timezone)}  mode=daytrade  broker=sim ===")
    t = live_step(dt_config(cfg), dt_pool(cfg), path)
    print(f"Equity ${t.equity({}):,.2f}   open positions {len(t.s.positions)}   trades today {t.s.trades_today}")
    if t.s.days:
        rep = Path(cfg.data_dir) / "reports" / "daytrade.txt"
        rep.parent.mkdir(parents=True, exist_ok=True)
        rep.write_text(summarize(t) + "\n", encoding="utf-8")


def cmd_chat(cfg: Config, args) -> None:
    from .chat import chat

    chat(cfg)


def cmd_update_universe(cfg: Config, args) -> None:
    raw = urllib.request.urlopen(SP500_URL, timeout=30).read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    if len(rows) < 400:
        sys.exit(f"Got only {len(rows)} rows; keeping the old list.")
    Path(cfg.universe_file).parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.universe_file, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "name", "sector"])
        for r in rows:
            w.writerow([r["Symbol"].strip().upper().replace(".", "-"), r["Security"], r["GICS Sector"]])
    print(f"Saved {len(rows)} symbols to {cfg.universe_file}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="trader", description="Claude stock-trading bot")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--synthetic", action="store_true", help="fake offline prices (testing only)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)

    for name, fn in (("run", cmd_run), ("schedule", cmd_schedule)):
        p = sub.add_parser(name)
        p.add_argument("--dry-run", action="store_true", help="decide and show, but place no orders")
        p.add_argument("--brain", choices=["claude", "rules", "plan", "newsgap"])
        if name == "run":
            p.add_argument("--wait", action="store_true", help="wait until run_at (New York time) first")
            p.add_argument("--if-due", action="store_true",
                           help="run only if it's past run_at (New York) and the bot hasn't run today (cloud cron)")
            p.add_argument("--last-day", action="store_true",
                           help="test run on the last trading day's prices (forces --dry-run); works on weekends")
            p.add_argument("--if-market-open", action="store_true",
                           help="run only while the US market is open (for checks several times a day)")
        else:
            p.add_argument("--every", type=int, help="check every N minutes while the market is open")
        p.set_defaults(fn=fn)

    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("report").set_defaults(fn=cmd_report)

    p = sub.add_parser("backtest")
    p.add_argument("--months", type=float, default=6)
    p.add_argument("--brain", choices=["claude", "rules", "plan", "newsgap"])
    p.add_argument("--yes", action="store_true", help="confirm paid Claude calls")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(fn=cmd_backtest)

    p = sub.add_parser("daytrade-backtest", help="test the day-trading rules on recent 5-minute bars")
    p.add_argument("--days", type=int, default=59, help="how far back (Yahoo keeps about 60 days)")
    p.add_argument("--no-short", action="store_true", help="long trades only")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_daytrade_backtest)

    sub.add_parser("chat", help="talk with the bot about the portfolio (read-only)").set_defaults(fn=cmd_chat)
    sub.add_parser("update-universe").set_defaults(fn=cmd_update_universe)

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    args.fn(cfg, args)


if __name__ == "__main__":
    main()
