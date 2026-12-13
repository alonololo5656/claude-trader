"""daytrade.py - day-trading mode: in and out on the same day, never holding overnight.

SIMULATOR ONLY. It keeps its own demo account (data/daytrade.json) and never talks to a broker.

The strategy is an opening-range breakout, a common, simple day-trading rule:
  1. The first 15 minutes after the open (09:30-09:45 New York) set a range: its high and its low.
  2. A 5-minute bar that closes above the high with strong volume -> go LONG at the next bar's open.
     Closes below the low -> go SHORT (sell first, buy back later), if allow_short is on.
  3. Stop = the other side of the range. Target = entry + target_r x the risk. Whatever is still
     open at 15:55 is closed. Nothing is held overnight.

The same rules as the rest of the bot, enforced in code:
  - risk per trade (entry to stop) <= risk_per_trade_usd, e.g. $50
  - today's loss, plus what's open at the stops, <= daily_loss_usd (from the ORIGINAL budget), e.g. $100
  - long + short positions together never exceed the budget: no margin, no leverage
  - at most max_trades new trades a day
A bar that touches both the stop and the target counts as a stop (we can't see which came first).

The backtest and the live run use the same step-by-step code: bars are fed one at a time, a signal
on a bar's close fills at the NEXT bar's open, so the backtest can't peek into the future.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import pandas as pd

NY = "America/New_York"


@dataclass
class DTConfig:
    budget: float = 1000.0
    risk_per_trade_usd: float = 50.0
    daily_loss_usd: float = 100.0
    max_trades: int = 2
    allow_short: bool = True          # simulator only: a real account needs margin to short
    range_minutes: int = 15           # the opening range
    bar_minutes: int = 5
    last_entry: str = "15:00"         # no new entries after this (New York)
    flat_at: str = "15:55"            # close everything from this bar on
    target_r: float = 2.0             # take profit at 2x the risk
    min_stop_pct: float = 0.3         # stop closer than this = noise
    max_stop_pct: float = 5.0
    min_volume_ratio: float = 1.5     # breakout bar volume vs the day's average bar so far
    min_price: float = 5.0
    commission_per_share: float = 0.005
    min_commission: float = 1.0
    slippage_pct: float = 0.05


@dataclass
class DTState:
    cash: float
    day: str = ""
    day_start_equity: float = 0.0
    trades_today: int = 0
    halted: bool = False
    traded_today: list[str] = field(default_factory=list)
    positions: dict = field(default_factory=dict)   # sym -> {side, qty, entry, stop, target, opened}
    pending: list = field(default_factory=list)     # [{sym, side, stop, target, signal_ts}]
    last_ts: str = ""
    trades: list = field(default_factory=list)      # closed trades
    days: list = field(default_factory=list)        # [{day, equity, pnl}]


class DayTrader:
    def __init__(self, cfg: DTConfig, state: DTState | None = None, log=print):
        self.cfg = cfg
        self.s = state or DTState(cash=cfg.budget)
        self.log = log

    # ---- money -------------------------------------------------------------
    def fee(self, qty: int) -> float:
        return round(max(self.cfg.min_commission, qty * self.cfg.commission_per_share), 2)

    def equity(self, prices: dict[str, float]) -> float:
        eq = self.s.cash
        for sym, p in self.s.positions.items():
            px = prices.get(sym, p["entry"])
            sign = 1 if p["side"] == "LONG" else -1
            eq += p["qty"] * p["entry"] + sign * (px - p["entry"]) * p["qty"]
        return eq

    def open_risk(self) -> float:
        return sum(abs(p["entry"] - p["stop"]) * p["qty"] for p in self.s.positions.values())

    def exposure(self) -> float:
        return sum(p["qty"] * p["entry"] for p in self.s.positions.values())

    # ---- orders ------------------------------------------------------------
    def _open(self, sym: str, side: str, mkt: float, stop: float, target: float, ts) -> None:
        c = self.cfg
        price = mkt * (1 + c.slippage_pct / 100) if side == "LONG" else mkt * (1 - c.slippage_pct / 100)
        rps = (price - stop) if side == "LONG" else (stop - price)
        if rps <= 0 or abs(rps) / price * 100 < c.min_stop_pct or abs(rps) / price * 100 > c.max_stop_pct:
            self.log(f"  skip {side} {sym}: stop {stop:.2f} no longer fits at {price:.2f}")
            return
        lost = max(0.0, self.s.day_start_equity - self.s.cash - self.exposure())  # realized loss today
        caps = {
            "risk per trade": c.risk_per_trade_usd / rps,
            "daily loss room": (c.daily_loss_usd - lost - self.open_risk()) / rps,
            "budget": (c.budget - self.exposure()) / price,
            "cash": (self.s.cash - 5.0) / price,
        }
        binding = min(caps, key=caps.get)
        qty = max(0, math.floor(caps[binding]))
        if qty < 1:
            self.log(f"  skip {side} {sym}: not even 1 share fits ({binding})")
            return
        fee = self.fee(qty)
        self.s.cash -= qty * price + fee
        self.s.positions[sym] = {"side": side, "qty": qty, "entry": round(price, 4), "stop": round(stop, 4),
                                 "target": round(target, 4), "opened": str(ts), "fee_in": fee}
        self.s.trades_today += 1
        self.s.traded_today.append(sym)
        self.log(f"  {ts:%H:%M} {side} {qty} {sym} @ {price:.2f}  stop {stop:.2f}  target {target:.2f}  "
                 f"risk ${rps * qty:.2f} ({binding})")

    def _close(self, sym: str, mkt: float, why: str, ts) -> None:
        c, p = self.cfg, self.s.positions.pop(sym)
        long = p["side"] == "LONG"
        price = mkt * (1 - c.slippage_pct / 100) if long else mkt * (1 + c.slippage_pct / 100)
        fee = self.fee(p["qty"])
        gross = (price - p["entry"]) * p["qty"] if long else (p["entry"] - price) * p["qty"]
        self.s.cash += p["qty"] * p["entry"] + gross - fee
        pnl = round(gross - fee - p["fee_in"], 2)
        self.s.trades.append({"day": self.s.day, "symbol": sym, "side": p["side"], "qty": p["qty"],
                              "entry": p["entry"], "exit": round(price, 4), "opened": p["opened"], "closed": str(ts),
                              "exit_reason": why, "pnl": pnl, "fees": round(fee + p["fee_in"], 2)})
        self.log(f"  {ts:%H:%M} close {p['side']} {sym} @ {price:.2f} ({why})  P&L ${pnl:+.2f}")

    # ---- one trading day ---------------------------------------------------
    def run_day(self, day_bars: dict[str, pd.DataFrame], complete: bool = True) -> None:
        """Feed one day of 5-minute bars (index = bar start, New York time). In live use, call again
        with more bars as the day goes on: bars already seen are skipped. complete=True = end of day."""
        c = self.cfg
        if not day_bars:
            return
        stamps = sorted(set().union(*[set(df.index) for df in day_bars.values()]))
        if not stamps:
            return
        day = str(stamps[0].date())
        if self.s.day != day:
            for sym in list(self.s.positions):   # left over from a day we didn't see close: exit at the open
                df = day_bars.get(sym)
                px = float(df["Open"].iloc[0]) if df is not None and len(df) else self.s.positions[sym]["entry"]
                self._close(sym, px, "missed close, sold at next open", stamps[0])
            self._new_day(day)
        open_t = datetime.combine(stamps[0].date(), dtime(9, 30), tzinfo=stamps[0].tzinfo)
        range_end = open_t + timedelta(minutes=c.range_minutes)
        last_entry = datetime.combine(open_t.date(), dtime(*map(int, c.last_entry.split(":"))), tzinfo=open_t.tzinfo)
        flat_at = datetime.combine(open_t.date(), dtime(*map(int, c.flat_at.split(":"))), tzinfo=open_t.tzinfo)
        ranges = {}
        for sym, df in day_bars.items():
            first = df[(df.index >= open_t) & (df.index < range_end)]
            if len(first) >= max(1, c.range_minutes // c.bar_minutes):
                ranges[sym] = (float(first["High"].max()), float(first["Low"].min()))
        last_close: dict[str, float] = {}
        for ts in stamps:
            bars = {s: df.loc[ts] for s, df in day_bars.items() if ts in df.index}
            for s, b in bars.items():
                last_close[s] = float(b["Close"])
            if self.s.last_ts and str(ts) <= self.s.last_ts:
                continue
            self.s.last_ts = str(ts)
            # 1. fill orders signalled on the previous bar, at this bar's open
            pend, self.s.pending = self.s.pending, []
            for o in pend:
                if o["sym"] in bars and ts < flat_at:
                    self._open(o["sym"], o["side"], float(bars[o["sym"]]["Open"]), o["stop"], o["target"], ts)
            # 2. stops and targets
            for sym in list(self.s.positions):
                if sym not in bars:
                    continue
                p, b = self.s.positions[sym], bars[sym]
                o, h, lo = float(b["Open"]), float(b["High"]), float(b["Low"])
                if p["side"] == "LONG":
                    if lo <= p["stop"]:
                        self._close(sym, min(p["stop"], o), "stop", ts)
                    elif h >= p["target"]:
                        self._close(sym, max(p["target"], o), "target", ts)
                else:
                    if h >= p["stop"]:
                        self._close(sym, max(p["stop"], o), "stop", ts)
                    elif lo <= p["target"]:
                        self._close(sym, min(p["target"], o), "target", ts)
            # 3. end of day: close everything
            if ts >= flat_at:
                for sym in list(self.s.positions):
                    if sym in bars:
                        self._close(sym, float(bars[sym]["Open"]), "end of day", ts)
                continue
            # 4. daily loss limit
            if self.s.day_start_equity - self.equity(last_close) >= c.daily_loss_usd - 1e-9:
                if not self.s.halted:
                    self.log(f"  {ts:%H:%M} daily loss limit ${c.daily_loss_usd:.0f} reached: no new trades today")
                self.s.halted = True
            # 5. new signals on this bar's close (they fill at the next bar's open)
            bar_end = ts + timedelta(minutes=c.bar_minutes)
            if self.s.halted or bar_end <= range_end or bar_end > last_entry:
                continue
            slots = c.max_trades - self.s.trades_today - len(self.s.pending)
            if slots <= 0:
                continue
            signals = []
            for sym, b in bars.items():
                if sym in self.s.positions or sym in self.s.traded_today or sym not in ranges:
                    continue
                close = float(b["Close"])
                if close < c.min_price:
                    continue
                hi, lo = ranges[sym]
                df = day_bars[sym]
                before = df[(df.index >= open_t) & (df.index < ts)]
                if before.empty:
                    continue
                prev_close = float(before["Close"].iloc[-1])
                avg_vol = float(before["Volume"].mean()) or 0.0
                vol_ratio = float(b["Volume"]) / avg_vol if avg_vol > 0 else 0.0
                if vol_ratio < c.min_volume_ratio:
                    continue
                if close > hi >= prev_close:
                    side, stop = "LONG", lo
                elif c.allow_short and close < lo <= prev_close:
                    side, stop = "SHORT", hi
                else:
                    continue
                risk = abs(close - stop)
                if not (c.min_stop_pct <= risk / close * 100 <= c.max_stop_pct):
                    continue
                target = close + c.target_r * risk if side == "LONG" else close - c.target_r * risk
                signals.append((vol_ratio, sym, side, stop, target))
            for _, sym, side, stop, target in sorted(signals, reverse=True)[:slots]:
                self.s.pending.append({"sym": sym, "side": side, "stop": stop, "target": target, "signal_ts": str(ts)})
        if complete and not (self.s.days and self.s.days[-1]["day"] == day):
            for sym in list(self.s.positions):   # no bar at 15:55 (half day, missing data): close at the last price
                self._close(sym, last_close.get(sym, self.s.positions[sym]["entry"]), "end of day", stamps[-1])
            self.s.pending = []
            eq = self.equity(last_close)
            self.s.days.append({"day": day, "equity": round(eq, 2), "pnl": round(eq - self.s.day_start_equity, 2)})

    def _new_day(self, day: str) -> None:
        self.s.day, self.s.trades_today, self.s.halted = day, 0, False
        self.s.traded_today, self.s.pending = [], []
        self.s.day_start_equity = self.equity({})


# ---- data ------------------------------------------------------------------
def split_days(frames: dict[str, pd.DataFrame]) -> list[dict[str, pd.DataFrame]]:
    """{sym: all bars} -> [{sym: one day's regular-hours bars}, ...], oldest first."""
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for sym, df in frames.items():
        if df.empty:
            continue
        df = df.tz_convert(NY) if df.index.tz is not None else df.tz_localize(NY)
        mins = df.index.hour * 60 + df.index.minute
        df = df[(mins >= 9 * 60 + 30) & (mins < 16 * 60)].dropna(subset=["Open", "High", "Low", "Close"])
        for d, g in df.groupby(df.index.date):
            out.setdefault(str(d), {})[sym] = g
    return [out[d] for d in sorted(out)]


def load_intraday(symbols: list[str], days: int = 59, interval: str = "5m") -> dict[str, pd.DataFrame]:
    """5-minute bars from Yahoo. Yahoo keeps only the last ~60 days of 5-minute data."""
    import yfinance as yf

    raw = yf.download(symbols, period=f"{days}d", interval=interval, group_by="ticker", auto_adjust=False,
                      prepost=False, threads=True, progress=False)
    frames = {}
    for sym in symbols:
        try:
            df = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        if not df.empty:
            frames[sym] = df
    return frames


def synthetic_intraday(symbols: list[str], days: int = 20, seed: int = 7) -> dict[str, pd.DataFrame]:
    """Fake 5-minute bars, for tests only."""
    import numpy as np

    rng = np.random.default_rng(seed)
    idx = []
    d = pd.Timestamp("2026-11-02", tz=NY)
    while len({t.date() for t in idx}) < days:
        if d.weekday() < 5:
            idx += list(pd.date_range(d + pd.Timedelta(hours=9, minutes=30), periods=78, freq="5min"))
        d += pd.Timedelta(days=1)
    frames = {}
    for i, sym in enumerate(symbols):
        px = 50 + 20 * i
        rows = []
        for _ in idx:
            o = px
            c = o * (1 + rng.normal(0, 0.004))
            rows.append((o, max(o, c) * (1 + abs(rng.normal(0, 0.001))), min(o, c) * (1 - abs(rng.normal(0, 0.001))),
                         c, float(rng.integers(5_000, 50_000))))
            px = c
        frames[sym] = pd.DataFrame(rows, index=pd.DatetimeIndex(idx), columns=["Open", "High", "Low", "Close", "Volume"])
    return frames


# ---- results ---------------------------------------------------------------
def summarize(trader: DayTrader, window: int = 10, target_usd: float = 200.0) -> str:
    s, c = trader.s, trader.cfg
    pnl = [t["pnl"] for t in s.trades]
    wins, losses = [x for x in pnl if x > 0], [x for x in pnl if x <= 0]
    eq = [c.budget] + [d["equity"] for d in s.days]
    day_pnl = [d["pnl"] for d in s.days]
    windows = [eq[i + window] - eq[i] for i in range(len(eq) - window)]
    peak, mdd = eq[0], 0.0
    for e in eq:
        peak, mdd = max(peak, e), max(mdd, 1 - e / peak)
    lines = [
        f"Days {len(s.days)}   final equity ${eq[-1]:,.2f}   ({eq[-1] / c.budget - 1:+.2%}, ${eq[-1] - c.budget:+,.2f})",
        f"Trades {len(pnl)}   win rate {len(wins) / max(1, len(pnl)):.0%}   "
        f"avg win ${sum(wins) / max(1, len(wins)):,.2f}   avg loss ${sum(losses) / max(1, len(losses)):,.2f}",
        f"Longs {sum(1 for t in s.trades if t['side'] == 'LONG')}   shorts {sum(1 for t in s.trades if t['side'] == 'SHORT')}"
        f"   exits: stop {sum(1 for t in s.trades if t['exit_reason'] == 'stop')}, "
        f"target {sum(1 for t in s.trades if t['exit_reason'] == 'target')}, "
        f"end of day {sum(1 for t in s.trades if t['exit_reason'] == 'end of day')}",
        f"Fees ${sum(t['fees'] for t in s.trades):,.2f}   worst day ${min(day_pnl, default=0):+,.2f}   "
        f"best day ${max(day_pnl, default=0):+,.2f}   max drawdown {mdd:.2%}",
    ]
    if windows:
        srt = sorted(windows)
        lines.append(f"Every {window}-day window ({len(windows)}): best ${max(windows):+,.2f}   worst ${min(windows):+,.2f}"
                     f"   median ${srt[len(srt) // 2]:+,.2f}   reached +${target_usd:,.0f}: "
                     f"{sum(1 for w in windows if w >= target_usd)} of {len(windows)}")
    else:
        lines.append(f"Fewer than {window} days: no two-week windows yet.")
    return "\n".join(lines)


def backtest(cfg: DTConfig, frames: dict[str, pd.DataFrame], log=None) -> DayTrader:
    t = DayTrader(cfg, log=log or (lambda *a, **k: None))
    for day in split_days(frames):
        t.run_day(day, complete=True)
    return t


# ---- live demo account -----------------------------------------------------
def load_state(path: Path, cfg: DTConfig) -> DTState:
    if path.exists():
        return DTState(**json.loads(path.read_text(encoding="utf-8")))
    return DTState(cash=cfg.budget)


def save_state(path: Path, state: DTState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(state), indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def live_step(cfg: DTConfig, symbols: list[str], state_path: Path, now: datetime | None = None, log=print) -> DayTrader:
    """One live check: fetch today's 5-minute bars, feed the finished ones, save the account."""
    now = now or datetime.now(tz=pd.Timestamp.now(tz=NY).tzinfo)
    trader = DayTrader(cfg, load_state(state_path, cfg), log=log)
    frames = load_intraday(symbols, days=1)
    today = split_days(frames)
    if today:
        day = today[-1]
        cutoff = pd.Timestamp(now).tz_convert(NY) - pd.Timedelta(minutes=cfg.bar_minutes)
        day = {s: df[df.index <= cutoff] for s, df in day.items()}   # only bars that have finished
        t = pd.Timestamp(now).tz_convert(NY)
        fh, fm = map(int, cfg.flat_at.split(":"))
        # The cloud checks only once an hour (last at about 15:45), so from 20 minutes before flat_at
        # on, a check closes everything at the last price and ends the day.
        done = t.hour * 60 + t.minute >= fh * 60 + fm - 20
        trader.run_day(day, complete=done)
    save_state(state_path, trader.s)
    return trader
