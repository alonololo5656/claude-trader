"""news_research.py - does trading on news help, on real past prices?

Big news (an earnings report, a deal, an upgrade) shows up in prices as a gap at the open on heavy
volume. This tests that footprint on the S&P 500, on daily prices:
  1. Event study: after a news day, how did the stock do over the next 1, 5 and 20 days,
     compared with the S&P 500 (SPY) over the same days, before and after costs?
       good-news gap: opens >= +GAP% above yesterday's close, volume >= VOLx its 20-day average
       bad-news gap:  opens <= -GAP%, same volume rule
     Where Yahoo lists the company's earnings dates, events are also split: earnings vs other news.
  2. A $1,000 demo account that buys the good-news gaps (at the next day's open, at most 2 a day,
     $50 risk each, stop at the news day's low, out after HOLD days), with fees and slippage.
Simulator only, nothing is traded. Run: python scripts/news_research.py [--synthetic]
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trader.cli import load_market  # noqa: E402
from trader.config import load_config  # noqa: E402

GAP, VOL, HOLD = 3.0, 2.5, 20
COST_RT = 0.5   # % round trip: 0.05% slippage each way + $1 fee each way on a ~$500 position


def earnings_dates(symbols):
    """Past earnings dates from Yahoo, where it has them. Missing = unknown, not 'no earnings'."""
    try:
        import yfinance as yf
    except ImportError:
        return {}

    def one(sym):
        try:
            df = yf.Ticker(sym).get_earnings_dates(limit=16)
            return sym, {pd.Timestamp(t).tz_localize(None).normalize() for t in df.index}
        except Exception:
            return sym, None

    with ThreadPoolExecutor(8) as ex:
        return {s: d for s, d in ex.map(one, symbols) if d}


def events(frames, start, ed):
    spy = frames["SPY"]["Close"]
    rows = []
    for sym, df in frames.items():
        if sym in ("SPY", "TLT") or len(df) < 60:
            continue
        o, c, v = df["Open"], df["Close"], df["Volume"]
        prev = c.shift()
        gap = (o / prev - 1) * 100
        vr = v / v.rolling(20).mean().shift()
        for i in range(21, len(df) - 1):
            t = df.index[i]
            if t.date() < start or abs(gap.iloc[i]) < GAP or vr.iloc[i] < VOL or c.iloc[i] < 5:
                continue
            entry = o.iloc[i + 1]                       # decided after the news day's close
            r = {"sym": sym, "day": t.date(), "gap": gap.iloc[i], "vr": vr.iloc[i],
                 "side": "good" if gap.iloc[i] > 0 else "bad"}
            for h in (1, 5, HOLD):
                j = i + h
                if j < len(df):
                    t0, t1 = df.index[i + 1], df.index[j]
                    s0, s1 = spy.asof(t0 - pd.Timedelta(days=1)), spy.asof(t1)
                    r[f"r{h}"] = (c.iloc[j] / entry - 1) * 100
                    r[f"x{h}"] = r[f"r{h}"] - (s1 / s0 - 1) * 100
            known = ed.get(sym)
            r["kind"] = "unknown" if known is None else (
                "earnings" if any(abs((t.normalize() - d).days) <= 1 for d in known) else "other news")
            rows.append(r)
    return pd.DataFrame(rows)


def study(ev):
    out = ["", f"=== Event study: gap >= {GAP}% at the open, volume >= {VOL}x, entry next day's open ===",
           f"{'group':28} {'events':>6} | {'1 day':>14} | {'5 days':>14} | {f'{HOLD} days':>14} | {f'{HOLD}d after costs':>15}",
           f"{'':28} {'':>6} | {'avg  vs SPY':>14} | {'avg  vs SPY':>14} | {'avg  vs SPY':>14} | {'avg   up%':>15}"]
    groups = [("good-news gap", ev["side"] == "good"), ("bad-news gap", ev["side"] == "bad")]
    for kind in ("earnings", "other news"):
        groups += [(f"good-news gap, {kind}", (ev["side"] == "good") & (ev["kind"] == kind)),
                   (f"bad-news gap, {kind}", (ev["side"] == "bad") & (ev["kind"] == kind))]
    for name, m in groups:
        g = ev[m].dropna(subset=[f"r{HOLD}"])
        if len(g) < 5:
            continue
        cells = []
        for h in (1, 5, HOLD):
            cells.append(f"{g[f'r{h}'].mean():+6.2f}% {g[f'x{h}'].mean():+6.2f}%")
        net = g[f"r{HOLD}"] - COST_RT
        out.append(f"{name:28} {len(g):>6} | " + " | ".join(cells) +
                   f" | {net.mean():+6.2f}% {(net > 0).mean():>6.0%}")
    return "\n".join(out)


def account(frames, ev, budget=1000.0, risk=50.0, per_day=2, fee=1.0, slip=0.05):
    """Buy good-news gaps; returns (final, max drawdown, trades, win rate, fees)."""
    good = ev[ev["side"] == "good"].sort_values(["day", "vr"], ascending=[True, False])
    by_day = {d: g for d, g in good.groupby("day")}
    days = sorted(frames["SPY"].index)
    cash, pos, curve, closed, fees = budget, {}, [], [], 0.0
    pending = []
    for k, t in enumerate(days):
        d = t.date()
        # 1. buy yesterday's signals at today's open
        for r in pending:
            df = frames[r["sym"]]
            if t not in df.index or r["sym"] in pos:
                continue
            px = df.at[t, "Open"] * (1 + slip / 100)
            i = df.index.get_loc(t)
            stop = df["Low"].iloc[i - 1]
            rps = px - stop
            if rps <= 0:
                continue
            exposure = sum(p["qty"] * p["entry"] for p in pos.values())
            qty = int(min(risk / rps, (budget - exposure) / px, (cash - fee) / px))
            if qty < 1:
                continue
            cash -= qty * px + fee
            fees += fee
            pos[r["sym"]] = {"qty": qty, "entry": px, "stop": stop, "left": HOLD}
        pending = []
        # 2. stops and time exits
        for sym in list(pos):
            df, p = frames[sym], pos[sym]
            if t not in df.index:
                continue
            bar = df.loc[t]
            p["left"] -= 1
            out_px = None
            if bar["Low"] <= p["stop"]:
                out_px = min(bar["Open"], p["stop"]) * (1 - slip / 100)
            elif p["left"] <= 0:
                out_px = bar["Close"] * (1 - slip / 100)
            if out_px is not None:
                cash += p["qty"] * out_px - fee
                fees += fee
                closed.append(p["qty"] * (out_px - p["entry"]) - 2 * fee)
                del pos[sym]
        # 3. today's news gaps -> tomorrow's buys
        if d in by_day:
            pending = by_day[d].head(per_day).to_dict("records")
        eq = cash + sum(p["qty"] * frames[s]["Close"].asof(t) for s, p in pos.items())
        curve.append(eq)
    peak, mdd = budget, 0.0
    for e in curve:
        peak, mdd = max(peak, e), max(mdd, 1 - e / peak)
    return curve[-1], mdd, len(closed), sum(1 for x in closed if x > 0) / max(1, len(closed)), fees


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    symbols = sorted(set(cfg.universe()) | {"SPY"})
    md = load_market(cfg, symbols, args, years=4, cached=True)
    frames = {s: df for s, df in md.frames.items() if not df.empty}
    ed = {} if args.synthetic else earnings_dates([s for s in frames if s != "SPY"])
    print(f"earnings dates found for {len(ed)} of {len(frames) - 1} stocks")
    end = date.today()
    for months in (12, 24):
        start = end - timedelta(days=int(months * 30.5))
        cut = {s: df[df.index >= pd.Timestamp(start) - pd.Timedelta(days=60)] for s, df in frames.items()}
        ev = events(cut, start, ed)
        print(f"\n##### last {months} months ({start} .. {end})")
        if ev.empty:
            print("no events")
            continue
        print(study(ev))
        spy = cut["SPY"]["Close"]
        spy_ret = spy.iloc[-1] / spy.asof(pd.Timestamp(start)) - 1
        acct = {s: df[df.index >= pd.Timestamp(start)] for s, df in cut.items()}
        final, mdd, n, win, fees = account(acct, ev)
        print(f"\n$1,000 account buying good-news gaps: final ${final:,.2f} ({final / 1000 - 1:+.2%}), "
              f"max drawdown {mdd:.1%}, trades {n}, win {win:.0%}, fees ${fees:,.2f}   |   SPY {spy_ret:+.2%}")


if __name__ == "__main__":
    main()
