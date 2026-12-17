"""rules_variants.py - which version of the rules bot's entry rules made the most money?

Same $1,000 budget, same $ limits (50$ a trade, 100$ a day, no margin), fees and slippage.
Only the rules for picking and placing a buy change. Simulator only, nothing is traded.
Run: python scripts/rules_variants.py [--synthetic]
"""
from __future__ import annotations

import argparse
import copy
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trader.bot import run_day  # noqa: E402
from trader.brain import RulesBrain  # noqa: E402
from trader.brokers.sim import SimBroker  # noqa: E402
from trader.cli import load_market  # noqa: E402
from trader.config import load_config  # noqa: E402
from trader.journal import Journal  # noqa: E402

VARIANTS = [
    # name, brain settings, limit overrides
    ("A today's rules", dict(), {}),
    ("B skip what won't fit", dict(fit_check=True), {}),
    ("C B + widen tight stops", dict(fit_check=True, widen_tight=True), {}),
    ("D C + 3xATR stop", dict(fit_check=True, widen_tight=True, stop_atr=3.0), {}),
    ("E C + 1.5xATR stop", dict(fit_check=True, widen_tight=True, stop_atr=1.5), {}),
    ("F C + max 50% per stock", dict(fit_check=True, widen_tight=True), dict(max_position_pct=50.0)),
    ("G C + max 34% per stock", dict(fit_check=True, widen_tight=True), dict(max_position_pct=34.0)),
]


def run(cfg, md, days, settings, over, label):
    c = copy.deepcopy(cfg)
    for k, v in over.items():
        setattr(c.limits, k, v)
    broker = SimBroker(md, ":memory:", c.budget, c.commission_per_share, c.min_commission, c.slippage_pct)
    brain = RulesBrain(**settings)
    journal = Journal(str(Path("/tmp") / f"variants_{label}"))
    curve, rejected = [c.budget], 0
    for d in days:
        md.as_of = d
        res = run_day(c, md, broker, brain, journal, c.universe(), log=lambda *a, **k: None)
        if isinstance(res, dict):
            rejected += len(res.get("rejected", []))
        curve.append(broker.get_account().equity)
    peak, mdd = curve[0], 0.0
    for e in curve:
        peak, mdd = max(peak, e), max(mdd, 1 - e / peak)
    fills = broker.fills()
    closed = [f for f in fills if f["realized_pnl"] is not None]
    wins = sum(1 for f in closed if f["realized_pnl"] > 0)
    return curve[-1], mdd, len(closed), wins, sum(f["commission"] for f in fills), rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    symbols = sorted(set(cfg.universe()) | {"SPY", "QQQ", "IWM"})
    md = load_market(cfg, symbols, args, years=4, cached=True)
    md.live = False
    end = date.today()
    rows = []
    for months, label in ((6, "6m"), (12, "12m"), (24, "24m")):
        days = md.trading_days(end - timedelta(days=int(months * 30.5)), end)
        if len(days) < 20:
            continue
        spy0, spy1 = md.close_on("SPY", days[0]), md.close_on("SPY", days[-1])
        rows.append((f"SPY hold ({label})", 1000 * spy1 / spy0, None, None, None, None, None))
        for name, settings, over in VARIANTS:
            r = run(cfg, copy.copy(md), days, settings, over, f"{label}_{name[0]}")
            rows.append((f"{name} ({label})",) + r)
            print(f"done {name} {label}", flush=True)
    print("\n=== Rules variants: $1,000, same $ limits, fees and slippage ===")
    print(f"{'version':34} {'final':>10} {'return':>8} {'max dd':>7} {'trades':>6} {'wins':>5} {'fees':>7} {'rejected':>8}")
    for n, final, mdd, tr, wins, fees, rej in rows:
        if mdd is None:
            print(f"{n:34} ${final:>9,.2f} {final / 1000 - 1:>+8.2%}")
        else:
            print(f"{n:34} ${final:>9,.2f} {final / 1000 - 1:>+8.2%} {mdd:>7.1%} {tr:>6} {wins:>5} ${fees:>6,.2f} {rej:>8}")


if __name__ == "__main__":
    main()
