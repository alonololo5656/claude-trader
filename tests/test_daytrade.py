"""Day-trading mode: opening-range breakout, same-day exits, the $ limits, shorts in the simulator."""
import pandas as pd

from trader.daytrade import DTConfig, DayTrader, backtest, split_days, synthetic_intraday

NY = "America/New_York"


def day(prices, vols=None, date="2026-12-14"):
    """5-minute bars from a list of (open, high, low, close), starting 09:30."""
    idx = pd.date_range(pd.Timestamp(f"{date} 09:30", tz=NY), periods=len(prices), freq="5min")
    vols = vols or [10_000] * len(prices)
    return pd.DataFrame([(*p, v) for p, v in zip(prices, vols)], index=idx,
                        columns=["Open", "High", "Low", "Close", "Volume"])


def flat(px, n):
    return [(px, px + 0.1, px - 0.1, px)] * n


def run(df, **kw):
    t = DayTrader(DTConfig(**kw), log=lambda *a: None)
    t.run_day({"AAA": df})
    return t


# range 09:30-09:45: high 101, low 99. 09:45 bar breaks out with 3x volume -> long at the 09:50 open.
OPEN_RANGE = [(100, 101, 99, 100), (100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100)]


def test_long_breakout_hits_target_and_is_sized_by_the_50_dollar_rule():
    bars = OPEN_RANGE + [(100, 101.6, 100, 101.5), (101.5, 102, 101.4, 101.8)] + flat(101.8, 3) + [(102, 107, 102, 106)]
    vols = [10_000] * 3 + [30_000] + [10_000] * 5
    t = run(day(bars + flat(106, 3), vols + [10_000] * 3))
    tr = t.s.trades[0]
    assert tr["side"] == "LONG" and tr["exit_reason"] == "target"
    risk = (tr["entry"] - 99) * tr["qty"]
    assert risk <= 50 + 1e-6 and tr["qty"] * tr["entry"] <= 1000   # $50 risk, never more than the budget
    assert tr["pnl"] > 0 and not t.s.positions


def test_short_breakdown_and_long_only_switch():
    bars = OPEN_RANGE + [(100, 100, 98.4, 98.5)] + flat(98.5, 2) + [(98, 98, 93, 94)] + flat(94, 3)
    vols = [10_000] * 3 + [30_000] + [10_000] * 6
    t = run(day(bars, vols))
    assert t.s.trades[0]["side"] == "SHORT" and t.s.trades[0]["exit_reason"] == "target"
    assert t.s.trades[0]["pnl"] > 0
    assert run(day(bars, vols), allow_short=False).s.trades == []


def test_stop_counts_first_when_a_bar_touches_both():
    bars = OPEN_RANGE + [(100, 101.6, 100, 101.5), (101.5, 120, 90, 101)] + flat(101, 3)
    vols = [10_000] * 3 + [30_000] + [10_000] * 4
    t = run(day(bars, vols))
    assert t.s.trades[0]["exit_reason"] == "stop"
    assert t.s.trades[0]["pnl"] >= -50 - 3   # the $50 risk plus fees and slippage


def test_nothing_is_held_overnight():
    bars = OPEN_RANGE + [(100, 101.6, 100, 101.5)] + flat(101.6, 74)   # 78 bars = a full day, no stop or target
    vols = [10_000] * 3 + [30_000] + [10_000] * 74
    t = run(day(bars, vols))
    assert not t.s.positions and t.s.trades[0]["exit_reason"] == "end of day"
    assert t.s.days[-1]["pnl"] == round(t.s.days[-1]["equity"] - 1000, 2)


def test_no_entry_without_volume_or_after_last_entry():
    bars = OPEN_RANGE + [(100, 101.6, 100, 101.5)] + flat(101.5, 4)
    assert run(day(bars)).s.trades == []                    # breakout on normal volume: no trade


def test_daily_loss_room_limits_size():
    bars = OPEN_RANGE + [(100, 101.6, 100, 101.5), (101.5, 101.6, 101.4, 101.5)] + flat(101.5, 3)
    vols = [10_000] * 3 + [30_000] + [10_000] * 4
    t = DayTrader(DTConfig(daily_loss_usd=20), log=lambda *a: None)
    t.run_day({"AAA": day(bars, vols)}, complete=False)
    p = t.s.positions["AAA"]
    assert (p["entry"] - p["stop"]) * p["qty"] <= 20 + 1e-6   # the day's room binds before the $50


def test_live_feed_in_pieces_matches_one_pass():
    frames = synthetic_intraday(["AAA", "BBB", "CCC"], days=3)
    one = backtest(DTConfig(min_volume_ratio=1.0), frames)
    t = DayTrader(DTConfig(min_volume_ratio=1.0), log=lambda *a: None)
    for d in split_days(frames):
        stamps = sorted(next(iter(d.values())).index)
        for k in (20, 50):
            t.run_day({s: df[df.index <= stamps[k]] for s, df in d.items()}, complete=False)
        t.run_day(d, complete=True)
    assert [x["pnl"] for x in t.s.trades] == [x["pnl"] for x in one.s.trades]
    assert t.s.days == one.s.days


def test_two_trades_a_day_at_most():
    frames = synthetic_intraday(list("ABCDEFGH"), days=10, seed=3)
    t = backtest(DTConfig(min_volume_ratio=1.0), frames)
    per_day = {}
    for tr in t.s.trades:
        per_day[tr["day"]] = per_day.get(tr["day"], 0) + 1
    assert per_day and max(per_day.values()) <= 2


def test_plan_brain_runs_each_decision_once(tmp_path):
    import json
    from trader.brain import PlanBrain
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"date": "2026-12-15", "market_view": "x",
        "decisions": [{"symbol": "TLT", "action": "BUY", "qty": 1, "stop_loss": 80, "reason": "r"}]}))
    b = PlanBrain(str(plan))
    assert [d.symbol for d in b.decide({"date": "2026-12-15"}).decisions] == ["TLT"]
    assert b.decide({"date": "2026-12-15"}).decisions == []
    assert b.decide({"date": "2026-12-16"}).decisions == []
    assert PlanBrain(str(tmp_path / "none.json")).decide({"date": "2026-12-15"}).decisions == []


def test_newsgap_brain_buys_good_news_once_and_sells_after_20_days(tmp_path):
    from datetime import date
    from trader.brain import NewsGapBrain
    from trader.data import MarketData
    idx = pd.bdate_range("2026-10-01", periods=70)
    def frame(gap_day=None):
        rows = []
        for i, _ in enumerate(idx):
            o = c = 100.0 + (8 if gap_day is not None and i >= gap_day else 0)
            v = 1_000_000 * (4 if i == gap_day else 1)
            rows.append({"Open": o, "High": c + 1, "Low": o - 1, "Close": c + 0.5, "Volume": v})
        return pd.DataFrame(rows, index=idx)
    md = MarketData({"SPY": frame(), "GAP": frame(gap_day=40), "FLAT": frame()})
    md.as_of = idx[41].date()
    b = NewsGapBrain(); b.md, b.data_dir = md, str(tmp_path)
    snap = {"date": md.as_of, "positions": {}, "limits": {"trades_left_today": 2}}
    r = b.decide(snap)
    assert [(d.symbol, d.action, d.stop_loss) for d in r.decisions] == [("GAP", "BUY", 107.0)]
    assert b.decide(snap).decisions == []          # only on the day's first check
    md.as_of = idx[45].date()
    held = {"GAP": {"opened": str(idx[41].date())}}
    snap2 = {"date": md.as_of, "positions": held, "limits": {"trades_left_today": 2}}
    assert not any(d.action == "SELL" for d in b.decide(snap2).decisions)
    md.as_of = idx[61].date()
    (tmp_path / "news_done.json").unlink()
    snap3 = {"date": md.as_of, "positions": held, "limits": {"trades_left_today": 2}}
    assert [d.action for d in b.decide(snap3).decisions] == ["SELL"]


def test_newsgap_skips_stocks_on_todays_veto_list(tmp_path):
    import json
    from trader.brain import NewsGapBrain
    from trader.data import MarketData
    idx = pd.bdate_range("2026-10-01", periods=50)
    def frame(gap_day=None):
        rows = []
        for i, _ in enumerate(idx):
            o = c = 100.0 + (8 if gap_day is not None and i >= gap_day else 0)
            v = 1_000_000 * (4 if i == gap_day else 1)
            rows.append({"Open": o, "High": c + 1, "Low": o - 1, "Close": c + 0.5, "Volume": v})
        return pd.DataFrame(rows, index=idx)
    md = MarketData({"SPY": frame(), "GAP": frame(gap_day=40), "GAP2": frame(gap_day=40)})
    md.as_of = idx[41].date()
    b = NewsGapBrain(); b.md, b.data_dir = md, str(tmp_path)
    snap = {"date": md.as_of, "positions": {}, "limits": {"trades_left_today": 2}}
    (tmp_path / "veto.json").write_text(json.dumps({"date": "2020-01-01", "skip": ["GAP"]}))
    assert {d.symbol for d in b.decide(snap).decisions} == {"GAP", "GAP2"}   # an old list is ignored
    (tmp_path / "news_done.json").unlink()
    (tmp_path / "veto.json").write_text(json.dumps({"date": str(md.as_of), "skip": ["gap"], "why": {"GAP": "buyout offer"}}))
    assert [d.symbol for d in b.decide(snap).decisions] == ["GAP2"]
