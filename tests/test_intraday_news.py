"""Tests for checks during the day (market hours, intraday stops) and for news headlines."""
from datetime import datetime
from zoneinfo import ZoneInfo

from trader.brain import RulesBrain
from trader.brokers.base import Order
from trader.brokers.sim import SimBroker
from trader.data import load_synthetic, market_open_now
from trader.news import fetch_headlines, parse_item

NY = ZoneInfo("America/New_York")


# ---- market hours -------------------------------------------------------------

def test_market_open_window():
    mon = datetime(2026, 12, 14, tzinfo=NY)
    assert not market_open_now(now=mon.replace(hour=9, minute=35))[0]    # first 10 minutes skipped
    assert market_open_now(now=mon.replace(hour=9, minute=40))[0]
    assert market_open_now(now=mon.replace(hour=15, minute=59))[0]
    assert not market_open_now(now=mon.replace(hour=16, minute=0))[0]
    assert not market_open_now(now=datetime(2026, 12, 13, 12, 0, tzinfo=NY))[0]  # Sunday


def test_market_open_converts_from_israel_time():
    # 17:00 in Israel on a Monday in December = 10:00 in New York
    il = datetime(2026, 12, 14, 17, 0, tzinfo=ZoneInfo("Asia/Jerusalem"))
    assert market_open_now(now=il)[0]


# ---- intraday stops -----------------------------------------------------------

def _md():
    md = load_synthetic(["SPY", "AAA"])
    return md, md.frames["AAA"].index


def test_intraday_stop_uses_todays_low_for_older_positions():
    md, days = _md()
    md.as_of = days[-2].date()
    b = SimBroker(md, ":memory:", 10_000)
    b.place_order(Order("AAA", "BUY", 5, stop_price=1.0))   # bought yesterday
    b._set_meta("stops_checked_through", str(days[-2].date()))
    md.as_of = days[-1].date()
    md.live = True
    today = md.frames["AAA"].iloc[-1]
    stop = float(today["Low"]) * 1.0001  # today's low dipped just under the stop, price is back above it
    assert float(today["Close"]) > stop
    b.update_stop("AAA", stop)
    fills = b.process_stops()
    assert fills and fills[0].kind == "stop"
    assert fills[0].price <= stop


def test_position_bought_today_ignores_the_low_from_before_the_buy():
    md, days = _md()
    md.as_of = days[-1].date()
    b = SimBroker(md, ":memory:", 10_000)
    today = md.frames["AAA"].iloc[-1]
    stop = float(today["Low"]) * 1.0001
    assert float(today["Close"]) > stop
    b.place_order(Order("AAA", "BUY", 5, stop_price=stop))   # bought today
    md.live = True
    assert b.process_stops() == []  # only the current price counts on the entry day
    assert "AAA" in b.get_positions()


# ---- rules brain skips stocks it can't afford to risk -----------------------------

def test_rules_brain_skips_candidates_whose_stop_risks_too_much():
    snap = {"limits": {"trades_left_today": 2, "risk_per_trade_usd": 20.0, "risk_room_for_new_buys_usd": 30.0},
            "positions": {},
            "candidates": {"BIG": {"screen": "momentum", "price": 500.0, "atr14": 15.0},   # 1 share risks $30
                           "OK": {"screen": "momentum", "price": 50.0, "atr14": 2.0}}}     # 1 share risks $4
    reply = RulesBrain().decide(snap)
    assert [d.symbol for d in reply.decisions] == ["OK"]


# ---- news ---------------------------------------------------------------------

NOW = 1_800_000_000.0


def test_parse_both_yfinance_formats():
    old = {"title": " Nvidia  CEO\nsteps down ", "publisher": "Reuters", "providerPublishTime": NOW - 7200}
    new = {"content": {"title": "Chipmaker shares jump", "pubDate": "2027-01-15T06:00:00Z",
                       "provider": {"displayName": "Yahoo Finance"}}}
    a = parse_item(old, now=NOW)
    assert a == {"title": "Nvidia CEO steps down", "publisher": "Reuters", "age_hours": 2.0}
    b = parse_item(new, now=NOW)
    assert b["title"] == "Chipmaker shares jump" and b["publisher"] == "Yahoo Finance"
    assert parse_item({"title": ""}) is None


def test_fetch_headlines_keeps_recent_newest_first_and_skips_errors():
    def get_news(sym):
        if sym == "BAD":
            raise RuntimeError("network")
        return [{"title": "old news", "providerPublishTime": NOW - 10 * 86400},
                {"title": "yesterday", "providerPublishTime": NOW - 86400},
                {"title": "this morning", "providerPublishTime": NOW - 3600},
                {"title": "x" * 500, "providerPublishTime": NOW - 7200}]
    out = fetch_headlines(["AAA", "BAD"], per_symbol=3, get_news=get_news, now=NOW)
    assert "BAD" not in out
    titles = [i["title"] for i in out["AAA"]]
    assert titles[0] == "this morning" and "old news" not in titles
    assert all(len(t) <= 200 for t in titles)


# ---- config: $50 per trade, the two-week paper test ------------------------------------

def test_config_risk_and_paper_window():
    from trader.cli import in_paper_window
    from trader.config import load_config

    cfg = load_config("config.yaml")
    assert cfg.limits.risk_per_trade_pct / 100 * cfg.budget == 50.0   # $50 per trade on $1,000
    assert cfg.limits.max_daily_loss_pct / 100 * cfg.budget == 100.0  # $100 a day, from the original budget
    assert cfg.limits.max_trades_per_day == 2
    assert cfg.limits.max_position_pct == 100.0                        # a trade may use the whole budget, no more
    assert cfg.paper_start == "2026-12-14" and cfg.paper_end == "2026-12-28"
    assert not in_paper_window(cfg, "2026-12-11")[0]
    assert in_paper_window(cfg, "2026-12-14")[0] and in_paper_window(cfg, "2026-12-28")[0]
    assert not in_paper_window(cfg, "2026-12-29")[0]


def test_two_week_windows():
    from trader.cli import window_returns, window_summary

    eq = [1000.0] + [1000.0 + 10 * i for i in range(1, 21)]   # +$10 a day for 20 days
    r = window_returns(eq, 10)
    assert len(r) == 11 and abs(r[0] - 0.10) < 1e-9
    text = window_summary(eq, 1000.0)
    assert "11 windows" in text and "0 of 11" in text           # +10% to +9% per window: never +20%
    assert "fewer than" in window_summary([1000.0] * 5, 1000.0)
