"""Simulator, brain parsing and a full day end to end (offline, synthetic prices)."""
import json
from types import SimpleNamespace

import pytest

from trader.bot import run_day
from trader.brain import BrainReply, ClaudeBrain, Decision, RulesBrain
from trader.brokers.base import Order
from trader.brokers.sim import SimBroker
from trader.config import Config
from trader.data import load_synthetic
from trader.journal import Journal

SYMS = ["SPY", "QQQ", "IWM", "AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


@pytest.fixture
def md():
    m = load_synthetic(SYMS)
    m.as_of = m.frames["SPY"].index[-1].date()
    return m


def test_sim_buy_sell_roundtrip(md):
    b = SimBroker(md, ":memory:", 10_000, slippage_pct=0)
    px = md.price_now("AAA")
    b.place_order(Order("AAA", "BUY", 10, stop_price=px * 0.9))
    assert b.get_positions()["AAA"].qty == 10
    f = b.place_order(Order("AAA", "SELL", 10))
    assert f.realized_pnl == pytest.approx(-2.0)  # two $1 minimum commissions
    assert b.cash == pytest.approx(10_000 - 2.0)


def test_sim_refuses_margin_and_shorts(md):
    b = SimBroker(md, ":memory:", 1_000)
    with pytest.raises(ValueError, match="insufficient"):
        b.place_order(Order("AAA", "BUY", 10_000))
    with pytest.raises(ValueError, match="no shorting"):
        b.place_order(Order("AAA", "SELL", 1))


def test_stop_loss_fires_on_the_daily_low(md):
    days = md.frames["AAA"].index
    md.as_of = days[-10].date()
    b = SimBroker(md, ":memory:", 10_000)
    px = md.price_now("AAA")
    b.place_order(Order("AAA", "BUY", 5, stop_price=px * 1.5))  # stop absurdly high -> must trigger
    md.as_of = days[-9].date()
    fills = b.process_stops()
    assert fills and fills[0].kind == "stop" and "AAA" not in b.get_positions()


def _fake_client(text, stop_reason="end_turn"):
    resp = SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    calls = []
    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(
        create=lambda **kw: calls.append(kw) or resp))), calls


def test_claude_brain_parses_strict_json():
    reply = {"market_view": "ok", "decisions": [
        {"symbol": "AAA", "action": "BUY", "qty": 0, "stop_loss": 95.0, "reason": "r"}]}
    client, calls = _fake_client(json.dumps(reply))
    out = ClaudeBrain(client=client).decide({})
    assert out.decisions[0].action == "BUY"
    assert calls[0]["output_config"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize("text,stop", [("not json", "end_turn"), ('{"market_view": "x"}', "end_turn"),
                                       ('{"market_view":"x","decisions":[{"symbol":"A","action":"YOLO",'
                                        '"qty":1,"stop_loss":0,"reason":""}]}', "end_turn"),
                                       ("", "refusal"), ("{}", "max_tokens")])
def test_claude_brain_returns_none_on_anything_odd(text, stop):
    client, _ = _fake_client(text, stop)
    assert ClaudeBrain(client=client).decide({}) is None


class FixedBrain(RulesBrain):
    name = "fixed"

    def __init__(self, decisions):
        self.decisions = decisions

    def decide(self, snapshot):
        assert {"account", "limits", "candidates", "positions", "market"} <= set(snapshot)
        return BrainReply(market_view="test", decisions=self.decisions)


def _cfg(tmp_path):
    c = Config(data_dir=str(tmp_path), min_dollar_volume=0)
    c.universe_extra = SYMS
    return c


def test_full_day_executes_only_approved(md, tmp_path):
    cfg = _cfg(tmp_path)
    px = md.price_now("AAA")
    brain = FixedBrain([Decision(symbol="AAA", action="BUY", qty=0, stop_loss=round(px * 0.95, 2), reason="good"),
                        Decision(symbol="TSLA", action="BUY", qty=0, stop_loss=1, reason="not allowed")])
    b = SimBroker(md, ":memory:", cfg.budget)
    j = Journal(cfg.data_dir)
    e = run_day(cfg, md, b, brain, j, cfg.universe(), log=lambda *a: None)
    assert [f["symbol"] for f in e["fills"]] == ["AAA"]
    assert e["rejected"][0]["symbol"] == "TSLA"
    rows = j.trade_rows()
    assert {r["executed"].split(" ")[0] for r in rows} == {"yes", "no"}
    assert j.equity_rows()[-1]["date"] == str(md.as_of)


def test_dry_run_changes_nothing(md, tmp_path):
    cfg = _cfg(tmp_path)
    px = md.price_now("AAA")
    brain = FixedBrain([Decision(symbol="AAA", action="BUY", qty=0, stop_loss=round(px * 0.95, 2), reason="r")])
    b = SimBroker(md, ":memory:", cfg.budget)
    run_day(cfg, md, b, brain, Journal(cfg.data_dir), cfg.universe(), dry_run=True, log=lambda *a: None)
    assert b.get_positions() == {} and b.cash == cfg.budget


def test_no_usable_answer_means_no_trades(md, tmp_path):
    cfg = _cfg(tmp_path)
    client, _ = _fake_client("garbage")
    b = SimBroker(md, ":memory:", cfg.budget)
    e = run_day(cfg, md, b, ClaudeBrain(client=client), Journal(cfg.data_dir), cfg.universe(), log=lambda *a: None)
    assert e["status"] == "no decision" and not e["fills"] and b.cash == cfg.budget


def test_backtest_loop_respects_limits(md, tmp_path):
    cfg = _cfg(tmp_path)
    b = SimBroker(md, ":memory:", cfg.budget)
    j = Journal(cfg.data_dir)
    for d in md.frames["SPY"].index[-120:]:
        md.as_of = d.date()
        run_day(cfg, md, b, RulesBrain(), j, cfg.universe(), log=lambda *a: None)
        acct = b.get_account()
        assert acct.cash >= 0
        assert acct.positions_value <= cfg.budget * 1.25  # cap applies at entry; winners may grow afterwards
    by_day = {}
    for r in j.trade_rows():
        if r["executed"] == "yes" and r["action"] in ("BUY", "SELL"):
            by_day[r["date"]] = by_day.get(r["date"], 0) + 1
    assert by_day and max(by_day.values()) <= 2


def test_chat_is_read_only_and_answers(md, tmp_path):
    from trader.chat import chat

    cfg = _cfg(tmp_path)
    cfg.sim_db = str(tmp_path / "sim.db")
    SimBroker(md, cfg.sim_db, cfg.budget).close()
    resp = SimpleNamespace(content=[SimpleNamespace(type="text", text="התיק במזומן")])
    calls = []
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(
        create=lambda **kw: calls.append(kw) or resp)))
    questions = iter(["מה המצב?", "יציאה"])
    out = []
    chat(cfg, client=client, ask=lambda _: next(questions), say=out.append)
    assert "התיק במזומן" in out[-1]
    assert "tools" not in calls[0]  # no way to trade from the chat
    assert '"cash": 10000.0' in calls[0]["system"][1]["text"]
