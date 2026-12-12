"""Tests for risk.py: every hard rule gets at least one test."""
import pytest

from trader.brain import Decision
from trader.brokers.base import Position
from trader.config import Limits
from trader.risk import RiskContext, daily_loss_hit, validate


def D(symbol, action, qty=0, stop=0.0, reason="t"):
    return Decision(symbol=symbol, action=action, qty=qty, stop_loss=stop, reason=reason)


def ctx(**kw):
    base = dict(budget=10_000, equity=10_000, cash=10_000, positions={},
                prices={"AAA": 100.0, "BBB": 50.0, "CCC": 20.0, "DDD": 10.0},
                whitelist={"AAA", "BBB", "CCC", "DDD"}, limits=Limits(), slippage_pct=0.0)
    base.update(kw)
    return RiskContext(**base)


def held(sym, qty, cost, stop=None):
    return Position(sym, qty, cost, stop, "2026-01-02")


# ---- 2% risk per trade --------------------------------------------------------

def test_two_percent_rule_sizes_the_position():
    # $10k account, 2% = $200 risk. Entry 100, stop 95 -> $5/share -> 40 shares = $4,000 > 20% cap ($2,000).
    # So the 20% position cap binds: 20 shares.
    v = validate([D("AAA", "BUY", stop=95)], ctx())
    (a,) = v.approved
    assert a.order.qty == 20
    # Wide stop: entry 100, stop 85 -> $15/share -> 13 shares (risk $195) < 20 -> the 2% rule binds.
    v = validate([D("AAA", "BUY", stop=85)], ctx())
    assert v.approved[0].order.qty == 13
    assert v.approved[0].risk_usd <= 200


def test_qty_above_the_maximum_is_rejected_not_trimmed():
    v = validate([D("AAA", "BUY", qty=50, stop=95)], ctx())
    assert not v.approved and "allowed 20" in v.rejected[0][1]


def test_explicit_qty_within_limits_is_kept():
    v = validate([D("AAA", "BUY", qty=5, stop=95)], ctx())
    assert v.approved[0].order.qty == 5


def test_risk_uses_the_smaller_of_equity_and_budget():
    # The account grew to $20k: 2% is still taken from the $10k budget.
    v = validate([D("AAA", "BUY", stop=85)], ctx(equity=20_000, cash=20_000))
    assert v.approved[0].risk_usd <= 200
    # Down to $5k: 2% of $5k = $100.
    v = validate([D("AAA", "BUY", stop=85)], ctx(equity=5_000, cash=5_000))
    assert v.approved[0].risk_usd <= 100


# ---- stop-loss requirements ------------------------------------------------------

@pytest.mark.parametrize("stop,why", [(0, "needs a stop"), (100, "needs a stop"), (101, "needs a stop"),
                                      (99.5, "distance"), (80, "distance")])
def test_buy_stop_must_be_valid(stop, why):
    v = validate([D("AAA", "BUY", stop=stop)], ctx())
    assert not v.approved and why in v.rejected[0][1]


# ---- exposure, cash, position cap ------------------------------------------------

def test_exposure_never_exceeds_budget_even_with_extra_cash():
    # $9,500 already in stocks and $5,000 of profit in cash: only $500 of room is left.
    pos = {"BBB": held("BBB", 190, 40.0)}  # 190 * 50 = 9,500
    v = validate([D("DDD", "BUY", stop=9.5)], ctx(positions=pos, cash=5_000, equity=14_500))
    q = v.approved[0].order.qty
    assert q * 10 <= 500


def test_no_margin_cash_limits_the_buy():
    v = validate([D("AAA", "BUY", stop=95)], ctx(cash=700))
    assert v.approved[0].order.qty * 100 <= 700


def test_not_even_one_share_is_rejected():
    v = validate([D("AAA", "BUY", stop=95)], ctx(cash=50))
    assert not v.approved and "not even 1 share" in v.rejected[0][1]


def test_two_buys_share_the_cash():
    v = validate([D("AAA", "BUY", stop=95), D("BBB", "BUY", stop=47)], ctx(cash=2_500))
    spent = sum(a.order.qty * ctx().prices[a.order.symbol] for a in v.approved)
    assert spent <= 2_500


# ---- trades per day --------------------------------------------------------------

def test_max_two_trades_per_day():
    v = validate([D("AAA", "BUY", stop=95), D("BBB", "BUY", stop=47), D("CCC", "BUY", stop=19)], ctx())
    assert len(v.approved) == 2 and "max 2 trades" in v.rejected[0][1]


def test_earlier_trades_today_count():
    v = validate([D("AAA", "BUY", stop=95)], ctx(trades_today=2))
    assert not v.approved


def test_move_stop_and_hold_dont_count_as_trades():
    pos = {"AAA": held("AAA", 10, 90, stop=85)}
    v = validate([D("AAA", "MOVE_STOP", stop=92), D("BBB", "BUY", stop=47), D("CCC", "BUY", stop=19),
                  D("DDD", "HOLD")], ctx(positions=pos))
    assert len(v.approved) == 3 and not v.rejected


# ---- daily loss ------------------------------------------------------------------

def test_daily_loss_halt_blocks_buys_and_sells_but_not_raising_stops():
    pos = {"AAA": held("AAA", 10, 90, stop=85)}
    v = validate([D("BBB", "BUY", stop=47), D("AAA", "SELL")], ctx(positions=pos, daily_loss_halt=True))
    assert not v.approved and len(v.rejected) == 2
    v = validate([D("AAA", "MOVE_STOP", stop=95)], ctx(positions=pos, daily_loss_halt=True))
    assert v.approved


def test_daily_loss_detection():
    assert daily_loss_hit(9_700, 10_000, 3.0)
    assert not daily_loss_hit(9_701, 10_000, 3.0)
    assert not daily_loss_hit(9_000, None, 3.0)


# ---- whitelist, shorting, duplicates ---------------------------------------------

def test_symbol_outside_whitelist_rejected():
    v = validate([D("TSLA", "BUY", stop=1)], ctx())
    assert "whitelist" in v.rejected[0][1]


def test_no_short_selling():
    v = validate([D("AAA", "SELL", qty=5)], ctx())
    assert "no short" in v.rejected[0][1]


def test_cannot_sell_more_than_held():
    pos = {"AAA": held("AAA", 10, 90)}
    assert "invalid" in validate([D("AAA", "SELL", qty=11)], ctx(positions=pos)).rejected[0][1]
    v = validate([D("AAA", "SELL", qty=0)], ctx(positions=pos))
    assert v.approved[0].order.qty == 10  # qty 0 = sell all


def test_no_second_entry_in_held_symbol():
    pos = {"AAA": held("AAA", 10, 90)}
    assert "already holding" in validate([D("AAA", "BUY", stop=95)], ctx(positions=pos)).rejected[0][1]


def test_duplicate_symbol_rejected():
    v = validate([D("AAA", "BUY", stop=95), D("AAA", "BUY", stop=94)], ctx())
    assert len(v.approved) == 1 and "more than one" in v.rejected[0][1]


def test_sell_frees_cash_for_a_buy_the_same_day():
    pos = {"BBB": held("BBB", 190, 40)}  # $9,500 in BBB, $500 cash
    v = validate([D("AAA", "BUY", stop=95), D("BBB", "SELL")], ctx(positions=pos, cash=500))
    assert [a.order.side for a in v.approved] == ["SELL", "BUY"]
    assert v.approved[1].order.qty == 20


# ---- MOVE_STOP -------------------------------------------------------------------

def test_stop_can_only_go_up_and_stay_below_price():
    pos = {"AAA": held("AAA", 10, 90, stop=90)}
    assert "only go up" in validate([D("AAA", "MOVE_STOP", stop=89)], ctx(positions=pos)).rejected[0][1]
    assert "below the price" in validate([D("AAA", "MOVE_STOP", stop=101)], ctx(positions=pos)).rejected[0][1]
    assert validate([D("AAA", "MOVE_STOP", stop=95)], ctx(positions=pos)).approved[0].new_stop == 95
