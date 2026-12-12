"""chat.py - talk to the bot: ask Claude about the portfolio, its decisions and trades.

READ-ONLY on purpose: the chat cannot place orders or change settings. Trades only
come from the daily cycle, which goes through every rule in risk.py.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .config import Config
from .journal import Journal

CHAT_SYSTEM = """You are the voice of a stock-trading bot, talking with the bot's owner.
Answer in the language the owner writes in (usually Hebrew). Be clear and short, and explain
terms simply when needed.

You get the bot's current state: the simulated account, open positions, the risk rules, the recent
trades, and the daily journal (including the analysis behind each decision). Use it to explain what the
bot did and why, how the portfolio is doing, and what the rules mean.

You cannot place trades, change settings or override rules, and you must not pretend to.
If asked to trade, explain that trades only happen in the daily cycle, under the risk rules, and that
the owner can change settings in config.yaml. If the data does not answer a question, say so.
Never present anything as guaranteed financial advice."""


def _state(cfg: Config) -> dict:
    j = Journal(cfg.data_dir)
    state: dict = {"budget": cfg.budget, "broker": cfg.broker, "limits": vars(cfg.limits)}
    db = Path(cfg.sim_db)
    if cfg.broker == "sim" and db.exists():
        con = sqlite3.connect(db)
        state["cash"] = float(con.execute("SELECT value FROM meta WHERE key='cash'").fetchone()[0])
        state["positions"] = [dict(zip(("symbol", "qty", "avg_cost", "stop_price", "opened"), r))
                              for r in con.execute("SELECT symbol, qty, avg_cost, stop_price, opened FROM positions")]
        con.close()
    state["equity_history"] = j.equity_rows()[-30:]
    state["recent_trades"] = j.trade_rows()[-40:]
    if j.jsonl.exists():
        days = [json.loads(x) for x in j.jsonl.read_text(encoding="utf-8").splitlines()[-7:] if x.strip()]
        state["recent_days"] = [{k: d.get(k) for k in ("date", "status", "market_view", "decisions",
                                                        "rejected", "fills", "error")} for d in days]
    return state


def chat(cfg: Config, client=None, ask=input, say=print) -> None:
    import anthropic

    client = client or anthropic.Anthropic()
    state = json.dumps(_state(cfg), ensure_ascii=False, default=str, indent=1)
    messages: list[dict] = []
    say("שיחה עם הבוט. כתוב שאלה, או 'יציאה' לסיום. (הצ'אט לא מבצע עסקאות)")
    while True:
        try:
            q = ask("\nאתה: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in ("יציאה", "exit", "quit", "q"):
            break
        messages.append({"role": "user", "content": q})
        try:
            resp = client.beta.messages.create(
                model=cfg.model, max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                system=[{"type": "text", "text": CHAT_SYSTEM},
                        {"type": "text", "text": "Bot state:\n" + state, "cache_control": {"type": "ephemeral"}}],
                output_config={"effort": "medium"},
                messages=messages,
            )
        except Exception as e:  # keep the chat alive
            messages.pop()
            say(f"(שגיאה בפנייה ל-Claude: {e})")
            continue
        text = "".join(b.text for b in resp.content if b.type == "text") or "(אין תשובה)"
        messages.append({"role": "assistant", "content": resp.content})
        say(f"\nהבוט: {text}")
