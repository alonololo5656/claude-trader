"""news.py - recent headlines per stock, as one more input for Claude.

Source: Yahoo Finance news through yfinance (free, no key). Only the headline, the
publisher and its age are kept: short, and enough to notice big events (a CEO leaving,
earnings, a lawsuit, a big contract).

Headlines are text written by other people. They go to Claude as DATA, and the prompt
says so: a headline can never change the rules in risk.py, which still check every trade.
The free rules brain ignores news.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

MAX_TITLE = 200


def _clean(text: str) -> str:
    return " ".join(str(text or "").split())[:MAX_TITLE]


def parse_item(item: dict, now: float | None = None) -> dict | None:
    """One yfinance news item -> {title, publisher, age_hours}. Handles old and new yfinance formats."""
    now = now or time.time()
    c = item.get("content") if isinstance(item.get("content"), dict) else item
    title = _clean(c.get("title"))
    if not title:
        return None
    publisher = c.get("publisher") or (c.get("provider") or {}).get("displayName") or ""
    ts = c.get("providerPublishTime")
    if ts is None and c.get("pubDate"):
        try:
            ts = datetime.fromisoformat(str(c["pubDate"]).replace("Z", "+00:00")).timestamp()
        except ValueError:
            ts = None
    age = round((now - float(ts)) / 3600, 1) if ts else None
    return {"title": title, "publisher": _clean(publisher)[:60], "age_hours": age}


def fetch_headlines(symbols: list[str], per_symbol: int = 5, max_age_hours: float = 72,
                    get_news=None, now: float | None = None) -> dict[str, list[dict]]:
    """Recent headlines for each symbol. A symbol whose news can't be fetched is just skipped."""
    if get_news is None:
        import yfinance as yf

        def get_news(sym):
            return yf.Ticker(sym).news or []

    out: dict[str, list[dict]] = {}
    for sym in symbols:
        try:
            items = [parse_item(i, now) for i in get_news(sym)]
        except Exception:
            continue
        items = [i for i in items if i and (i["age_hours"] is None or i["age_hours"] <= max_age_hours)]
        items.sort(key=lambda i: i["age_hours"] if i["age_hours"] is not None else 1e9)
        if items:
            out[sym] = items[:per_symbol]
    return out
