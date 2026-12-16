"""news_candidates.py - the stocks the news account may buy at today's open.

Prints yesterday's good-news gaps (open >= 3% up on >= 2.5x usual volume), strongest first, as JSON.
Used by Claude's daily headline check before the open: Claude reads each stock's headline and writes
data/news/veto.json {"date": "YYYY-MM-DD", "skip": ["SYM"], "why": {"SYM": "one-off: buyout offer"}}.
Demo only.  Usage: python scripts/news_candidates.py [--synthetic]
"""
import json, sys
from datetime import date
sys.path.insert(0, ".")
from trader.brain import NewsGapBrain
from trader.config import load_config
from types import SimpleNamespace
from trader import cli

cfg = load_config("config_news.yaml")
md = cli.load_market(cfg, cfg.universe(), SimpleNamespace(synthetic="--synthetic" in sys.argv))
md.as_of = date.today()
b = NewsGapBrain(); b.md = md
print(json.dumps({"date": str(md.as_of), "candidates": [
    {"symbol": s, "volume_x": round(v, 1), "stop": round(low, 2)} for s, v, low in b.signals()[:10]]}, indent=1))
