"""Loads config.yaml and .env into one typed Config object."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import yaml

BROKERS = ("sim", "ibkr_paper", "ibkr_live")


@dataclass
class Limits:
    risk_per_trade_pct: float = 2.0
    max_position_pct: float = 20.0
    max_daily_loss_pct: float = 3.0
    max_trades_per_day: int = 2
    min_stop_distance_pct: float = 1.0
    max_stop_distance_pct: float = 15.0


@dataclass
class Config:
    budget: float = 10_000.0
    broker: str = "sim"
    limits: Limits = field(default_factory=Limits)
    universe_file: str = "universe/sp500.csv"
    universe_extra: list[str] = field(default_factory=list)
    universe_exclude: list[str] = field(default_factory=list)
    candidates: int = 30
    min_dollar_volume: float = 20e6
    sim_db: str = "data/sim.db"
    commission_per_share: float = 0.005
    min_commission: float = 1.0
    slippage_pct: float = 0.05
    model: str = "claude-opus-5-5"
    effort: str = "high"
    timezone: str = "America/New_York"
    run_at: str = "10:00"
    check_every_minutes: int = 0   # 0 = once a day at run_at; e.g. 60 = every hour while the market is open
    paper_start: str = ""          # paper test window (YYYY-MM-DD, inclusive); empty = always trade
    paper_end: str = ""
    mode: str = "swing"
    daytrade: dict = field(default_factory=dict)   # settings for day-trading mode (see config.yaml)
    rules: dict = field(default_factory=dict)      # settings for the free rules brain (see config.yaml)
    ibkr_host: str = "127.0.0.1"
    ibkr_paper_port: int = 7497
    ibkr_live_port: int = 7496
    ibkr_client_id: int = 17
    data_dir: str = "data"
    sectors: dict[str, str] = field(default_factory=dict)

    def universe(self) -> list[str]:
        """The whitelist: every symbol the bot may ever trade."""
        syms: list[str] = []
        p = Path(self.universe_file)
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    syms.append(row["symbol"].upper())
                    self.sectors[row["symbol"].upper()] = row.get("sector", "")
        for s in self.universe_extra:
            syms.append(s.upper())
            self.sectors.setdefault(s.upper(), "ETF")
        excl = {s.upper() for s in self.universe_exclude}
        return sorted({s for s in syms if s not in excl})


def load_config(path: str | Path = "config.yaml") -> Config:
    try:
        from dotenv import load_dotenv

        load_dotenv()  # reads ANTHROPIC_API_KEY / LIVE_TRADING from .env into the environment
    except ImportError:
        pass
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}
    raw = raw or {}
    c = Config()
    c.budget = float(raw.get("budget", c.budget))
    c.broker = raw.get("broker", c.broker)
    if c.broker not in BROKERS:
        raise ValueError(f"broker must be one of {BROKERS}, got {c.broker!r}")
    c.limits = Limits(**raw.get("limits", {}))
    c.rules = dict(raw.get("rules") or {})
    u = raw.get("universe", {})
    c.universe_file = u.get("file", c.universe_file)
    c.universe_extra = u.get("extra", []) or []
    c.universe_exclude = u.get("exclude", []) or []
    s = raw.get("screener", {})
    c.candidates = int(s.get("candidates", c.candidates))
    c.min_dollar_volume = float(s.get("min_dollar_volume", c.min_dollar_volume))
    sim = raw.get("sim", {})
    c.sim_db = sim.get("db", c.sim_db)
    c.commission_per_share = float(sim.get("commission_per_share", c.commission_per_share))
    c.min_commission = float(sim.get("min_commission", c.min_commission))
    c.slippage_pct = float(sim.get("slippage_pct", c.slippage_pct))
    cl = raw.get("claude", {})
    c.model = cl.get("model", c.model)
    c.effort = cl.get("effort", c.effort)
    sch = raw.get("schedule", {})
    c.timezone = sch.get("timezone", c.timezone)
    c.run_at = str(sch.get("run_at", c.run_at))
    c.check_every_minutes = int(sch.get("check_every_minutes", c.check_every_minutes) or 0)
    pt = raw.get("paper_test") or {}
    c.paper_start = str(pt.get("start") or "")
    c.paper_end = str(pt.get("end") or "")
    c.mode = str(pt.get("mode") or c.mode)
    c.daytrade = dict(raw.get("daytrade") or {})
    ib = raw.get("ibkr", {})
    c.ibkr_host = ib.get("host", c.ibkr_host)
    c.ibkr_paper_port = int(ib.get("paper_port", c.ibkr_paper_port))
    c.ibkr_live_port = int(ib.get("live_port", c.ibkr_live_port))
    c.ibkr_client_id = int(ib.get("client_id", c.ibkr_client_id))
    c.data_dir = raw.get("data_dir", c.data_dir)
    return c
