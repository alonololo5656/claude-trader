"""Market data, technical indicators and the daily screener.

Key idea - "as_of" (no look-ahead):
  Every question is asked "as of" a decision date D.
  * bars(sym)      -> only COMPLETED daily bars, dates < D
  * price_now(sym) -> the price at decision time on D
                      (backtest: D's open; live: the latest price yfinance has today)
  A backtest moves D forward day by day, so the bot can never see tomorrow.
"""
from __future__ import annotations

import hashlib
import pickle
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


class MarketData:
    def __init__(self, frames: dict[str, pd.DataFrame], live: bool = False):
        self.frames = frames          # symbol -> daily OHLCV, ascending DatetimeIndex
        self.live = live
        self.as_of: date = date.today()

    # ---- primitives ---------------------------------------------------
    def symbols(self) -> list[str]:
        return sorted(self.frames)

    def _cut(self, sym: str) -> int:
        """Number of completed bars before as_of (binary search: fast in backtests)."""
        return int(self.frames[sym].index.searchsorted(pd.Timestamp(self.as_of)))

    def bars(self, sym: str, n: int | None = None) -> pd.DataFrame:
        df = self.frames.get(sym)
        if df is None:
            return pd.DataFrame()
        i = self._cut(sym)
        return df.iloc[max(0, i - n) if n else 0: i]

    def today_bar(self, sym: str) -> pd.Series | None:
        df = self.frames.get(sym)
        if df is None:
            return None
        i = self._cut(sym)
        if i < len(df) and df.index[i].date() == self.as_of:
            return df.iloc[i]
        return None

    def features(self, sym: str) -> pd.DataFrame:
        """Rolling indicators for the whole history, computed once per symbol.
        Row k uses only bars 0..k, so reading row (as_of - 1 day) never peeks ahead."""
        if not hasattr(self, "_feat"):
            self._feat: dict[str, pd.DataFrame] = {}
        if sym not in self._feat:
            df = self.frames[sym]
            c, h, l = df["Close"], df["High"], df["Low"]
            d = c.diff()
            up, down = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
            tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
            self._feat[sym] = pd.DataFrame({
                "close": c,
                "sma20": c.rolling(20).mean(), "sma50": c.rolling(50).mean(), "sma200": c.rolling(200).mean(),
                "rsi14": (100 - 100 / (1 + up / down)).where(down > 0, 100.0),
                "atr14": tr.rolling(14).mean(),
                "vol20": c.pct_change().rolling(20).std() * np.sqrt(252) * 100,
                "hi52": h.rolling(252, min_periods=1).max(),
                "dollar_vol20": (c * df["Volume"]).rolling(20).mean(),
            })
        return self._feat[sym]

    def price_now(self, sym: str) -> float | None:
        bar = self.today_bar(sym)
        if bar is None:
            return None
        p = float(bar["Close"] if self.live else bar["Open"])
        return p if np.isfinite(p) and p > 0 else None

    def is_trading_day(self, ref: str = "SPY") -> bool:
        """The market is open on D if the reference ETF has a bar for D."""
        return self.today_bar(ref) is not None

    def trading_days(self, start: date, end: date, ref: str = "SPY") -> list[date]:
        return [d for d in self.frames[ref].index.date if start <= d <= end]

    def close_on(self, sym: str, d: date) -> float | None:
        df = self.frames.get(sym)
        if df is None:
            return None
        s = df[df.index.date <= d]["Close"]
        return float(s.iloc[-1]) if len(s) else None


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------


def load_yahoo(symbols: list[str], years: int = 2, cache_dir: str | None = None) -> MarketData:
    """Free daily data for every symbol in one batched download (~1 min for 500 stocks)."""
    import yfinance as yf

    cache = None
    if cache_dir:  # backtests reuse one download per day; live runs always fetch fresh
        cache = Path(cache_dir) / f"prices_{date.today()}_{years}y_{len(symbols)}.pkl"
        if cache.exists():  # pickle is safe here: a cache file this program wrote itself, in data/
            return MarketData(pickle.loads(cache.read_bytes()), live=False)

    raw = yf.download(
        symbols, period=f"{years}y", interval="1d", auto_adjust=True,
        group_by="ticker", threads=True, progress=False,
    )
    frames: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            df = raw[sym] if len(symbols) > 1 else raw
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        except KeyError:
            continue
        if len(df):
            idx = df.index.tz_localize(None) if getattr(df.index, "tz", None) else df.index
            df.index = pd.DatetimeIndex(idx)
            frames[sym] = df
    missing = [s for s in symbols if s not in frames]
    if missing and len(missing) < len(symbols):  # e.g. 'database is locked' in yfinance's cache: retry, one by one
        time.sleep(2)
        for sym in missing:
            try:
                df = yf.download(sym, period=f"{years}y", interval="1d", auto_adjust=True,
                                 progress=False, threads=False, multi_level_index=False)
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            except Exception:
                continue
            if len(df):
                idx = df.index.tz_localize(None) if getattr(df.index, "tz", None) else df.index
                df.index = pd.DatetimeIndex(idx)
                frames[sym] = df
    if not frames:
        raise RuntimeError("yfinance returned no data (network problem?)")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(frames))
    return MarketData(frames, live=cache is None)


def load_synthetic(symbols: list[str], days: int = 700, end: date | None = None) -> MarketData:
    """Deterministic fake prices, for tests and offline demos only."""
    end = end or date.today()
    idx = pd.bdate_range(end=end, periods=days)
    frames = {}
    for sym in symbols:
        rng = np.random.default_rng(int(hashlib.sha256(sym.encode()).hexdigest()[:8], 16))
        drift, vol = rng.uniform(-0.0003, 0.0009), rng.uniform(0.01, 0.025)
        close = rng.uniform(20, 300) * np.exp(np.cumsum(rng.normal(drift, vol, days)))
        opn = close * np.exp(rng.normal(0, vol / 3, days))
        hi = np.maximum(opn, close) * (1 + np.abs(rng.normal(0, vol / 2, days)))
        lo = np.minimum(opn, close) * (1 - np.abs(rng.normal(0, vol / 2, days)))
        frames[sym] = pd.DataFrame(
            {"Open": opn, "High": hi, "Low": lo, "Close": close,
             "Volume": rng.integers(500_000, 30_000_000, days)}, index=idx)
    return MarketData(frames, live=False)


# ---------------------------------------------------------------------------
# Indicators & screener
# ---------------------------------------------------------------------------


def indicators(md: MarketData, sym: str) -> dict | None:
    """Technical snapshot of one symbol as of md.as_of (completed bars + today's price)."""
    if sym not in md.frames:
        return None
    i = md._cut(sym)
    price = md.price_now(sym)
    if i < 60 or price is None:
        return None
    f = md.features(sym)
    row = f.iloc[i - 1]
    closes = f["close"].to_numpy()

    def ret(n):
        return round((price / float(closes[i - n]) - 1) * 100, 2) if i >= n else None

    def r(x, nd=2):
        return None if x is None or not np.isfinite(x) else round(float(x), nd)

    return {
        "price": round(price, 2),
        "gap_today_pct": round((price / float(row["close"]) - 1) * 100, 2),
        "ret_5d_pct": ret(5), "ret_20d_pct": ret(20), "ret_60d_pct": ret(60), "ret_120d_pct": ret(120),
        "sma20": r(row["sma20"]), "sma50": r(row["sma50"]), "sma200": r(row["sma200"]),
        "rsi14": r(row["rsi14"], 1),
        "atr14": r(row["atr14"]), "atr_pct": r(row["atr14"] / price * 100),
        "vol20_annual_pct": r(row["vol20"], 1),
        "pct_from_52w_high": r((price / row["hi52"] - 1) * 100),
        "avg_dollar_volume_m": r(row["dollar_vol20"] / 1e6, 1),
    }


def screen(md: MarketData, universe: list[str], n: int, min_dollar_volume: float) -> dict[str, dict]:
    """Scan the whole whitelist and keep the n most interesting names.

    Two lists, so Claude sees different kinds of opportunity:
      * momentum  - strong uptrend (price > SMA50 > SMA200), ranked by 3-6 month return
      * pullback  - long-term uptrend (price > SMA200) that dipped recently (RSI < 40)
    """
    rows = []
    for sym in universe:
        ind = indicators(md, sym)
        if not ind or ind["sma200"] is None or ind["price"] < 5:
            continue
        if ind["avg_dollar_volume_m"] * 1e6 < min_dollar_volume:
            continue
        rows.append((sym, ind))
    if not rows:
        return {}
    df = pd.DataFrame({s: i for s, i in rows}).T
    for col in ("ret_20d_pct", "ret_60d_pct", "ret_120d_pct"):
        df[col] = pd.to_numeric(df[col]).fillna(0)
    up = df[(df.price > df.sma50) & (df.sma50 > df.sma200) & (df.rsi14 < 80)]
    score = (0.5 * up.ret_120d_pct.rank(pct=True) + 0.3 * up.ret_60d_pct.rank(pct=True)
             + 0.2 * up.ret_20d_pct.rank(pct=True))
    n_mom = max(1, round(n * 2 / 3))
    mom = list(score.sort_values(ascending=False).index[:n_mom])
    pb = df[(df.price > df.sma200) & (df.rsi14 < 40) & ~df.index.isin(mom)]
    pull = list(pb.sort_values("ret_120d_pct", ascending=False).index[: n - len(mom)])
    out = {}
    for s in mom:
        out[s] = {"screen": "momentum", **dict(rows)[s]}
    for s in pull:
        out[s] = {"screen": "pullback", **dict(rows)[s]}
    return out


def wait_until(run_at: str, tz: str, max_wait_minutes: float = 180) -> None:
    """Sleep until run_at in the exchange time zone (e.g. 10:00 New York).

    Lets Windows Task Scheduler fire at a fixed Israel time: when US and Israel
    daylight saving dates don't line up, the bot just waits for the right moment.
    """
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo(tz))
    hh, mm = map(int, run_at.split(":"))
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    wait = (target - now).total_seconds()
    if 0 < wait <= max_wait_minutes * 60:
        print(f"Waiting {wait / 60:.0f} min until {run_at} {tz} ...")
        time.sleep(wait)


MARKET_OPEN = (9, 30)       # New York time
MARKET_CLOSE = (16, 0)
FIRST_CHECK_DELAY_MIN = 10  # skip the first minutes after the open: prices jump around the most


def market_open_now(tz: str = "America/New_York", now: datetime | None = None) -> tuple[bool, str]:
    """Is the US market open right now (weekday, 09:40-16:00 New York)?

    Holidays are not known here: on a holiday the bot sees no bar for today and does nothing.
    """
    from zoneinfo import ZoneInfo

    now = now.astimezone(ZoneInfo(tz)) if now else datetime.now(ZoneInfo(tz))
    if now.weekday() >= 5:
        return False, f"weekend ({now:%a %H:%M} New York)"
    start = now.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1] + FIRST_CHECK_DELAY_MIN, second=0, microsecond=0)
    end = now.replace(hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1], second=0, microsecond=0)
    if not (start <= now < end):
        return False, f"market closed ({now:%H:%M} New York; checks run {start:%H:%M}-{end:%H:%M})"
    return True, ""


def exchange_today(tz: str) -> date:
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo(tz)).date()


def next_run(run_at: str, tz: str) -> datetime:
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo(tz))
    hh, mm = map(int, run_at.split(":"))
    t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if t <= now:
        t += timedelta(days=1)
    while t.weekday() >= 5:
        t += timedelta(days=1)
    return t
