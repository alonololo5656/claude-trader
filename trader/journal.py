"""journal.py - everything the bot does gets written down.

  data/journal.jsonl  full detail per day: snapshot summary, Claude's reply, verdict, fills
  data/trades.csv     one row per decision: date, symbol, action, qty, price, stop, reason, executed?, P&L
  data/equity.csv     one row per day: equity, cash, exposure, SPY close (feeds the report vs SPY)
  data/reports/       the daily report as text
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

TRADE_COLS = ["date", "symbol", "action", "qty", "price", "stop", "reason", "executed", "realized_pnl"]
EQUITY_COLS = ["date", "equity", "cash", "exposure", "spy_close"]


class Journal:
    def __init__(self, data_dir: str):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trades_csv = self.dir / "trades.csv"
        self.equity_csv = self.dir / "equity.csv"
        self.jsonl = self.dir / "journal.jsonl"

    # ---- writing ------------------------------------------------------
    def _append_csv(self, path: Path, cols: list[str], row: dict) -> None:
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel shows Hebrew/UTF-8 right
            w = csv.DictWriter(f, fieldnames=cols)
            if new:
                w.writeheader()
            w.writerow({c: row.get(c, "") for c in cols})

    def trade(self, **row) -> None:
        self._append_csv(self.trades_csv, TRADE_COLS, row)

    def equity(self, **row) -> None:
        rows = [r for r in self.equity_rows() if r["date"] != str(row["date"])]  # one row per day
        rows.append({c: row.get(c, "") for c in EQUITY_COLS})
        with self.equity_csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=EQUITY_COLS)
            w.writeheader()
            w.writerows(rows)

    def day(self, entry: dict) -> None:
        with self.jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")

    # ---- reading ------------------------------------------------------
    def _read(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        with path.open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def equity_rows(self) -> list[dict]:
        return self._read(self.equity_csv)

    def trade_rows(self) -> list[dict]:
        return self._read(self.trades_csv)

    def prev_equity(self, today: str) -> float | None:
        prev = [r for r in self.equity_rows() if r["date"] < today]
        return float(prev[-1]["equity"]) if prev else None

    def trades_on(self, today: str) -> int:
        return sum(1 for r in self.trade_rows()
                   if r["date"] == today and r["executed"] == "yes" and r["action"] in ("BUY", "SELL"))

    def recent_days(self, n: int = 5) -> list[dict]:
        if not self.jsonl.exists():
            return []
        out = []
        for line in self.jsonl.read_text(encoding="utf-8").splitlines()[-n:]:
            e = json.loads(line)
            out.append({"date": e["date"], "market_view": e.get("market_view"),
                        "executed": [f"{f['side']} {f['qty']} {f['symbol']}" for f in e.get("fills", [])],
                        "rejected": [f"{r['symbol']}: {r['why']}" for r in e.get("rejected", [])]})
        return out

    # ---- report -------------------------------------------------------
    def report(self, today: str, positions: dict, starting_cash: float) -> str:
        eq = self.equity_rows()
        if not eq:
            return "No equity history yet."
        first, last = eq[0], eq[-1]
        prev = eq[-2] if len(eq) > 1 else first
        e_now, e_prev = float(last["equity"]), float(prev["equity"])
        lines = [
            f"=== Daily report {today} ===",
            f"Equity        ${e_now:,.2f}   (day {e_now / e_prev - 1:+.2%})",
            f"Since start   {e_now / starting_cash - 1:+.2%}   (from ${starting_cash:,.0f} on {first['date']})",
        ]
        try:
            s0, s1, sp = float(first["spy_close"]), float(last["spy_close"]), float(prev["spy_close"])
            lines.append(f"SPY           {s1 / s0 - 1:+.2%} since start, {s1 / sp - 1:+.2%} today")
            lines.append(f"vs SPY        {(e_now / starting_cash) - (s1 / s0):+.2%} (bot minus SPY)")
        except (ValueError, ZeroDivisionError):
            pass
        lines.append(f"Cash ${float(last['cash']):,.2f}   in stocks ${float(last['exposure']):,.2f}")
        for s, p in positions.items():
            lines.append(f"  {s:<6} {p['qty']:>5} sh  cost {p['avg_cost']:>8.2f}  now {p['price']:>8.2f}  "
                         f"stop {p['stop_price'] or 0:>8.2f}  P&L {p['pnl_pct']:+.2f}%")
        today_rows = [r for r in self.trade_rows() if r["date"] == today]
        if today_rows:
            lines.append("Today's decisions:")
            for r in today_rows:
                lines.append(f"  {r['action']:<9} {r['symbol']:<6} qty {r['qty']:>5}  [{r['executed']}]  {r['reason']}")
        realized = [float(r["realized_pnl"]) for r in self.trade_rows() if r["realized_pnl"] not in ("", None)]
        if realized:
            wins = sum(1 for x in realized if x > 0)
            lines.append(f"Closed trades {len(realized)}  win rate {wins / len(realized):.0%}  "
                         f"realized P&L ${sum(realized):+,.2f}")
        return "\n".join(lines)
