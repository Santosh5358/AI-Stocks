"""
Paper Trading Broker — implements BaseBroker
=============================================
Wraps the existing paper trading logic from dashboard.py behind the
standard broker interface. This lets you use the exact same dashboard
code whether you're paper trading or live trading.

Usage:
    from broker_paper import PaperBroker
    broker = PaperBroker(capital=100_000)
    result = broker.buy("RELIANCE.NS", price=2450.0, allocation_pct=0.10)
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

from broker_base import (
    BaseBroker, OrderResult, Position, AccountInfo,
)


# ── Fee constants (matching dashboard.py) ────────────────────────────
BROKERAGE_PER_ORDER = 20.0
GST_RATE = 0.18
STT_RATE = 0.001
STAMP_DUTY_RATE = 0.00015
OTHER_CHARGES_RATE = 0.0000345

TRADES_DIR = Path("trades")
PAPER_FILE = TRADES_DIR / "paper_trades.json"


def _calc_fees(price: float, shares: int, side: str) -> float:
    turnover = price * shares
    brokerage = BROKERAGE_PER_ORDER
    gst = brokerage * GST_RATE
    stt = turnover * STT_RATE if side == "SELL" else 0
    stamp = turnover * STAMP_DUTY_RATE if side == "BUY" else 0
    other = turnover * OTHER_CHARGES_RATE
    return round(brokerage + gst + stt + stamp + other, 2)


class PaperBroker(BaseBroker):
    """Paper (simulated) broker — no real money involved."""

    def __init__(self, capital: float = 100_000):
        self._default_capital = capital
        self._state = self._load()

    # ── Persistence ──────────────────────────────────────────────────
    def _load(self) -> dict:
        if PAPER_FILE.exists():
            try:
                return json.loads(PAPER_FILE.read_text())
            except Exception:
                pass
        return {
            "capital": self._default_capital,
            "cash": self._default_capital,
            "positions": {},
            "closed_trades": [],
            "trade_counter": 0,
        }

    def _save(self):
        TRADES_DIR.mkdir(parents=True, exist_ok=True)
        PAPER_FILE.write_text(json.dumps(self._state, indent=2, default=str))

    # ── BaseBroker implementation ────────────────────────────────────
    @property
    def mode(self) -> str:
        return "PAPER"

    def get_account(self) -> AccountInfo:
        s = self._state
        positions = s.get("positions", {})
        invested = sum(p["cost"] for p in positions.values())
        market_value = invested  # update with live prices externally
        total_value = s["cash"] + market_value
        total_pnl = total_value - s["capital"]
        pct = (total_pnl / s["capital"]) * 100 if s["capital"] else 0
        return AccountInfo(
            capital=s["capital"], cash=s["cash"],
            invested=invested, market_value=market_value,
            total_value=total_value, total_pnl=total_pnl,
            total_pnl_pct=pct,
        )

    def get_positions(self) -> Dict[str, Position]:
        out = {}
        for ticker, p in self._state.get("positions", {}).items():
            cost = p["cost"]
            mv = p["shares"] * p["avg_price"]  # approximate
            pnl = mv - cost
            pct = (pnl / cost) * 100 if cost else 0
            out[ticker] = Position(
                ticker=ticker, shares=p["shares"],
                avg_price=p["avg_price"], current_price=p["avg_price"],
                cost=cost, market_value=mv, pnl=pnl, pnl_pct=pct,
                buy_date=p.get("date", ""), peak_price=p.get("peak_price", p["avg_price"]),
                buy_fees=p.get("buy_fees", 0),
            )
        return out

    def get_closed_trades(self) -> List[Dict[str, Any]]:
        return list(reversed(self._state.get("closed_trades", [])))

    def buy(self, ticker: str, price: float,
            allocation_pct: float = 0.10) -> OrderResult:
        s = self._state
        if ticker in s["positions"]:
            return OrderResult(False, "", ticker, "BUY", 0, price, 0, 0,
                               f"Already holding {ticker}")
        max_spend = s["cash"] * allocation_pct
        shares = int(max_spend // price)
        if shares <= 0:
            return OrderResult(False, "", ticker, "BUY", 0, price, 0, 0,
                               "Insufficient cash")
        cost = shares * price
        fees = _calc_fees(price, shares, "BUY")
        total = cost + fees
        if total > s["cash"]:
            shares -= 1
            if shares <= 0:
                return OrderResult(False, "", ticker, "BUY", 0, price, 0, 0,
                                   "Insufficient cash (after fees)")
            cost = shares * price
            fees = _calc_fees(price, shares, "BUY")
            total = cost + fees
        if total > s["cash"]:
            return OrderResult(False, "", ticker, "BUY", 0, price, 0, 0,
                               "Insufficient cash (after fees)")

        s["cash"] -= total
        s["trade_counter"] += 1
        s["positions"][ticker] = {
            "shares": shares, "avg_price": round(price, 2),
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "cost": round(cost, 2), "buy_fees": fees,
            "peak_price": round(price, 2),
        }
        self._save()
        return OrderResult(True, f"P-{s['trade_counter']}", ticker, "BUY",
                           shares, price, fees, total,
                           f"BOUGHT {shares} × {ticker} @ ₹{price:,.2f}")

    def sell(self, ticker: str, price: float,
             reason: str = "MANUAL") -> OrderResult:
        s = self._state
        if ticker not in s["positions"]:
            return OrderResult(False, "", ticker, "SELL", 0, price, 0, 0,
                               f"No position in {ticker}")
        pos = s["positions"][ticker]
        shares = pos["shares"]
        proceeds = shares * price
        sell_fees = _calc_fees(price, shares, "SELL")
        buy_fees = pos.get("buy_fees", 0)
        total_fees = buy_fees + sell_fees
        net_proceeds = proceeds - sell_fees
        net_pnl = proceeds - pos["cost"] - total_fees
        pnl_pct = (net_pnl / pos["cost"]) * 100 if pos["cost"] else 0

        s["cash"] += net_proceeds
        s["trade_counter"] += 1
        s["closed_trades"].append({
            "id": s["trade_counter"],
            "ticker": ticker, "shares": shares,
            "entry_price": pos["avg_price"], "entry_date": pos["date"],
            "exit_price": round(price, 2),
            "exit_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "cost": pos["cost"], "proceeds": round(net_proceeds, 2),
            "fees": round(total_fees, 2), "pnl": round(net_pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
            "result": "WIN" if net_pnl > 0 else "LOSS",
            "exit_reason": reason,
        })
        del s["positions"][ticker]
        self._save()
        return OrderResult(True, f"P-{s['trade_counter']}", ticker, "SELL",
                           shares, price, total_fees, net_proceeds,
                           f"SOLD {shares} × {ticker} @ ₹{price:,.2f} | P&L: ₹{net_pnl:,.2f}")

    def get_ltp(self, ticker: str) -> float:
        from live_data import fetch_live_quote
        q = fetch_live_quote(ticker)
        return q.get("price") or q.get("close") or 0.0

    def is_market_open(self) -> bool:
        try:
            import pytz
            from datetime import datetime as dt
            now = dt.now(pytz.timezone("Asia/Kolkata"))
        except ImportError:
            now = datetime.now()
        wd = now.weekday()
        if wd >= 5:
            return False
        t = now.hour * 60 + now.minute
        return 555 <= t <= 930   # 9:15 AM – 3:30 PM

    def cancel_all_orders(self) -> int:
        return 0  # paper trading has no pending orders

    def square_off_all(self) -> List[OrderResult]:
        results = []
        for ticker in list(self._state.get("positions", {}).keys()):
            ltp = self.get_ltp(ticker)
            results.append(self.sell(ticker, ltp, reason="Auto-sold (market closing)"))
        return results
