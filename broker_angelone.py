"""
AngelOne (SmartAPI) Live Broker — implements BaseBroker
=======================================================
Connects to your real AngelOne demat account using SmartAPI.

Setup (one-time):
    1. pip install smartapi-python pyotp
    2. Get API key from https://smartapi.angelone.in/
    3. Enable TOTP from Angel One app → Profile → Settings → TOTP
    4. Fill your credentials in  .env  file (see .env.example)

Usage:
    from broker_angelone import AngelOneBroker
    broker = AngelOneBroker()            # reads .env automatically
    result = broker.buy("RELIANCE-EQ", price=2450.0, allocation_pct=0.10)

IMPORTANT:
    - AngelOne uses its own symbol format (e.g. "RELIANCE-EQ" or symboltoken)
    - The `_to_angel_symbol()` helper converts "RELIANCE.NS" → AngelOne format
    - Always test with SMALL quantities first!
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

from broker_base import (
    BaseBroker, OrderResult, Position, AccountInfo,
)

logger = logging.getLogger(__name__)

# ── Map NSE Yahoo tickers to AngelOne tokens ─────────────────────────
# This file is auto-generated or manually maintained.
# Format: { "RELIANCE.NS": {"symbol": "RELIANCE-EQ", "token": "2885", "exchange": "NSE"}, ... }
SYMBOL_MAP_FILE = Path("config/angelone_symbols.json")


def _load_symbol_map() -> dict:
    """Load the Yahoo → AngelOne symbol mapping."""
    if SYMBOL_MAP_FILE.exists():
        try:
            return json.loads(SYMBOL_MAP_FILE.read_text())
        except Exception:
            pass
    return {}


def _to_angel_symbol(yahoo_ticker: str) -> Tuple[str, str, str]:
    """
    Convert 'RELIANCE.NS' → ('RELIANCE-EQ', '2885', 'NSE').
    Falls back to stripping .NS and adding -EQ.
    """
    smap = _load_symbol_map()
    if yahoo_ticker in smap:
        e = smap[yahoo_ticker]
        return e["symbol"], e["token"], e.get("exchange", "NSE")
    # fallback: RELIANCE.NS → RELIANCE-EQ
    base = yahoo_ticker.replace(".NS", "").replace(".BO", "")
    return f"{base}-EQ", "", "NSE"


class AngelOneBroker(BaseBroker):
    """
    Real-money broker using AngelOne SmartAPI.

    Requires environment variables (or .env file):
        ANGELONE_API_KEY
        ANGELONE_CLIENT_ID
        ANGELONE_PASSWORD
        ANGELONE_TOTP_SECRET
    """

    def __init__(self):
        # ── Load credentials ─────────────────────────────────────────
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        self.api_key    = os.getenv("ANGELONE_API_KEY", "")
        self.client_id  = os.getenv("ANGELONE_CLIENT_ID", "")
        self.password   = os.getenv("ANGELONE_PASSWORD", "")
        self.totp_secret = os.getenv("ANGELONE_TOTP_SECRET", "")

        if not all([self.api_key, self.client_id, self.password, self.totp_secret]):
            raise ValueError(
                "Missing AngelOne credentials. Set ANGELONE_API_KEY, "
                "ANGELONE_CLIENT_ID, ANGELONE_PASSWORD, ANGELONE_TOTP_SECRET "
                "in your .env file."
            )

        # ── Connect to SmartAPI ──────────────────────────────────────
        from SmartApi import SmartConnect
        import pyotp

        self._smart = SmartConnect(api_key=self.api_key)
        totp = pyotp.TOTP(self.totp_secret).now()

        login = self._smart.generateSession(
            self.client_id,
            self.password,
            totp,
        )
        if not login or login.get("status") is False:
            raise ConnectionError(
                f"AngelOne login failed: {login.get('message', 'Unknown error')}"
            )

        self._auth_token = login["data"]["jwtToken"]
        self._refresh = login["data"]["refreshToken"]
        self._feed_token = self._smart.getfeedToken()

        # Store profile
        profile = self._smart.getProfile(self._refresh)
        self._profile = profile.get("data", {}) if profile else {}
        logger.info("AngelOne login OK — %s", self._profile.get("name", self.client_id))

        # ── Trade log (local backup) ─────────────────────────────────
        self._log_dir = Path("trades/angelone")
        self._log_dir.mkdir(parents=True, exist_ok=True)

    # ── BaseBroker: mode ─────────────────────────────────────────────
    @property
    def mode(self) -> str:
        return "LIVE"

    # ── BaseBroker: account ──────────────────────────────────────────
    def get_account(self) -> AccountInfo:
        rms = self._smart.rmsLimit()
        data = rms.get("data", {}) if rms else {}

        # AngelOne RMS fields
        cash = float(data.get("availablecash", 0))
        collateral = float(data.get("collateral", 0))
        used_margin = float(data.get("utiliseddebits", 0))

        # Fetch positions to compute invested + market value
        positions = self.get_positions()
        invested = sum(p.cost for p in positions.values())
        market_value = sum(p.market_value for p in positions.values())
        total_value = cash + market_value
        total_pnl = market_value - invested
        pct = (total_pnl / invested) * 100 if invested else 0

        return AccountInfo(
            capital=cash + used_margin,
            cash=cash,
            invested=invested,
            market_value=market_value,
            total_value=total_value,
            total_pnl=total_pnl,
            total_pnl_pct=pct,
        )

    # ── BaseBroker: positions ────────────────────────────────────────
    def get_positions(self) -> Dict[str, Position]:
        resp = self._smart.position()
        holdings = self._smart.holding()
        out: Dict[str, Position] = {}

        # Holdings (delivery / CNC)
        if holdings and holdings.get("data"):
            for h in holdings["data"]:
                ticker = h.get("tradingsymbol", "")
                qty = int(h.get("quantity", 0))
                avg = float(h.get("averageprice", 0))
                ltp = float(h.get("ltp", avg))
                cost = qty * avg
                mv = qty * ltp
                pnl = mv - cost
                pct = (pnl / cost) * 100 if cost else 0
                yahoo = ticker.replace("-EQ", "") + ".NS"
                out[yahoo] = Position(
                    ticker=yahoo, shares=qty, avg_price=avg,
                    current_price=ltp, cost=cost, market_value=mv,
                    pnl=pnl, pnl_pct=pct,
                    buy_date="",  # not available from holdings API
                )

        # Day positions (MIS / intraday)
        if resp and resp.get("data"):
            for p in resp["data"]:
                ticker = p.get("tradingsymbol", "")
                net_qty = int(p.get("netqty", 0))
                if net_qty == 0:
                    continue
                avg = float(p.get("averageprice", 0))
                ltp = float(p.get("ltp", avg))
                cost = abs(net_qty) * avg
                mv = abs(net_qty) * ltp
                pnl = mv - cost if net_qty > 0 else cost - mv
                pct = (pnl / cost) * 100 if cost else 0
                yahoo = ticker.replace("-EQ", "") + ".NS"
                out[yahoo] = Position(
                    ticker=yahoo, shares=abs(net_qty), avg_price=avg,
                    current_price=ltp, cost=cost, market_value=mv,
                    pnl=pnl, pnl_pct=pct, buy_date="",
                )

        return out

    # ── BaseBroker: closed trades ────────────────────────────────────
    def get_closed_trades(self) -> List[Dict[str, Any]]:
        """
        AngelOne doesn't have a direct 'closed trades' API.
        We maintain a local JSON log of every executed trade pair.
        """
        log_file = self._log_dir / "trade_log.json"
        if log_file.exists():
            try:
                return json.loads(log_file.read_text())
            except Exception:
                return []
        return []

    def _log_trade(self, trade: dict):
        """Append trade to local log file."""
        log_file = self._log_dir / "trade_log.json"
        trades = self.get_closed_trades()
        trades.append(trade)
        log_file.write_text(json.dumps(trades, indent=2, default=str))

    # ── BaseBroker: buy ──────────────────────────────────────────────
    def buy(self, ticker: str, price: float,
            allocation_pct: float = 0.10) -> OrderResult:
        symbol, token, exchange = _to_angel_symbol(ticker)

        if not token:
            return OrderResult(False, "", ticker, "BUY", 0, price, 0, 0,
                               f"Symbol token not found for {ticker}. "
                               f"Add it to config/angelone_symbols.json")

        # Calculate quantity from allocation
        account = self.get_account()
        max_spend = account.cash * allocation_pct
        shares = int(max_spend // price)
        if shares <= 0:
            return OrderResult(False, "", ticker, "BUY", 0, price, 0, 0,
                               "Insufficient funds")

        order_params = {
            "variety": "NORMAL",
            "tradingsymbol": symbol,
            "symboltoken": token,
            "transactiontype": "BUY",
            "exchange": exchange,
            "ordertype": "LIMIT",
            "producttype": "CNC",       # CNC = delivery, MIS = intraday
            "duration": "DAY",
            "price": str(round(price, 2)),
            "quantity": str(shares),
        }

        try:
            resp = self._smart.placeOrder(order_params)
            if resp and resp.get("status"):
                order_id = resp.get("data", {}).get("orderid", "")
                # Estimate fees (actual fees come in contract note)
                est_fees = round(20 + price * shares * 0.001, 2)
                net_cost = shares * price + est_fees

                self._log_trade({
                    "type": "BUY", "ticker": ticker, "symbol": symbol,
                    "shares": shares, "price": price, "order_id": order_id,
                    "timestamp": datetime.now().isoformat(),
                })

                logger.info("BUY order placed: %s × %s @ ₹%.2f (order %s)",
                           shares, symbol, price, order_id)
                return OrderResult(
                    True, order_id, ticker, "BUY", shares, price,
                    est_fees, net_cost,
                    f"BUY order placed: {shares} × {symbol} @ ₹{price:,.2f}",
                    raw=resp,
                )
            else:
                error = resp.get("message", "Order rejected") if resp else "No response"
                logger.error("BUY order failed: %s — %s", symbol, error)
                return OrderResult(False, "", ticker, "BUY", 0, price, 0, 0,
                                   f"Order failed: {error}", raw=resp)
        except Exception as e:
            logger.exception("BUY order exception for %s", ticker)
            return OrderResult(False, "", ticker, "BUY", 0, price, 0, 0,
                               f"Error: {e}")

    # ── BaseBroker: sell ─────────────────────────────────────────────
    def sell(self, ticker: str, price: float,
             reason: str = "MANUAL") -> OrderResult:
        symbol, token, exchange = _to_angel_symbol(ticker)

        if not token:
            return OrderResult(False, "", ticker, "SELL", 0, price, 0, 0,
                               f"Symbol token not found for {ticker}")

        # Get current holding qty
        positions = self.get_positions()
        pos = positions.get(ticker)
        if not pos or pos.shares <= 0:
            return OrderResult(False, "", ticker, "SELL", 0, price, 0, 0,
                               f"No position in {ticker}")

        shares = pos.shares

        order_params = {
            "variety": "NORMAL",
            "tradingsymbol": symbol,
            "symboltoken": token,
            "transactiontype": "SELL",
            "exchange": exchange,
            "ordertype": "LIMIT",
            "producttype": "CNC",
            "duration": "DAY",
            "price": str(round(price, 2)),
            "quantity": str(shares),
        }

        try:
            resp = self._smart.placeOrder(order_params)
            if resp and resp.get("status"):
                order_id = resp.get("data", {}).get("orderid", "")
                est_fees = round(20 + price * shares * 0.002, 2)
                net_proceeds = shares * price - est_fees
                net_pnl = net_proceeds - pos.cost

                self._log_trade({
                    "type": "SELL", "ticker": ticker, "symbol": symbol,
                    "shares": shares, "price": price, "order_id": order_id,
                    "reason": reason, "pnl": round(net_pnl, 2),
                    "timestamp": datetime.now().isoformat(),
                })

                logger.info("SELL order placed: %s × %s @ ₹%.2f (reason: %s)",
                           shares, symbol, price, reason)
                return OrderResult(
                    True, order_id, ticker, "SELL", shares, price,
                    est_fees, net_proceeds,
                    f"SELL order placed: {shares} × {symbol} @ ₹{price:,.2f} | P&L: ₹{net_pnl:,.2f}",
                    raw=resp,
                )
            else:
                error = resp.get("message", "Order rejected") if resp else "No response"
                logger.error("SELL order failed: %s — %s", symbol, error)
                return OrderResult(False, "", ticker, "SELL", 0, price, 0, 0,
                                   f"Order failed: {error}", raw=resp)
        except Exception as e:
            logger.exception("SELL order exception for %s", ticker)
            return OrderResult(False, "", ticker, "SELL", 0, price, 0, 0,
                               f"Error: {e}")

    # ── BaseBroker: LTP ──────────────────────────────────────────────
    def get_ltp(self, ticker: str) -> float:
        symbol, token, exchange = _to_angel_symbol(ticker)
        if not token:
            # Fallback to Yahoo
            from live_data import fetch_live_quote
            q = fetch_live_quote(ticker)
            return q.get("price") or q.get("close") or 0.0

        try:
            data = self._smart.ltpData(exchange, symbol, token)
            if data and data.get("data"):
                return float(data["data"].get("ltp", 0))
        except Exception as e:
            logger.warning("LTP failed for %s: %s", ticker, e)

        # Fallback
        from live_data import fetch_live_quote
        q = fetch_live_quote(ticker)
        return q.get("price") or q.get("close") or 0.0

    # ── BaseBroker: market hours ─────────────────────────────────────
    def is_market_open(self) -> bool:
        try:
            import pytz
            now = datetime.now(pytz.timezone("Asia/Kolkata"))
        except ImportError:
            now = datetime.now()
        wd = now.weekday()
        if wd >= 5:
            return False
        t = now.hour * 60 + now.minute
        return 555 <= t <= 930  # 9:15 – 15:30

    # ── BaseBroker: cancel / square-off ──────────────────────────────
    def cancel_all_orders(self) -> int:
        try:
            orders = self._smart.orderBook()
            if not orders or not orders.get("data"):
                return 0
            count = 0
            for o in orders["data"]:
                if o.get("status") in ("open", "pending", "trigger pending"):
                    try:
                        self._smart.cancelOrder(o["orderid"], "NORMAL")
                        count += 1
                    except Exception:
                        pass
            return count
        except Exception:
            return 0

    def square_off_all(self) -> List[OrderResult]:
        results = []
        positions = self.get_positions()
        for ticker, pos in positions.items():
            ltp = self.get_ltp(ticker)
            if ltp > 0:
                results.append(self.sell(ticker, ltp, reason="Auto-sold (market closing)"))
        return results

    # ── Utility: refresh session ─────────────────────────────────────
    def refresh_session(self):
        """Call this if the session token expires (usually after 6-8 hours)."""
        import pyotp
        totp = pyotp.TOTP(self.totp_secret).now()
        login = self._smart.generateSession(self.client_id, self.password, totp)
        if login and login.get("status"):
            self._auth_token = login["data"]["jwtToken"]
            self._refresh = login["data"]["refreshToken"]
            logger.info("AngelOne session refreshed")
        else:
            logger.error("Session refresh failed: %s", login)
