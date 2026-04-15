"""
Broker Abstraction Layer
========================
Defines a common interface (`BaseBroker`) that every broker — paper or real — must implement.

To switch from paper trading to real trading (e.g. AngelOne), you simply swap
the broker instance.  Every function in the dashboard calls the broker through
this interface, so **zero dashboard code changes** are needed when you go live.

Usage:
    from broker_paper import PaperBroker
    broker = PaperBroker(capital=100_000)

    # Later, switch to real money:
    from broker_angelone import AngelOneBroker
    broker = AngelOneBroker()
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Dict, Any


# ── Data classes for standardised responses ──────────────────────────

@dataclass
class OrderResult:
    """Returned by every buy/sell call."""
    success: bool
    order_id: str           # broker order id (or internal id for paper)
    ticker: str
    side: str               # "BUY" or "SELL"
    shares: int
    price: float            # fill price
    fees: float
    net_cost: float         # total cash impact (cost+fees for buy, proceeds-fees for sell)
    message: str            # human-readable status
    raw: Dict[str, Any] = None   # broker-specific raw response (for debugging)

    def __post_init__(self):
        if self.raw is None:
            self.raw = {}


@dataclass
class Position:
    """One open holding."""
    ticker: str
    shares: int
    avg_price: float
    current_price: float
    cost: float
    market_value: float
    pnl: float
    pnl_pct: float
    buy_date: str
    peak_price: float = 0.0
    buy_fees: float = 0.0


@dataclass
class AccountInfo:
    """Snapshot of the account."""
    capital: float          # starting capital
    cash: float             # available cash / margin
    invested: float         # total cost of open positions
    market_value: float     # total current value of positions
    total_value: float      # cash + market_value
    total_pnl: float
    total_pnl_pct: float


# ── Abstract Broker Interface ────────────────────────────────────────

class BaseBroker(ABC):
    """
    Every broker adapter (Paper, AngelOne, Zerodha, etc.) must implement
    these methods.  The dashboard only talks to this interface.
    """

    # ── Account ──────────────────────────────────────────────────────
    @abstractmethod
    def get_account(self) -> AccountInfo:
        """Return current account snapshot."""
        ...

    @abstractmethod
    def get_positions(self) -> Dict[str, Position]:
        """Return dict of {ticker: Position} for all open holdings."""
        ...

    @abstractmethod
    def get_closed_trades(self) -> List[Dict[str, Any]]:
        """Return list of completed trade dicts (newest first)."""
        ...

    # ── Orders ───────────────────────────────────────────────────────
    @abstractmethod
    def buy(self, ticker: str, price: float,
            allocation_pct: float = 0.10) -> OrderResult:
        """
        Place a BUY order.
        - `price`: limit / current price
        - `allocation_pct`: fraction of available cash to spend
        Returns OrderResult.
        """
        ...

    @abstractmethod
    def sell(self, ticker: str, price: float,
             reason: str = "MANUAL") -> OrderResult:
        """
        Sell entire position in `ticker` at `price`.
        Returns OrderResult.
        """
        ...

    # ── Live Price ───────────────────────────────────────────────────
    @abstractmethod
    def get_ltp(self, ticker: str) -> float:
        """Return last traded price for a ticker."""
        ...

    # ── Utilities ────────────────────────────────────────────────────
    @abstractmethod
    def is_market_open(self) -> bool:
        """Check if the exchange is currently open for trading."""
        ...

    @property
    @abstractmethod
    def mode(self) -> str:
        """Return 'PAPER' or 'LIVE' so the UI can show warnings."""
        ...

    @abstractmethod
    def cancel_all_orders(self) -> int:
        """Cancel all pending orders. Returns count cancelled."""
        ...

    @abstractmethod
    def square_off_all(self) -> List[OrderResult]:
        """Sell every open position (used for EOD square-off)."""
        ...
