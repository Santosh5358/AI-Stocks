"""
Central configuration for the stock recommendation system.
"""

from dataclasses import dataclass, field
from typing import List, Optional


# Default stock universe for screening (Indian NSE stocks)
DEFAULT_UNIVERSE: List[str] = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "SWIGGY.NS", "HINDCOPPER.NS", 
    "ICICIBANK.NS","BHARTIARTL.NS", "SBIN.NS", "LICI.NS", "ITC.NS", 
    "HINDUNILVR.NS","LT.NS", "BAJFINANCE.NS", "HCLTECH.NS", "MARUTI.NS", "TATAMOTORS.NS",
    "SUNPHARMA.NS", "KOTAKBANK.NS", "TITAN.NS", "AXISBANK.NS", "WIPRO.NS",
    "INFY.NS"
]


@dataclass
class Config:
    # ── Data ──────────────────────────────────────────────────────────
    ticker: str = "RELIANCE.NS"
    universe: List[str] = field(default_factory=lambda: DEFAULT_UNIVERSE)
    start_date: str = "2018-01-01"
    end_date: Optional[str] = None
    prediction_horizon: int = 1

    # ── Target Mode ───────────────────────────────────────────────────
    mode: str = "3class"            # "binary" or "3class"
    buy_threshold: float = 0.01     # forward return > 1% → BUY
    sell_threshold: float = -0.01   # forward return < -1% → SELL

    # ── Feature Engineering ───────────────────────────────────────────
    lag_days: int = 5
    rolling_windows: List[int] = field(default_factory=lambda: [5, 10, 20])

    # ── Train / Test Split ────────────────────────────────────────────
    test_ratio: float = 0.20
    val_ratio: float = 0.10

    # ── RandomForest ──────────────────────────────────────────────────
    rf_n_estimators: int = 500
    rf_max_depth: int = 12
    rf_min_samples_split: int = 10
    rf_min_samples_leaf: int = 5

    # ── XGBoost ───────────────────────────────────────────────────────
    xgb_n_estimators: int = 500
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8

    # ── LSTM ──────────────────────────────────────────────────────────
    lstm_seq_len: int = 10
    lstm_hidden_dim: int = 128
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.3
    lstm_lr: float = 1e-3
    lstm_epochs: int = 50
    lstm_batch_size: int = 64
    lstm_patience: int = 8

    # ── Sentiment ─────────────────────────────────────────────────────
    use_sentiment: bool = False
    use_synthetic_sentiment: bool = True
    finbert_device: int = -1

    # ── Recommendation ────────────────────────────────────────────────
    rec_buy_threshold: float = 0.2   # ensemble score > 0.2 → BUY
    rec_sell_threshold: float = -0.2 # ensemble score < -0.2 → SELL
    top_n: int = 10

    # ── Backtest ──────────────────────────────────────────────────────
    initial_capital: float = 100_000.0


# Singleton
cfg = Config()
