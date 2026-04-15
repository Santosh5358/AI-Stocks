"""
Trading Strategy Backtester
============================

Simulates a probability-threshold strategy over historical data
using walk-forward model retraining to avoid lookahead bias.

Strategy rules (configurable):
    BUY   when P(UP) > buy_threshold   (default 0.65)
    SELL  when P(UP) < sell_threshold   (default 0.35)
    HOLD  otherwise

Metrics:
    - Total return (%)
    - Annualised return (%)
    - Sharpe ratio (annualised, risk-free = 0)
    - Max drawdown (%)
    - Win rate (% of profitable trades)
    - Profit factor
    - Number of trades
    - Average trade return
    - Longest winning / losing streak

Usage:
    python backtester.py --ticker AAPL
    python backtester.py --ticker AAPL --buy 0.60 --sell 0.40
    python backtester.py --tickers AAPL MSFT GOOGL
    python backtester.py --ticker AAPL --initial-capital 100000
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.preprocessing import StandardScaler

# ── Project imports ─────────────────────────────────────────────────
from data.pipeline import DataPipeline
from features.engineering import FeatureEngineer
from news.sentiment import NewsSentimentAnalyzer

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("backtester")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

TRADING_DAYS_PER_YEAR = 252


# ══════════════════════════════════════════════════════════════════════
#  DATA HELPERS
# ══════════════════════════════════════════════════════════════════════

def build_full_dataset(
    ticker: str,
    start: str = "2016-01-01",
    end: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build feature DataFrame for the full date range.
    Returns (df, feature_cols) where df has columns including
    Open, High, Low, Close, Volume, Target, and all features.
    """
    dp = DataPipeline(ticker, start=start, end=end)
    df = dp.run(horizon=1, mode="binary")

    earnings_df = pd.DataFrame()
    try:
        earnings_df = dp.fetch_earnings()
    except Exception:
        pass

    sentiment_df = NewsSentimentAnalyzer.generate_synthetic_sentiment(df.index)

    fe = FeatureEngineer(lag_days=5, rolling_windows=[5, 10, 20])
    df = fe.build(df, sentiment_df=sentiment_df, earnings_df=earnings_df)
    feature_cols = fe.get_feature_columns(df)

    return df, feature_cols


# ══════════════════════════════════════════════════════════════════════
#  LIGHTWEIGHT MODEL ENSEMBLE (for walk-forward retraining)
# ══════════════════════════════════════════════════════════════════════

class QuickEnsemble:
    """
    Fast 3-model ensemble (RF + XGB + GB) used inside the backtester.
    LSTM is excluded for speed – walk-forward retraining happens many
    times and LSTM training is slow.
    """

    def __init__(
        self,
        rf_params: Optional[Dict] = None,
        xgb_params: Optional[Dict] = None,
        gb_params: Optional[Dict] = None,
    ):
        self.rf_params = rf_params or {
            "n_estimators": 300, "max_depth": 10,
            "min_samples_split": 10, "min_samples_leaf": 5,
            "class_weight": "balanced", "random_state": 42, "n_jobs": -1,
        }
        self.xgb_params = xgb_params or {
            "n_estimators": 300, "max_depth": 6, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "reg_alpha": 1.0, "reg_lambda": 1.0,
            "min_child_weight": 10, "gamma": 1.0,
            "random_state": 42, "objective": "binary:logistic",
            "eval_metric": "logloss", "n_jobs": 1,
        }
        self.gb_params = gb_params or {
            "n_estimators": 200, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 0.8, "min_samples_split": 10,
            "min_samples_leaf": 5, "random_state": 42,
        }
        self.models_: Dict[str, Any] = {}
        self.scaler_: Optional[StandardScaler] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train all base models."""
        self.scaler_ = StandardScaler()
        X_s = self.scaler_.fit_transform(X_train)

        rf = RandomForestClassifier(**self.rf_params)
        rf.fit(X_s, y_train)
        self.models_["RandomForest"] = rf

        if _HAS_XGB:
            xgb_m = xgb.XGBClassifier(**self.xgb_params)
            xgb_m.fit(X_s, y_train)
            self.models_["XGBoost"] = xgb_m

        gb = GradientBoostingClassifier(**self.gb_params)
        gb.fit(X_s, y_train)
        self.models_["GradientBoosting"] = gb

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(UP) for each sample (averaged across models)."""
        X_s = self.scaler_.transform(X)
        probs = []
        for model in self.models_.values():
            probs.append(model.predict_proba(X_s)[:, 1])
        return np.mean(probs, axis=0)


# ══════════════════════════════════════════════════════════════════════
#  TRADE RECORD
# ══════════════════════════════════════════════════════════════════════

@dataclass
class Trade:
    """Record of a single completed round-trip trade."""
    entry_date: str
    entry_price: float
    exit_date: str
    exit_price: float
    direction: str          # "LONG"
    shares: float
    pnl: float
    pnl_pct: float
    holding_days: int


# ══════════════════════════════════════════════════════════════════════
#  BACKTESTER
# ══════════════════════════════════════════════════════════════════════

class Backtester:
    """
    Walk-forward backtester with probability-threshold trading strategy.

    Walk-forward approach:
        1. Use first `min_train_days` as initial training window.
        2. Retrain the ensemble every `retrain_every` trading days.
        3. On each day, the model generates P(UP tomorrow).
        4. Apply buy/sell/hold rules.
        5. Track portfolio value, trades, and daily returns.

    Position sizing: all-in (invest full capital on each BUY signal).
    No short selling by default; set `allow_short=True` to enable.
    """

    def __init__(
        self,
        buy_threshold: float = 0.65,
        sell_threshold: float = 0.35,
        initial_capital: float = 100_000.0,
        commission_pct: float = 0.001,      # 0.1% per trade (10 bps)
        min_train_days: int = 500,
        retrain_every: int = 63,            # ~quarterly retraining
        allow_short: bool = False,
    ):
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.min_train_days = min_train_days
        self.retrain_every = retrain_every
        self.allow_short = allow_short

        # State
        self.trades: List[Trade] = []
        self.daily_log: List[Dict] = []
        self.portfolio_values: List[float] = []
        self.metrics: Dict[str, Any] = {}

    def run(
        self,
        ticker: str = "AAPL",
        start: str = "2016-01-01",
        end: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full backtest.

        Parameters
        ----------
        ticker : stock symbol
        start  : data start date (extra history for training)
        end    : data end date

        Returns
        -------
        dict with: metrics, trades, daily_log, equity_curve
        """
        logger.info("=" * 78)
        logger.info("  BACKTESTER – %s", ticker)
        logger.info("  Strategy: BUY if P(UP)>%.2f, SELL if P(UP)<%.2f",
                     self.buy_threshold, self.sell_threshold)
        logger.info("  Capital: $%.0f  Commission: %.2f%%",
                     self.initial_capital, self.commission_pct * 100)
        logger.info("=" * 78)

        # ── 1. Build dataset ────────────────────────────────────────
        logger.info("\n[1/4] Building dataset for %s …", ticker)
        df, feature_cols = build_full_dataset(ticker, start, end)
        n_total = len(df)
        logger.info("  Dataset: %d trading days, %d features", n_total, len(feature_cols))

        if n_total < self.min_train_days + 60:
            raise ValueError(
                f"Not enough data: {n_total} rows, need at least "
                f"{self.min_train_days + 60}. Try an earlier start date."
            )

        X_all = df[feature_cols].values
        y_all = df["Target"].values.astype(int)
        closes = df["Close"].values.astype(float)
        dates = df.index

        # ── 2. Walk-forward simulation ──────────────────────────────
        logger.info("\n[2/4] Running walk-forward backtest …")
        logger.info("  Training window starts at day %d, retrain every %d days",
                     self.min_train_days, self.retrain_every)

        # Simulation state
        cash = self.initial_capital
        shares = 0.0
        position = "FLAT"           # FLAT or LONG
        entry_price = 0.0
        entry_date = ""
        entry_idx = 0

        ensemble = QuickEnsemble()
        last_train_day = -1
        days_since_train = self.retrain_every  # force initial train

        self.daily_log = []
        self.trades = []
        self.portfolio_values = []
        signals_count = {"BUY": 0, "SELL": 0, "HOLD": 0}

        test_start_idx = self.min_train_days
        total_test_days = n_total - test_start_idx
        log_interval = max(1, total_test_days // 20)

        for i in range(test_start_idx, n_total):
            today = dates[i]
            today_str = str(today.date()) if hasattr(today, 'date') else str(today)[:10]
            close_today = closes[i]

            # ── Retrain if needed ───────────────────────────────────
            if days_since_train >= self.retrain_every:
                train_X = X_all[:i]
                train_y = y_all[:i]
                ensemble.fit(train_X, train_y)
                last_train_day = i
                days_since_train = 0

            days_since_train += 1

            # ── Generate probability ────────────────────────────────
            X_today = X_all[i:i+1]
            prob_up = float(ensemble.predict_proba(X_today)[0])

            # ── Trading logic ───────────────────────────────────────
            signal = "HOLD"
            trade_action = None

            if prob_up > self.buy_threshold and position == "FLAT":
                # BUY
                signal = "BUY"
                commission = cash * self.commission_pct
                investable = cash - commission
                shares = investable / close_today
                cash = 0.0
                position = "LONG"
                entry_price = close_today
                entry_date = today_str
                entry_idx = i
                trade_action = "OPEN_LONG"

            elif prob_up < self.sell_threshold and position == "LONG":
                # SELL (close position)
                signal = "SELL"
                proceeds = shares * close_today
                commission = proceeds * self.commission_pct
                cash = proceeds - commission
                pnl = cash - self.initial_capital if not self.trades else (
                    cash - (self.trades[-1].exit_price * shares if self.trades else self.initial_capital)
                )

                # Record trade
                pnl_trade = (close_today - entry_price) * shares
                pnl_pct = (close_today - entry_price) / entry_price
                holding = i - entry_idx

                self.trades.append(Trade(
                    entry_date=entry_date,
                    entry_price=round(entry_price, 2),
                    exit_date=today_str,
                    exit_price=round(close_today, 2),
                    direction="LONG",
                    shares=round(shares, 4),
                    pnl=round(pnl_trade - commission, 2),
                    pnl_pct=round(pnl_pct * 100, 2),
                    holding_days=holding,
                ))

                shares = 0.0
                position = "FLAT"
                trade_action = "CLOSE_LONG"

            else:
                signal = "HOLD"

            signals_count[signal] += 1

            # ── Portfolio value ─────────────────────────────────────
            if position == "LONG":
                portfolio_value = shares * close_today
            else:
                portfolio_value = cash

            self.portfolio_values.append(portfolio_value)

            # ── Daily log ───────────────────────────────────────────
            actual = y_all[i] if i < n_total else None
            self.daily_log.append({
                "date": today_str,
                "close": round(close_today, 2),
                "prob_up": round(prob_up, 4),
                "signal": signal,
                "action": trade_action or "",
                "position": position,
                "portfolio_value": round(portfolio_value, 2),
                "actual_direction": "UP" if actual == 1 else "DOWN" if actual == 0 else "",
            })

            # Progress
            progress = i - test_start_idx
            if progress > 0 and progress % log_interval == 0:
                pct = progress / total_test_days * 100
                logger.info("  Progress: %d/%d (%.0f%%)  Portfolio: $%.0f",
                            progress, total_test_days, pct, portfolio_value)

        # ── Close any open position at end ──────────────────────────
        if position == "LONG" and shares > 0:
            final_close = closes[-1]
            proceeds = shares * final_close
            commission = proceeds * self.commission_pct
            cash = proceeds - commission

            pnl_trade = (final_close - entry_price) * shares
            pnl_pct = (final_close - entry_price) / entry_price

            self.trades.append(Trade(
                entry_date=entry_date,
                entry_price=round(entry_price, 2),
                exit_date=str(dates[-1].date()) if hasattr(dates[-1], 'date') else str(dates[-1])[:10],
                exit_price=round(final_close, 2),
                direction="LONG",
                shares=round(shares, 4),
                pnl=round(pnl_trade - commission, 2),
                pnl_pct=round(pnl_pct * 100, 2),
                holding_days=n_total - 1 - entry_idx,
            ))
            position = "FLAT"
            self.portfolio_values[-1] = cash

        logger.info("  Signals: BUY=%d  SELL=%d  HOLD=%d",
                     signals_count["BUY"], signals_count["SELL"], signals_count["HOLD"])

        # ── 3. Compute metrics ──────────────────────────────────────
        logger.info("\n[3/4] Computing performance metrics …")
        self.metrics = self._compute_metrics(ticker, dates[test_start_idx:])

        # ── 4. Generate report ──────────────────────────────────────
        logger.info("\n[4/4] Generating report …")
        report = self._generate_report(ticker, start, end or datetime.today().strftime("%Y-%m-%d"))

        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Report
        report_path = os.path.join(REPORTS_DIR, f"backtest_{ticker}_{timestamp}.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)

        # Trades CSV
        if self.trades:
            trades_df = pd.DataFrame([t.__dict__ for t in self.trades])
            trades_path = os.path.join(RESULTS_DIR, f"backtest_trades_{ticker}_{timestamp}.csv")
            trades_df.to_csv(trades_path, index=False)
            logger.info("  Trades saved -> %s", trades_path)

        # Daily log CSV
        daily_df = pd.DataFrame(self.daily_log)
        daily_path = os.path.join(RESULTS_DIR, f"backtest_daily_{ticker}_{timestamp}.csv")
        daily_df.to_csv(daily_path, index=False)

        # Equity curve CSV
        equity_df = pd.DataFrame({
            "date": [d["date"] for d in self.daily_log],
            "portfolio_value": self.portfolio_values,
        })
        equity_path = os.path.join(RESULTS_DIR, f"backtest_equity_{ticker}_{timestamp}.csv")
        equity_df.to_csv(equity_path, index=False)

        try:
            print(report)
        except UnicodeEncodeError:
            print(report.encode("ascii", errors="replace").decode("ascii"))

        logger.info("\n  Report saved -> %s", report_path)

        logger.info("\n" + "=" * 78)
        logger.info("  BACKTEST COMPLETE – %s", ticker)
        logger.info("=" * 78)

        return {
            "ticker": ticker,
            "metrics": self.metrics,
            "trades": self.trades,
            "daily_log": self.daily_log,
            "equity_curve": self.portfolio_values,
        }

    # ────────────────────────────────────────────────────────────────
    #  METRICS
    # ────────────────────────────────────────────────────────────────

    def _compute_metrics(
        self,
        ticker: str,
        dates: pd.DatetimeIndex,
    ) -> Dict[str, Any]:
        """Compute all backtest performance metrics."""
        equity = np.array(self.portfolio_values, dtype=float)
        n_days = len(equity)

        if n_days < 2:
            return {"error": "Not enough data to compute metrics"}

        # ── Total return ────────────────────────────────────────────
        total_return_pct = (equity[-1] / self.initial_capital - 1) * 100

        # ── Annualised return ───────────────────────────────────────
        years = n_days / TRADING_DAYS_PER_YEAR
        if years > 0 and equity[-1] > 0:
            annualised_return = ((equity[-1] / self.initial_capital) ** (1 / years) - 1) * 100
        else:
            annualised_return = 0.0

        # ── Daily returns ───────────────────────────────────────────
        daily_returns = np.diff(equity) / equity[:-1]
        daily_returns = np.nan_to_num(daily_returns, nan=0.0, posinf=0.0, neginf=0.0)

        # ── Sharpe ratio (annualised, rf=0) ─────────────────────────
        if len(daily_returns) > 1 and np.std(daily_returns) > 0:
            sharpe = (np.mean(daily_returns) / np.std(daily_returns)) * np.sqrt(TRADING_DAYS_PER_YEAR)
        else:
            sharpe = 0.0

        # ── Max drawdown ────────────────────────────────────────────
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak
        max_drawdown_pct = float(np.min(drawdown)) * 100

        # ── Max drawdown duration (days) ────────────────────────────
        in_drawdown = equity < peak
        if in_drawdown.any():
            dd_groups = np.diff(np.where(np.concatenate(([in_drawdown[0]],
                                                          in_drawdown[:-1] != in_drawdown[1:],
                                                          [True])))[0])
            dd_durations = dd_groups[::2] if in_drawdown[0] else dd_groups[1::2] if len(dd_groups) > 1 else [0]
            max_dd_duration = int(max(dd_durations)) if len(dd_durations) > 0 else 0
        else:
            max_dd_duration = 0

        # ── Trade-level metrics ─────────────────────────────────────
        n_trades = len(self.trades)
        if n_trades > 0:
            wins = [t for t in self.trades if t.pnl > 0]
            losses = [t for t in self.trades if t.pnl <= 0]
            n_wins = len(wins)
            n_losses = len(losses)
            win_rate = n_wins / n_trades * 100

            avg_trade_return = np.mean([t.pnl_pct for t in self.trades])
            avg_win = np.mean([t.pnl_pct for t in wins]) if wins else 0.0
            avg_loss = np.mean([t.pnl_pct for t in losses]) if losses else 0.0

            gross_profit = sum(t.pnl for t in wins) if wins else 0.0
            gross_loss = abs(sum(t.pnl for t in losses)) if losses else 0.001
            profit_factor = gross_profit / gross_loss

            avg_holding = np.mean([t.holding_days for t in self.trades])
            max_holding = max(t.holding_days for t in self.trades)
            min_holding = min(t.holding_days for t in self.trades)

            # Streaks
            outcomes = [1 if t.pnl > 0 else 0 for t in self.trades]
            max_win_streak = _max_streak(outcomes, 1)
            max_loss_streak = _max_streak(outcomes, 0)

            # Best / worst trade
            best_trade = max(self.trades, key=lambda t: t.pnl_pct)
            worst_trade = min(self.trades, key=lambda t: t.pnl_pct)
        else:
            win_rate = avg_trade_return = avg_win = avg_loss = 0.0
            profit_factor = 0.0
            n_wins = n_losses = 0
            avg_holding = max_holding = min_holding = 0
            max_win_streak = max_loss_streak = 0
            best_trade = worst_trade = None

        # ── Buy & hold comparison ───────────────────────────────────
        if len(self.daily_log) > 0:
            first_close = self.daily_log[0]["close"]
            last_close = self.daily_log[-1]["close"]
            buy_hold_return = (last_close / first_close - 1) * 100
        else:
            buy_hold_return = 0.0

        # ── Signal accuracy ─────────────────────────────────────────
        correct_signals = 0
        total_signals = 0
        for d in self.daily_log:
            if d["signal"] in ("BUY", "SELL"):
                total_signals += 1
                if d["signal"] == "BUY" and d["actual_direction"] == "UP":
                    correct_signals += 1
                elif d["signal"] == "SELL" and d["actual_direction"] == "DOWN":
                    correct_signals += 1
        signal_accuracy = (correct_signals / total_signals * 100) if total_signals > 0 else 0.0

        metrics = {
            # Core metrics
            "total_return_pct": round(total_return_pct, 2),
            "annualised_return_pct": round(annualised_return, 2),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "max_drawdown_duration_days": max_dd_duration,

            # Trade metrics
            "n_trades": n_trades,
            "win_rate_pct": round(win_rate, 2),
            "n_wins": n_wins,
            "n_losses": n_losses,
            "avg_trade_return_pct": round(avg_trade_return, 2),
            "avg_win_pct": round(avg_win, 2),
            "avg_loss_pct": round(avg_loss, 2),
            "profit_factor": round(profit_factor, 3),
            "avg_holding_days": round(avg_holding, 1),
            "max_holding_days": max_holding,
            "min_holding_days": min_holding,
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,

            # Comparison
            "buy_hold_return_pct": round(buy_hold_return, 2),
            "alpha_vs_buy_hold_pct": round(total_return_pct - buy_hold_return, 2),

            # Signal accuracy
            "signal_accuracy_pct": round(signal_accuracy, 2),
            "total_actionable_signals": total_signals,

            # Best / worst
            "best_trade_pct": round(best_trade.pnl_pct, 2) if best_trade else 0.0,
            "worst_trade_pct": round(worst_trade.pnl_pct, 2) if worst_trade else 0.0,

            # Portfolio
            "final_portfolio_value": round(equity[-1], 2),
            "initial_capital": self.initial_capital,
            "backtest_days": n_days,
            "backtest_years": round(years, 2),
        }

        return metrics

    # ────────────────────────────────────────────────────────────────
    #  REPORT
    # ────────────────────────────────────────────────────────────────

    def _generate_report(self, ticker: str, start: str, end: str) -> str:
        m = self.metrics
        lines: List[str] = []
        w = lines.append

        w("=" * 80)
        w("  BACKTEST REPORT")
        w(f"  {datetime.now().strftime('%A, %B %d, %Y  %H:%M:%S')}")
        w(f"  Ticker: {ticker}  |  Period: {start} to {end}")
        w("=" * 80)

        w("\n  STRATEGY PARAMETERS")
        w("  " + "-" * 50)
        w(f"     Buy threshold:     P(UP) > {self.buy_threshold:.2f}")
        w(f"     Sell threshold:    P(UP) < {self.sell_threshold:.2f}")
        w(f"     Initial capital:   ${self.initial_capital:,.0f}")
        w(f"     Commission:        {self.commission_pct * 100:.2f}%")
        w(f"     Retrain interval:  Every {self.retrain_every} trading days")
        w(f"     Min training size: {self.min_train_days} days")

        w("\n  PERFORMANCE SUMMARY")
        w("  " + "-" * 50)
        w(f"     Total Return:         {m['total_return_pct']:>+10.2f}%")
        w(f"     Annualised Return:    {m['annualised_return_pct']:>+10.2f}%")
        w(f"     Sharpe Ratio:         {m['sharpe_ratio']:>10.3f}")
        w(f"     Max Drawdown:         {m['max_drawdown_pct']:>10.2f}%")
        w(f"     Max DD Duration:      {m['max_drawdown_duration_days']:>10d} days")
        w(f"     Final Portfolio:      ${m['final_portfolio_value']:>12,.2f}")

        w("\n  TRADE STATISTICS")
        w("  " + "-" * 50)
        w(f"     Total Trades:         {m['n_trades']:>10d}")
        w(f"     Win Rate:             {m['win_rate_pct']:>10.2f}%")
        w(f"     Wins / Losses:        {m['n_wins']:>5d} / {m['n_losses']:<5d}")
        w(f"     Avg Trade Return:     {m['avg_trade_return_pct']:>+10.2f}%")
        w(f"     Avg Win:              {m['avg_win_pct']:>+10.2f}%")
        w(f"     Avg Loss:             {m['avg_loss_pct']:>+10.2f}%")
        w(f"     Profit Factor:        {m['profit_factor']:>10.3f}")
        w(f"     Best Trade:           {m['best_trade_pct']:>+10.2f}%")
        w(f"     Worst Trade:          {m['worst_trade_pct']:>+10.2f}%")

        w("\n  HOLDING PERIODS")
        w("  " + "-" * 50)
        w(f"     Average:              {m['avg_holding_days']:>10.1f} days")
        w(f"     Longest:              {m['max_holding_days']:>10d} days")
        w(f"     Shortest:             {m['min_holding_days']:>10d} days")

        w("\n  STREAKS")
        w("  " + "-" * 50)
        w(f"     Max Win Streak:       {m['max_win_streak']:>10d}")
        w(f"     Max Loss Streak:      {m['max_loss_streak']:>10d}")

        w("\n  SIGNAL QUALITY")
        w("  " + "-" * 50)
        w(f"     Signal Accuracy:      {m['signal_accuracy_pct']:>10.2f}%")
        w(f"     Actionable Signals:   {m['total_actionable_signals']:>10d}")

        w("\n  BENCHMARK COMPARISON")
        w("  " + "-" * 50)
        w(f"     Strategy Return:      {m['total_return_pct']:>+10.2f}%")
        w(f"     Buy & Hold Return:    {m['buy_hold_return_pct']:>+10.2f}%")
        w(f"     Alpha (vs B&H):       {m['alpha_vs_buy_hold_pct']:>+10.2f}%")

        w(f"\n  Backtest period: {m['backtest_days']} trading days ({m['backtest_years']} years)")

        # ── Trade Log (first 20 + last 10) ──────────────────────────
        if self.trades:
            w("\n  TRADE LOG (showing first 20 and last 10)")
            w("  " + "-" * 50)
            w(f"     {'#':>4}  {'Entry Date':>12}  {'Entry':>8}  {'Exit Date':>12}  "
              f"{'Exit':>8}  {'P&L%':>8}  {'Days':>5}")
            w("     " + "-" * 70)

            show_trades = self.trades[:20]
            if len(self.trades) > 30:
                show_trades += [None]  # separator
                show_trades += self.trades[-10:]
            elif len(self.trades) > 20:
                show_trades = self.trades

            for idx, t in enumerate(show_trades):
                if t is None:
                    w(f"     {'...':>4}  {'':>12}  {'':>8}  {'':>12}  {'':>8}  {'':>8}  {'':>5}")
                    continue
                actual_idx = self.trades.index(t) + 1
                marker = " W" if t.pnl > 0 else " L"
                w(f"     {actual_idx:>4}  {t.entry_date:>12}  ${t.entry_price:>7.2f}  "
                  f"{t.exit_date:>12}  ${t.exit_price:>7.2f}  {t.pnl_pct:>+7.2f}%  {t.holding_days:>5d}{marker}")

        # ── Monthly returns ─────────────────────────────────────────
        if len(self.daily_log) > 30:
            w("\n  MONTHLY RETURNS")
            w("  " + "-" * 50)
            monthly = self._compute_monthly_returns()
            if monthly:
                years_seen = sorted(set(m_key[0] for m_key in monthly.keys()))
                month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                header = f"     {'Year':>6}  " + "  ".join(f"{mn:>6}" for mn in month_names) + f"  {'Total':>7}"
                w(header)
                w("     " + "-" * (8 + 13 * 7))

                for yr in years_seen:
                    row_vals = []
                    yr_total = 0.0
                    for mo in range(1, 13):
                        val = monthly.get((yr, mo), None)
                        if val is not None:
                            row_vals.append(f"{val:>+6.1f}%")
                            yr_total += val
                        else:
                            row_vals.append(f"{'--':>6} ")
                    w(f"     {yr:>6}  " + "  ".join(row_vals) + f"  {yr_total:>+6.1f}%")

        w("\n" + "=" * 80)
        w("")

        return "\n".join(lines)

    def _compute_monthly_returns(self) -> Dict[Tuple[int, int], float]:
        """Compute monthly portfolio returns."""
        if not self.daily_log:
            return {}

        monthly: Dict[Tuple[int, int], float] = {}
        prev_value = self.initial_capital

        for entry in self.daily_log:
            dt = datetime.strptime(entry["date"], "%Y-%m-%d")
            key = (dt.year, dt.month)
            pv = entry["portfolio_value"]

            if key not in monthly:
                # Start of new month – compute return for previous month
                monthly[key] = 0.0

        # More accurate: group by month and compute return
        daily_df = pd.DataFrame(self.daily_log)
        daily_df["date"] = pd.to_datetime(daily_df["date"])
        daily_df.set_index("date", inplace=True)

        monthly_last = daily_df["portfolio_value"].resample("ME").last().dropna()
        monthly_first = daily_df["portfolio_value"].resample("MS").first().dropna()

        # Add initial capital as the "previous" for the first month
        result = {}
        prev = self.initial_capital
        for dt_idx, val in monthly_last.items():
            yr, mo = dt_idx.year, dt_idx.month
            ret = (val / prev - 1) * 100 if prev > 0 else 0.0
            result[(yr, mo)] = round(ret, 1)
            prev = val

        return result


# ══════════════════════════════════════════════════════════════════════
#  MULTI-TICKER BACKTEST
# ══════════════════════════════════════════════════════════════════════

def run_multi_backtest(
    tickers: List[str],
    buy_threshold: float = 0.65,
    sell_threshold: float = 0.35,
    initial_capital: float = 100_000.0,
    start: str = "2016-01-01",
) -> pd.DataFrame:
    """
    Run backtests for multiple tickers and produce a comparison table.
    """
    logger.info("=" * 78)
    logger.info("  MULTI-TICKER BACKTEST – %d stocks", len(tickers))
    logger.info("=" * 78)

    results = []
    for t in tickers:
        logger.info("\n  --- %s ---", t)
        try:
            bt = Backtester(
                buy_threshold=buy_threshold,
                sell_threshold=sell_threshold,
                initial_capital=initial_capital,
            )
            res = bt.run(ticker=t, start=start)
            m = res["metrics"]
            m["ticker"] = t
            results.append(m)
        except Exception as exc:
            logger.error("  Failed for %s: %s", t, exc)

    if not results:
        logger.error("  No successful backtests.")
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # Reorder columns for readability
    cols_order = [
        "ticker", "total_return_pct", "annualised_return_pct",
        "sharpe_ratio", "max_drawdown_pct", "win_rate_pct",
        "n_trades", "profit_factor", "buy_hold_return_pct",
        "alpha_vs_buy_hold_pct",
    ]
    existing = [c for c in cols_order if c in df.columns]
    df = df[existing + [c for c in df.columns if c not in existing]]

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULTS_DIR, f"backtest_multi_{timestamp}.csv")
    df.to_csv(path, index=False)

    # Print summary
    print("\n" + "=" * 80)
    print("  MULTI-TICKER BACKTEST COMPARISON")
    print("=" * 80)
    summary_cols = [
        "ticker", "total_return_pct", "sharpe_ratio",
        "max_drawdown_pct", "win_rate_pct", "n_trades",
        "profit_factor", "buy_hold_return_pct", "alpha_vs_buy_hold_pct",
    ]
    summary_cols = [c for c in summary_cols if c in df.columns]
    print(df[summary_cols].to_string(index=False))
    print("=" * 80)

    logger.info("  Comparison saved -> %s", path)
    return df


# ══════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════

def _max_streak(outcomes: List[int], target: int) -> int:
    """Maximum consecutive occurrences of `target` in list."""
    max_s = 0
    current = 0
    for o in outcomes:
        if o == target:
            current += 1
            max_s = max(max_s, current)
        else:
            current = 0
    return max_s


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Backtest trading strategy based on ML probability predictions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python backtester.py --ticker AAPL
  python backtester.py --ticker AAPL --buy 0.60 --sell 0.40
  python backtester.py --tickers AAPL MSFT GOOGL NVDA
  python backtester.py --ticker AAPL --capital 50000 --start 2014-01-01
        """,
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--ticker", type=str, help="Single ticker to backtest")
    grp.add_argument("--tickers", nargs="+", help="Multiple tickers")

    parser.add_argument("--buy", type=float, default=0.65,
                        help="Buy threshold for P(UP) (default: 0.65)")
    parser.add_argument("--sell", type=float, default=0.35,
                        help="Sell threshold for P(UP) (default: 0.35)")
    parser.add_argument("--capital", type=float, default=100_000,
                        help="Initial capital (default: 100000)")
    parser.add_argument("--commission", type=float, default=0.001,
                        help="Commission per trade as fraction (default: 0.001)")
    parser.add_argument("--start", default="2016-01-01",
                        help="Data start date (default: 2016-01-01)")
    parser.add_argument("--retrain", type=int, default=63,
                        help="Retrain ensemble every N days (default: 63)")
    parser.add_argument("--min-train", type=int, default=500,
                        help="Min training days before backtest starts (default: 500)")

    args = parser.parse_args()

    if args.tickers:
        run_multi_backtest(
            tickers=args.tickers,
            buy_threshold=args.buy,
            sell_threshold=args.sell,
            initial_capital=args.capital,
            start=args.start,
        )
    else:
        bt = Backtester(
            buy_threshold=args.buy,
            sell_threshold=args.sell,
            initial_capital=args.capital,
            commission_pct=args.commission,
            min_train_days=args.min_train,
            retrain_every=args.retrain,
        )
        bt.run(ticker=args.ticker, start=args.start)


if __name__ == "__main__":
    main()
