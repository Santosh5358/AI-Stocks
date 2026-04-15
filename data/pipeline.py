"""
Data pipeline for fetching and processing historical stock price data.
Supports single-ticker and multi-ticker batch operations, earnings data,
caching, cleaning, labelling (binary UP/DOWN or 3-class BUY/HOLD/SELL),
and time-series-aware splitting.
"""

import os
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class DataPipeline:
    """Handles data fetching, caching, cleaning, labelling, and splitting."""

    CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache")

    def __init__(self, ticker: str, start: str = "2018-01-01", end: Optional[str] = None):
        self.ticker = ticker.upper()
        self.start = start
        # +1 day because yfinance treats 'end' as exclusive
        self.end = end or (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")
        os.makedirs(self.CACHE_DIR, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Fetching – single ticker OHLCV
    # ------------------------------------------------------------------ #
    def fetch(self, use_cache: bool = True) -> pd.DataFrame:
        """Download OHLCV data from Yahoo Finance (with local parquet cache)."""
        cache_path = os.path.join(
            self.CACHE_DIR, f"{self.ticker}_{self.start}_{self.end}.parquet"
        )
        if use_cache and os.path.exists(cache_path):
            logger.info("Loading cached data for %s", self.ticker)
            return pd.read_parquet(cache_path)

        logger.info("Downloading %s from %s to %s …", self.ticker, self.start, self.end)
        df = yf.download(self.ticker, start=self.start, end=self.end, auto_adjust=True)
        if df.empty:
            raise ValueError(f"No data returned for {self.ticker}")

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index.name = "Date"
        df.to_parquet(cache_path)
        logger.info("Cached %d rows for %s", len(df), self.ticker)
        return df

    # ------------------------------------------------------------------ #
    #  Fetching – batch (many tickers)
    # ------------------------------------------------------------------ #
    @classmethod
    def fetch_multiple(
        cls,
        tickers: List[str],
        start: str = "2018-01-01",
        end: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """Fetch OHLCV for a universe of tickers. Returns {ticker: DataFrame}."""
        data: Dict[str, pd.DataFrame] = {}
        for t in tickers:
            try:
                dp = cls(t, start=start, end=end)
                df = dp.fetch(use_cache=use_cache)
                data[t.upper()] = df
            except Exception as exc:
                logger.warning("Skipping %s: %s", t, exc)
        logger.info("Fetched data for %d / %d tickers", len(data), len(tickers))
        return data

    # ------------------------------------------------------------------ #
    #  Earnings data
    # ------------------------------------------------------------------ #
    def fetch_earnings(self) -> pd.DataFrame:
        """
        Fetch historical earnings dates and surprise data via yfinance.
        Returns DataFrame indexed by Date with EPS_Estimate, EPS_Actual,
        Surprise, Surprise_Pct columns.
        """
        cache_path = os.path.join(self.CACHE_DIR, f"{self.ticker}_earnings.parquet")
        if os.path.exists(cache_path):
            logger.info("Loading cached earnings for %s", self.ticker)
            return pd.read_parquet(cache_path)

        logger.info("Fetching earnings data for %s …", self.ticker)
        stock = yf.Ticker(self.ticker)
        earnings_df = pd.DataFrame()
        try:
            ed = stock.earnings_dates
            if ed is not None and not ed.empty:
                earnings_df = ed.copy()
                earnings_df.index.name = "Date"
                earnings_df = earnings_df.reset_index()
                earnings_df["Date"] = pd.to_datetime(
                    earnings_df["Date"]
                ).dt.tz_localize(None)
                col_map = {}
                for c in earnings_df.columns:
                    cl = c.lower()
                    if "eps estimate" in cl or "estimate" in cl:
                        col_map[c] = "EPS_Estimate"
                    elif "reported" in cl or "actual" in cl:
                        col_map[c] = "EPS_Actual"
                    elif "surprise" in cl and "%" in cl:
                        col_map[c] = "Surprise_Pct"
                    elif "surprise" in cl:
                        col_map[c] = "Surprise"
                earnings_df.rename(columns=col_map, inplace=True)
                for col in ["EPS_Estimate", "EPS_Actual", "Surprise", "Surprise_Pct"]:
                    if col not in earnings_df.columns:
                        earnings_df[col] = np.nan
                earnings_df = earnings_df[
                    ["Date", "EPS_Estimate", "EPS_Actual", "Surprise", "Surprise_Pct"]
                ]
                earnings_df.set_index("Date", inplace=True)
                earnings_df.sort_index(inplace=True)
                earnings_df.to_parquet(cache_path)
                logger.info("Cached %d earnings records for %s",
                            len(earnings_df), self.ticker)
        except Exception as exc:
            logger.warning("Could not fetch earnings for %s: %s", self.ticker, exc)
        return earnings_df

    # ------------------------------------------------------------------ #
    #  Stock info (lightweight fundamentals)
    # ------------------------------------------------------------------ #
    def fetch_info(self) -> Dict:
        """Return yfinance .info dict for a ticker."""
        try:
            return yf.Ticker(self.ticker).info or {}
        except Exception as exc:
            logger.warning("Info fetch failed for %s: %s", self.ticker, exc)
            return {}

    # ------------------------------------------------------------------ #
    #  Cleaning
    # ------------------------------------------------------------------ #
    @staticmethod
    def clean(df: pd.DataFrame) -> pd.DataFrame:
        """Sort by date, forward-fill, drop remaining NaNs, title-case cols."""
        df = df.copy()
        df.sort_index(inplace=True)
        df.ffill(inplace=True)
        df.dropna(inplace=True)
        df.columns = [c.strip().title() for c in df.columns]
        return df

    # ------------------------------------------------------------------ #
    #  Labelling – binary UP / DOWN  (target ∈ {0, 1})
    # ------------------------------------------------------------------ #
    @staticmethod
    def add_target(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
        df = df.copy()
        df["Future_Close"] = df["Close"].shift(-horizon)
        df["Target"] = (df["Future_Close"] > df["Close"]).astype(int)
        df.drop(columns=["Future_Close"], inplace=True)
        df.dropna(subset=["Target"], inplace=True)
        df["Target"] = df["Target"].astype(int)
        return df

    # ------------------------------------------------------------------ #
    #  Labelling – 3-class BUY / HOLD / SELL  (target ∈ {0, 1, 2})
    # ------------------------------------------------------------------ #
    @staticmethod
    def add_target_3class(
        df: pd.DataFrame,
        horizon: int = 1,
        buy_threshold: float = 0.01,
        sell_threshold: float = -0.01,
    ) -> pd.DataFrame:
        """
        0 = SELL  (forward return < sell_threshold)
        1 = HOLD  (between thresholds)
        2 = BUY   (forward return > buy_threshold)
        """
        df = df.copy()
        df["Future_Close"] = df["Close"].shift(-horizon)
        df["Forward_Return"] = (df["Future_Close"] - df["Close"]) / df["Close"]
        conditions = [
            df["Forward_Return"] > buy_threshold,
            df["Forward_Return"] < sell_threshold,
        ]
        choices = [2, 0]
        df["Target"] = np.select(conditions, choices, default=1)
        df.drop(columns=["Future_Close", "Forward_Return"], inplace=True)
        df.dropna(subset=["Target"], inplace=True)
        df["Target"] = df["Target"].astype(int)
        return df

    # ------------------------------------------------------------------ #
    #  Train / Val / Test splitting
    # ------------------------------------------------------------------ #
    @staticmethod
    def split(
        df: pd.DataFrame,
        test_ratio: float = 0.2,
        val_ratio: float = 0.1,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Time-series aware split (no shuffling)."""
        n = len(df)
        test_size = int(n * test_ratio)
        val_size = int(n * val_ratio)
        train_size = n - test_size - val_size
        train = df.iloc[:train_size].copy()
        val = df.iloc[train_size : train_size + val_size].copy()
        test = df.iloc[train_size + val_size :].copy()
        logger.info("Split -> train: %d  val: %d  test: %d",
                     len(train), len(val), len(test))
        return train, val, test

    # ------------------------------------------------------------------ #
    #  Convenience – full single-ticker pipeline
    # ------------------------------------------------------------------ #
    def run(
        self,
        use_cache: bool = True,
        horizon: int = 1,
        mode: str = "binary",
        buy_threshold: float = 0.01,
        sell_threshold: float = -0.01,
    ) -> pd.DataFrame:
        """
        Full pipeline: fetch → clean → label.
        mode: "binary" (0/1) or "3class" (SELL=0/HOLD=1/BUY=2).
        """
        df = self.fetch(use_cache=use_cache)
        df = self.clean(df)
        if mode == "3class":
            df = self.add_target_3class(df, horizon=horizon,
                                        buy_threshold=buy_threshold,
                                        sell_threshold=sell_threshold)
        else:
            df = self.add_target(df, horizon=horizon)
        return df
