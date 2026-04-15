"""
Feature engineering module.
Computes technical indicators (ta library), volume & volatility features,
lag/rolling statistics, calendar features, earnings features, and merges
sentiment signals. All features target next-day stock recommendation.
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Builds the full feature matrix from OHLCV + optional external data."""

    def __init__(self, lag_days: int = 5, rolling_windows: Optional[List[int]] = None):
        self.lag_days = lag_days
        self.rolling_windows = rolling_windows or [5, 10, 20]

    # ================================================================== #
    #  1. Technical Indicators
    # ================================================================== #
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # --- Trend ---
        df["SMA_10"] = ta.trend.sma_indicator(df["Close"], window=10)
        df["SMA_20"] = ta.trend.sma_indicator(df["Close"], window=20)
        df["SMA_50"] = ta.trend.sma_indicator(df["Close"], window=50)
        df["EMA_10"] = ta.trend.ema_indicator(df["Close"], window=10)
        df["EMA_20"] = ta.trend.ema_indicator(df["Close"], window=20)
        df["MACD"] = ta.trend.macd_diff(df["Close"])
        df["ADX"] = ta.trend.adx(df["High"], df["Low"], df["Close"])
        df["CCI"] = ta.trend.cci(df["High"], df["Low"], df["Close"])
        df["Aroon_Up"] = ta.trend.aroon_up(df["High"], df["Low"])
        df["Aroon_Down"] = ta.trend.aroon_down(df["High"], df["Low"])

        # --- Momentum ---
        df["RSI"] = ta.momentum.rsi(df["Close"])
        df["Stoch_K"] = ta.momentum.stoch(df["High"], df["Low"], df["Close"])
        df["Stoch_D"] = ta.momentum.stoch_signal(df["High"], df["Low"], df["Close"])
        df["Williams_R"] = ta.momentum.williams_r(df["High"], df["Low"], df["Close"])
        df["ROC"] = ta.momentum.roc(df["Close"])
        df["TSI"] = ta.momentum.tsi(df["Close"])
        df["Ultimate_Osc"] = ta.momentum.ultimate_oscillator(
            df["High"], df["Low"], df["Close"]
        )

        # --- Volatility ---
        bb = ta.volatility.BollingerBands(df["Close"])
        df["BB_High"] = bb.bollinger_hband()
        df["BB_Low"] = bb.bollinger_lband()
        df["BB_Width"] = bb.bollinger_wband()
        df["BB_Pct"] = bb.bollinger_pband()
        df["ATR"] = ta.volatility.average_true_range(df["High"], df["Low"], df["Close"])
        kc = ta.volatility.KeltnerChannel(df["High"], df["Low"], df["Close"])
        df["KC_High"] = kc.keltner_channel_hband()
        df["KC_Low"] = kc.keltner_channel_lband()
        dc = ta.volatility.DonchianChannel(df["High"], df["Low"], df["Close"])
        df["DC_High"] = dc.donchian_channel_hband()
        df["DC_Low"] = dc.donchian_channel_lband()

        # --- Volume ---
        df["OBV"] = ta.volume.on_balance_volume(df["Close"], df["Volume"])
        df["VWAP"] = ta.volume.volume_weighted_average_price(
            df["High"], df["Low"], df["Close"], df["Volume"]
        )
        df["MFI"] = ta.volume.money_flow_index(
            df["High"], df["Low"], df["Close"], df["Volume"]
        )
        df["ADI"] = ta.volume.acc_dist_index(
            df["High"], df["Low"], df["Close"], df["Volume"]
        )
        df["CMF"] = ta.volume.chaikin_money_flow(
            df["High"], df["Low"], df["Close"], df["Volume"]
        )
        df["Force_Index"] = ta.volume.force_index(df["Close"], df["Volume"])

        logger.info("Added technical indicator columns")
        return df

    # ================================================================== #
    #  2. Volume Features
    # ================================================================== #
    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume profile, relative volume, and volume momentum."""
        df = df.copy()

        # Relative volume (today vs N-day average)
        for w in self.rolling_windows:
            avg_vol = df["Volume"].rolling(w).mean()
            df[f"Rel_Volume_{w}"] = df["Volume"] / avg_vol.replace(0, np.nan)

        # Volume rate of change
        df["Volume_ROC_5"] = df["Volume"].pct_change(5)
        df["Volume_ROC_10"] = df["Volume"].pct_change(10)

        # Volume–price divergence (price up but volume down, etc.)
        df["Vol_Price_Corr_10"] = (
            df["Close"].pct_change()
            .rolling(10)
            .corr(df["Volume"].pct_change())
        )

        # Volume-weighted close distance from VWAP
        if "VWAP" in df.columns:
            df["Close_VWAP_Pct"] = (df["Close"] - df["VWAP"]) / df["VWAP"]

        # Up-volume / down-volume ratio (10-day)
        close_chg = df["Close"].diff()
        up_vol = df["Volume"].where(close_chg > 0, 0).rolling(10).sum()
        dn_vol = df["Volume"].where(close_chg < 0, 0).rolling(10).sum()
        df["Up_Down_Vol_Ratio"] = up_vol / dn_vol.replace(0, np.nan)

        logger.info("Added volume features")
        return df

    # ================================================================== #
    #  3. Volatility Features
    # ================================================================== #
    def add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Realised, Garman-Klass, Parkinson, and other vol measures."""
        df = df.copy()

        # Realised (historical) volatility
        log_ret = np.log(df["Close"] / df["Close"].shift(1))
        for w in self.rolling_windows:
            df[f"Realised_Vol_{w}"] = log_ret.rolling(w).std() * np.sqrt(252)

        # Parkinson volatility
        hl_ratio = np.log(df["High"] / df["Low"])
        for w in self.rolling_windows:
            df[f"Parkinson_Vol_{w}"] = (
                np.sqrt(hl_ratio.pow(2).rolling(w).mean() / (4 * np.log(2))) * np.sqrt(252)
            )

        # Garman-Klass volatility
        log_hl = np.log(df["High"] / df["Low"]).pow(2)
        log_co = np.log(df["Close"] / df["Open"]).pow(2)
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        for w in self.rolling_windows:
            df[f"GK_Vol_{w}"] = np.sqrt(gk.rolling(w).mean() * 252)

        # ATR as % of price
        if "ATR" in df.columns:
            df["ATR_Pct"] = df["ATR"] / df["Close"]

        # Volatility ratio (short / long)
        if "Realised_Vol_5" in df.columns and "Realised_Vol_20" in df.columns:
            df["Vol_Ratio_5_20"] = (
                df["Realised_Vol_5"] /
                df["Realised_Vol_20"].replace(0, np.nan)
            )

        logger.info("Added volatility features")
        return df

    # ================================================================== #
    #  4. Price / Return / Lag Features
    # ================================================================== #
    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["Return"] = df["Close"].pct_change()
        df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))

        for i in range(1, self.lag_days + 1):
            df[f"Return_Lag_{i}"] = df["Return"].shift(i)
            df[f"Volume_Lag_{i}"] = df["Volume"].shift(i)

        for w in self.rolling_windows:
            df[f"Return_RollMean_{w}"] = df["Return"].rolling(w).mean()
            df[f"Return_RollStd_{w}"] = df["Return"].rolling(w).std()
            df[f"Volume_RollMean_{w}"] = df["Volume"].rolling(w).mean()
            df[f"Close_RollMean_{w}"] = df["Close"].rolling(w).mean()

        for w in self.rolling_windows:
            df[f"Close_Over_SMA_{w}"] = df["Close"] / df[f"Close_RollMean_{w}"]

        df["High_Low_Range"] = (df["High"] - df["Low"]) / df["Close"]
        df["Close_Open_Range"] = (df["Close"] - df["Open"]) / df["Open"]

        # Price gap (open vs previous close)
        df["Gap"] = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1)

        logger.info("Added price/return features")
        return df

    # ================================================================== #
    #  5. Calendar Features
    # ================================================================== #
    @staticmethod
    def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        idx = pd.DatetimeIndex(df.index)
        df["DayOfWeek"] = idx.dayofweek
        df["Month"] = idx.month
        df["Quarter"] = idx.quarter
        df["WeekOfYear"] = idx.isocalendar().week.values.astype(int)
        df["IsMonthStart"] = idx.is_month_start.astype(int)
        df["IsMonthEnd"] = idx.is_month_end.astype(int)
        logger.info("Added calendar features")
        return df

    # ================================================================== #
    #  6. Earnings Features
    # ================================================================== #
    @staticmethod
    def add_earnings_features(
        df: pd.DataFrame, earnings_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Merge earnings data and engineer:
        - Days_To_Earnings: signed distance to nearest earnings date
        - Last_Surprise_Pct: most-recent earnings surprise %
        - Earnings_Window: 1 if within ±5 days of an earnings date
        """
        df = df.copy()
        if earnings_df is None or earnings_df.empty:
            df["Days_To_Earnings"] = 0
            df["Last_Surprise_Pct"] = 0.0
            df["Earnings_Window"] = 0
            return df

        earn_dates = earnings_df.index.sort_values().unique()

        days_to = []
        last_surprise = []
        for dt in df.index:
            diffs = (earn_dates - dt).days
            future = diffs[diffs >= 0]
            past = diffs[diffs < 0]
            nearest = int(future.min()) if len(future) > 0 else (
                int(past.max()) if len(past) > 0 else 0
            )
            days_to.append(nearest)

            # Most recent past earnings surprise
            past_dates = earn_dates[earn_dates <= dt]
            if len(past_dates) > 0:
                last_earn = past_dates[-1]
                sp = earnings_df.loc[last_earn, "Surprise_Pct"]
                if isinstance(sp, pd.Series):
                    sp = sp.iloc[-1]
                last_surprise.append(float(sp) if pd.notna(sp) else 0.0)
            else:
                last_surprise.append(0.0)

        df["Days_To_Earnings"] = days_to
        df["Last_Surprise_Pct"] = last_surprise
        df["Earnings_Window"] = (df["Days_To_Earnings"].abs() <= 5).astype(int)

        logger.info("Added earnings features")
        return df

    # ================================================================== #
    #  7. Merge Sentiment
    # ================================================================== #
    @staticmethod
    def merge_sentiment(
        df: pd.DataFrame, sentiment_df: Optional[pd.DataFrame]
    ) -> pd.DataFrame:
        df = df.copy()
        if sentiment_df is not None and not sentiment_df.empty:
            sentiment_df = sentiment_df[~sentiment_df.index.duplicated(keep="last")]
            df = df.join(sentiment_df, how="left")
            sent_cols = [c for c in sentiment_df.columns if c in df.columns]
            df[sent_cols] = df[sent_cols].ffill().fillna(0)
            logger.info("Merged %d sentiment columns", len(sent_cols))
        return df

    # ================================================================== #
    #  Full Pipeline
    # ================================================================== #
    def build(
        self,
        df: pd.DataFrame,
        sentiment_df: Optional[pd.DataFrame] = None,
        earnings_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Run the complete feature engineering pipeline."""
        df = self.add_technical_indicators(df)
        df = self.add_volume_features(df)
        df = self.add_volatility_features(df)
        df = self.add_price_features(df)
        df = self.add_calendar_features(df)
        df = self.add_earnings_features(df, earnings_df)
        df = self.merge_sentiment(df, sentiment_df)

        initial_len = len(df)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        logger.info(
            "Feature matrix: %d rows (%d dropped), %d columns",
            len(df), initial_len - len(df), len(df.columns),
        )
        return df

    # ================================================================== #
    #  Helpers
    # ================================================================== #
    @staticmethod
    def get_feature_columns(df: pd.DataFrame) -> List[str]:
        """Return feature column names (everything except OHLCV + Target)."""
        exclude = {
            "Open", "High", "Low", "Close", "Volume", "Target", "Adj Close",
        }
        return [c for c in df.columns if c not in exclude]
