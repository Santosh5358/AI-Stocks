"""
pipeline/feature_engineering.py
================================
160+ features with intelligent selection and normalization.
Categories: Technical, Volume, Volatility, Momentum, Cross-Asset, Calendar,
            Sentiment, Derived (crossover signals, volume spikes, trend strength).
"""

from __future__ import annotations
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngine:
    """
    Builds a rich feature set and provides feature selection utilities.
    All features are computed in a strictly look-back manner (no future leak).
    """

    def __init__(self, include_sentiment: bool = False,
                 normalize: bool = False):
        self.include_sentiment = include_sentiment
        self.normalize = normalize
        self._feature_cols: List[str] = []
        self._scaler = None  # populated if normalize=True

    # ══════════════════════════════════════════════════════════════════
    #  TECHNICAL INDICATORS
    # ══════════════════════════════════════════════════════════════════

    @staticmethod
    def _add_trend_indicators(df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]

        # Simple Moving Averages + ratios
        for w in [5, 10, 20, 50, 100, 200]:
            sma = c.rolling(w).mean()
            df[f"SMA_{w}"] = sma
            df[f"Close_SMA_{w}_ratio"] = c / sma

        # SMA crossover signals
        df["SMA_5_20_cross"] = (df["SMA_5"] > df["SMA_20"]).astype(int)
        df["SMA_10_50_cross"] = (df["SMA_10"] > df["SMA_50"]).astype(int)
        df["SMA_50_200_cross"] = (df["SMA_50"] > df["SMA_200"]).astype(int)  # Golden cross

        # Exponential Moving Averages
        for w in [5, 12, 26, 50]:
            df[f"EMA_{w}"] = c.ewm(span=w, adjust=False).mean()

        # EMA crossover signals
        df["EMA_5_20_cross"] = (df["EMA_5"] > c.ewm(span=20, adjust=False).mean()).astype(int)
        df["EMA_12_26_cross"] = (df["EMA_12"] > df["EMA_26"]).astype(int)

        # SMA crossover signal strength (distance between MAs as % of price)
        df["SMA_5_20_strength"] = (df["SMA_5"] - df["SMA_20"]) / (c + 1e-10)
        df["SMA_50_200_strength"] = (df["SMA_50"] - df["SMA_200"]) / (c + 1e-10)

        # SMA crossover momentum (signal flipped recently)
        df["SMA_5_20_crossover_signal"] = df["SMA_5_20_cross"].diff().fillna(0)
        df["SMA_50_200_crossover_signal"] = df["SMA_50_200_cross"].diff().fillna(0)

        # MACD
        macd = df["EMA_12"] - df["EMA_26"]
        signal = macd.ewm(span=9, adjust=False).mean()
        df["MACD"] = macd
        df["MACD_Signal"] = signal
        df["MACD_Hist"] = macd - signal
        df["MACD_Hist_Diff"] = df["MACD_Hist"].diff()  # MACD histogram momentum

        # ADX (Average Directional Index)
        high, low, prev_close = df["High"], df["Low"], c.shift(1)
        plus_dm = (high - high.shift(1)).clip(lower=0)
        minus_dm = (low.shift(1) - low).clip(lower=0)
        # Zero out when the other is larger
        plus_dm[plus_dm < minus_dm] = 0
        minus_dm[minus_dm < plus_dm] = 0

        tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
        atr_14 = tr.rolling(14).mean()
        plus_di = 100 * plus_dm.rolling(14).mean() / (atr_14 + 1e-10)
        minus_di = 100 * minus_dm.rolling(14).mean() / (atr_14 + 1e-10)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        df["ADX"] = dx.rolling(14).mean()
        df["Plus_DI"] = plus_di
        df["Minus_DI"] = minus_di
        df["DI_Diff"] = plus_di - minus_di

        # Aroon
        df["Aroon_Up"] = df["High"].rolling(25).apply(lambda x: x.argmax() / 24 * 100, raw=True)
        df["Aroon_Down"] = df["Low"].rolling(25).apply(lambda x: x.argmin() / 24 * 100, raw=True)
        df["Aroon_Osc"] = df["Aroon_Up"] - df["Aroon_Down"]

        return df

    @staticmethod
    def _add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]

        # RSI (multiple periods)
        for period in [7, 14, 21]:
            delta = c.diff()
            gain = delta.clip(lower=0).rolling(period).mean()
            loss = (-delta.clip(upper=0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            df[f"RSI_{period}"] = 100 - 100 / (1 + rs)

        # RSI zones (overbought/oversold signal)
        df["RSI_14_Zone"] = np.select(
            [df["RSI_14"] < 30, df["RSI_14"] > 70],
            [-1, 1],
            default=0
        )

        # RSI divergence: price up but RSI down (bearish) or vice versa
        df["RSI_Divergence"] = np.sign(c.diff(5)) - np.sign(df["RSI_14"].diff(5))

        # Stochastic %K and %D
        for period in [14, 21]:
            lo = df["Low"].rolling(period).min()
            hi = df["High"].rolling(period).max()
            df[f"Stoch_K_{period}"] = 100 * (c - lo) / (hi - lo + 1e-10)
            df[f"Stoch_D_{period}"] = df[f"Stoch_K_{period}"].rolling(3).mean()

        # Stochastic cross signal (%K crossing %D)
        df["Stoch_Cross_14"] = (df["Stoch_K_14"] - df["Stoch_D_14"])
        df["Stoch_Cross_Signal_14"] = np.sign(df["Stoch_Cross_14"]).diff().fillna(0)

        # Williams %R
        hi14 = df["High"].rolling(14).max()
        lo14 = df["Low"].rolling(14).min()
        df["Williams_R"] = -100 * (hi14 - c) / (hi14 - lo14 + 1e-10)

        # ── Explicit Momentum (price - price_n) ─────────────────────
        for period in [5, 10, 20]:
            df[f"Momentum_{period}"] = c - c.shift(period)
            df[f"Momentum_Pct_{period}"] = (c - c.shift(period)) / (c.shift(period) + 1e-10)

        # Rate of Change (percentage)
        for period in [5, 10, 20]:
            df[f"ROC_{period}"] = c.pct_change(period) * 100

        # Momentum acceleration: change in momentum
        df["Momentum_Accel_5"] = df["Momentum_5"].diff()
        df["Momentum_Accel_10"] = df["Momentum_10"].diff()

        # Commodity Channel Index
        tp = (df["High"] + df["Low"] + c) / 3
        sma_tp = tp.rolling(20).mean()
        mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
        df["CCI"] = (tp - sma_tp) / (0.015 * mad + 1e-10)

        # Ultimate Oscillator
        h, l, prev_c = df["High"], df["Low"], c.shift(1)
        bp = c - pd.concat([l, prev_c], axis=1).min(axis=1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        avg7 = bp.rolling(7).sum() / (tr.rolling(7).sum() + 1e-10)
        avg14 = bp.rolling(14).sum() / (tr.rolling(14).sum() + 1e-10)
        avg28 = bp.rolling(28).sum() / (tr.rolling(28).sum() + 1e-10)
        df["UO"] = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7

        # True Strength Index
        mom = c.diff()
        smooth1 = mom.ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean()
        abs_smooth1 = mom.abs().ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean()
        df["TSI"] = 100 * smooth1 / (abs_smooth1 + 1e-10)

        return df

    @staticmethod
    def _add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]
        h, l = df["High"], df["Low"]

        # Bollinger Bands
        for w in [20]:
            mid = c.rolling(w).mean()
            std = c.rolling(w).std()
            df[f"BB_Upper_{w}"] = mid + 2 * std
            df[f"BB_Lower_{w}"] = mid - 2 * std
            df[f"BB_Width_{w}"] = (4 * std) / (mid + 1e-10)
            df[f"BB_PctB_{w}"] = (c - (mid - 2 * std)) / (4 * std + 1e-10)

        # ATR
        prev_c = c.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        for w in [7, 14, 21]:
            df[f"ATR_{w}"] = tr.rolling(w).mean()
            df[f"ATR_Pct_{w}"] = df[f"ATR_{w}"] / (c + 1e-10)

        # Realised volatility (annualised)
        log_ret = np.log(c / c.shift(1))
        for w in [5, 10, 20]:
            df[f"RealVol_{w}"] = log_ret.rolling(w).std() * np.sqrt(252)

        # Garman-Klass volatility
        for w in [5, 10, 20]:
            gk_daily = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / df["Open"]) ** 2
            df[f"GK_Vol_{w}"] = np.sqrt(gk_daily.rolling(w).mean() * 252)

        # Volatility regime (ratio of short to long vol)
        df["Vol_Regime"] = df["RealVol_5"] / (df["RealVol_20"] + 1e-10)

        # Keltner Channel width
        ema20 = c.ewm(span=20, adjust=False).mean()
        df["Keltner_Width"] = (2 * 1.5 * df["ATR_14"]) / (ema20 + 1e-10)

        return df

    @staticmethod
    def _add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
        v = df["Volume"]
        c = df["Close"]

        # Relative volume
        for w in [5, 10, 20]:
            df[f"RelVol_{w}"] = v / (v.rolling(w).mean() + 1)

        # Volume momentum
        df["Vol_ROC_5"] = v.pct_change(5)
        df["Vol_ROC_10"] = v.pct_change(10)

        # On-Balance Volume
        obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
        df["OBV"] = obv
        df["OBV_SMA_10"] = obv.rolling(10).mean()
        df["OBV_ratio"] = obv / (df["OBV_SMA_10"] + 1e-10)

        # Volume-Price Trend
        df["VPT"] = (v * c.pct_change()).fillna(0).cumsum()

        # Accumulation/Distribution
        clv = ((c - df["Low"]) - (df["High"] - c)) / (df["High"] - df["Low"] + 1e-10)
        df["ADLine"] = (clv * v).fillna(0).cumsum()

        # Chaikin Money Flow (21-day)
        df["CMF_21"] = (clv * v).rolling(21).sum() / (v.rolling(21).sum() + 1e-10)

        # Money Flow Index
        tp = (df["High"] + df["Low"] + c) / 3
        mf = tp * v
        pos_mf = mf.where(tp > tp.shift(1), 0).rolling(14).sum()
        neg_mf = mf.where(tp < tp.shift(1), 0).rolling(14).sum()
        df["MFI"] = 100 - 100 / (1 + pos_mf / (neg_mf + 1e-10))

        # VWAP (daily-like approximation)
        typical = (df["High"] + df["Low"] + c) / 3
        cum_tp_vol = (typical * v).cumsum()
        cum_vol = v.cumsum()
        df["VWAP"] = cum_tp_vol / (cum_vol + 1e-10)
        df["Close_VWAP_pct"] = (c - df["VWAP"]) / (df["VWAP"] + 1e-10)

        # Up/Down volume ratio
        up_vol = v.where(c > c.shift(1), 0)
        dn_vol = v.where(c < c.shift(1), 0)
        df["UpDown_Vol_Ratio_10"] = up_vol.rolling(10).sum() / (dn_vol.rolling(10).sum() + 1e-10)

        # ── Volume Spike Detection (z-score based) ──────────────────
        for w in [10, 20]:
            vol_mean = v.rolling(w).mean()
            vol_std = v.rolling(w).std()
            df[f"Vol_ZScore_{w}"] = (v - vol_mean) / (vol_std + 1e-10)
        # Binary spike flags (>2 std above mean)
        df["Vol_Spike_10"] = (df["Vol_ZScore_10"] > 2.0).astype(int)
        df["Vol_Spike_20"] = (df["Vol_ZScore_20"] > 2.0).astype(int)
        # Volume climax: high volume + big price move
        df["Vol_Climax"] = df["Vol_ZScore_20"] * c.pct_change().abs()

        return df

    # ══════════════════════════════════════════════════════════════════
    #  PRICE & RETURN FEATURES
    # ══════════════════════════════════════════════════════════════════

    @staticmethod
    def _add_price_features(df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]

        # Returns at multiple horizons
        for lag in [1, 2, 3, 5, 10, 20]:
            df[f"Return_{lag}d"] = c.pct_change(lag)

        # Log returns
        df["LogReturn_1d"] = np.log(c / c.shift(1))

        # Rolling return statistics
        ret1 = c.pct_change()
        for w in [5, 10, 20]:
            df[f"RetMean_{w}"] = ret1.rolling(w).mean()
            df[f"RetStd_{w}"] = ret1.rolling(w).std()
            df[f"RetSkew_{w}"] = ret1.rolling(w).skew()
            df[f"RetKurt_{w}"] = ret1.rolling(w).kurt()

        # Consecutive up/down days
        up = (c > c.shift(1)).astype(int)
        df["ConsecUp"] = up * (up.groupby((up != up.shift()).cumsum()).cumcount() + 1)
        dn = (c < c.shift(1)).astype(int)
        df["ConsecDown"] = dn * (dn.groupby((dn != dn.shift()).cumsum()).cumcount() + 1)

        # Candle features
        df["BodyPct"] = (c - df["Open"]) / (df["Open"] + 1e-10)
        df["UpperShadow"] = (df["High"] - df[["Open", "Close"]].max(axis=1)) / (df["High"] - df["Low"] + 1e-10)
        df["LowerShadow"] = (df[["Open", "Close"]].min(axis=1) - df["Low"]) / (df["High"] - df["Low"] + 1e-10)
        df["HL_Range_Pct"] = (df["High"] - df["Low"]) / (df["Low"] + 1e-10)

        # Gap (overnight)
        df["Gap_Pct"] = (df["Open"] - c.shift(1)) / (c.shift(1) + 1e-10)

        # Gap classification: big gap = >0.5% move
        df["Gap_Up"] = (df["Gap_Pct"] > 0.005).astype(int)
        df["Gap_Down"] = (df["Gap_Pct"] < -0.005).astype(int)
        # Gap fill: did price return to previous close?
        df["Gap_Filled"] = np.where(
            df["Gap_Pct"] > 0,
            (df["Low"] <= c.shift(1)).astype(int),
            np.where(df["Gap_Pct"] < 0,
                     (df["High"] >= c.shift(1)).astype(int), 0)
        )
        # Rolling gap frequency
        df["Gap_Freq_10"] = (df["Gap_Pct"].abs() > 0.005).rolling(10).sum()

        # Distance from N-day high/low
        for w in [10, 20, 50]:
            df[f"Dist_High_{w}"] = (c - df["High"].rolling(w).max()) / (df["High"].rolling(w).max() + 1e-10)
            df[f"Dist_Low_{w}"] = (c - df["Low"].rolling(w).min()) / (df["Low"].rolling(w).min() + 1e-10)

        # Lag features
        for lag in [1, 2, 3, 5]:
            df[f"Close_Lag_{lag}"] = c.shift(lag)
            df[f"Volume_Lag_{lag}"] = df["Volume"].shift(lag)
            df[f"Return_Lag_{lag}"] = ret1.shift(lag)

        return df

    # ══════════════════════════════════════════════════════════════════
    #  CROSS-ASSET (INDEX) FEATURES
    # ══════════════════════════════════════════════════════════════════

    @staticmethod
    def _add_cross_asset_features(df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]

        for name in ["NIFTY50", "SENSEX", "NIFTY_BANK", "INDIA_VIX"]:
            col = f"{name}_Close"
            if col not in df.columns:
                continue

            idx = df[col]
            # Index return
            df[f"{name}_Ret1d"] = idx.pct_change()
            df[f"{name}_Ret5d"] = idx.pct_change(5)

            # Stock-index correlation (20-day rolling)
            stock_ret = c.pct_change()
            idx_ret = idx.pct_change()
            df[f"Corr_{name}_20"] = stock_ret.rolling(20).corr(idx_ret)

            # Relative strength vs index
            df[f"RS_{name}_20"] = (c / c.shift(20)) / (idx / idx.shift(20) + 1e-10)

            # Index momentum
            df[f"{name}_SMA20_ratio"] = idx / idx.rolling(20).mean()

        # VIX-specific features
        if "INDIA_VIX_Close" in df.columns:
            vix = df["INDIA_VIX_Close"]
            df["VIX_Change"] = vix.pct_change()
            df["VIX_SMA10"] = vix.rolling(10).mean()
            df["VIX_High"] = (vix > vix.rolling(20).mean() + vix.rolling(20).std()).astype(int)

        return df

    # ══════════════════════════════════════════════════════════════════
    #  CALENDAR FEATURES
    # ══════════════════════════════════════════════════════════════════

    @staticmethod
    def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(df.index, "dayofweek"):
            return df

        df["DayOfWeek"] = df.index.dayofweek
        df["Month"] = df.index.month
        df["Quarter"] = df.index.quarter
        df["WeekOfYear"] = df.index.isocalendar().week.astype(int)
        df["IsMonthStart"] = df.index.is_month_start.astype(int)
        df["IsMonthEnd"] = df.index.is_month_end.astype(int)
        df["IsQuarterEnd"] = df.index.is_quarter_end.astype(int)

        # Day-of-week one-hot (captures Monday/Friday effects)
        for d in range(5):
            df[f"DOW_{d}"] = (df["DayOfWeek"] == d).astype(int)

        # Month-end proximity (trading days to month end approximation)
        df["DaysInMonth"] = df.index.days_in_month
        df["MonthProgress"] = df.index.day / df["DaysInMonth"]
        df.drop(columns=["DaysInMonth"], inplace=True)

        return df

    # ══════════════════════════════════════════════════════════════════
    #  DERIVED / COMPOSITE FEATURES
    # ══════════════════════════════════════════════════════════════════

    @staticmethod
    def _add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Higher-order features derived from base indicators:
        - Trend strength composite
        - Rolling volatility ratios
        - Multi-timeframe momentum agreement
        - Price efficiency
        """
        c = df["Close"]

        # ── Trend Strength Composite ─────────────────────────────────
        # Combines ADX, MA alignment, and momentum into a single score
        trend_signals = []

        # ADX strength (0-1 scale)
        if "ADX" in df.columns:
            df["ADX_Strength"] = df["ADX"].clip(0, 60) / 60.0
            trend_signals.append("ADX_Strength")

        # MA alignment: how many short MAs are above long MAs
        ma_align = 0
        if "SMA_5_20_cross" in df.columns:
            ma_align = ma_align + df["SMA_5_20_cross"]
        if "SMA_10_50_cross" in df.columns:
            ma_align = ma_align + df["SMA_10_50_cross"]
        if "SMA_50_200_cross" in df.columns:
            ma_align = ma_align + df["SMA_50_200_cross"]
        df["MA_Alignment"] = ma_align / 3.0  # 0 to 1
        trend_signals.append("MA_Alignment")

        # Momentum agreement across timeframes
        mom_agree = 0
        for p in [5, 10, 20]:
            col = f"Momentum_Pct_{p}"
            if col in df.columns:
                mom_agree = mom_agree + (df[col] > 0).astype(int)
        df["Momentum_Agreement"] = mom_agree / 3.0
        trend_signals.append("Momentum_Agreement")

        # Trend strength = weighted average of components
        if "ADX_Strength" in df.columns:
            df["Trend_Strength"] = (
                0.4 * df["ADX_Strength"]
                + 0.3 * df["MA_Alignment"]
                + 0.3 * df["Momentum_Agreement"]
            )
        else:
            df["Trend_Strength"] = (
                0.5 * df["MA_Alignment"]
                + 0.5 * df["Momentum_Agreement"]
            )

        # Trend direction: +1 bullish, -1 bearish, 0 neutral
        if "DI_Diff" in df.columns:
            df["Trend_Direction"] = np.sign(df["DI_Diff"]) * df["Trend_Strength"]
        else:
            df["Trend_Direction"] = (2 * df["Momentum_Agreement"] - 1) * df["Trend_Strength"]

        # ── Rolling Volatility Features ──────────────────────────────
        ret1 = c.pct_change()

        # Parkinson volatility (uses High/Low range)
        if "High" in df.columns and "Low" in df.columns:
            park = np.log(df["High"] / df["Low"]) ** 2 / (4 * np.log(2))
            for w in [5, 10, 20]:
                df[f"Parkinson_Vol_{w}"] = np.sqrt(park.rolling(w).mean() * 252)

        # Volatility of volatility
        if "RealVol_20" in df.columns:
            df["Vol_of_Vol"] = df["RealVol_20"].rolling(20).std()

        # Volatility percentile (where current vol sits in last 60 days)
        if "RealVol_20" in df.columns:
            df["Vol_Percentile"] = df["RealVol_20"].rolling(60).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)

        # ── Price Efficiency Ratio ───────────────────────────────────
        # Kaufman Efficiency Ratio: net price change / sum of absolute changes
        for w in [10, 20]:
            net_change = (c - c.shift(w)).abs()
            sum_abs_change = ret1.abs().rolling(w).sum() * c.shift(w)
            df[f"Efficiency_Ratio_{w}"] = net_change / (sum_abs_change + 1e-10)

        # ── Multi-Indicator Divergence Scores ────────────────────────
        # Price making new high but RSI not  → bearish divergence
        if "RSI_14" in df.columns:
            price_new_high = (c == c.rolling(20).max()).astype(int)
            rsi_new_high = (df["RSI_14"] == df["RSI_14"].rolling(20).max()).astype(int)
            df["RSI_Price_Divergence"] = price_new_high - rsi_new_high

        # MACD histogram direction vs price direction
        if "MACD_Hist" in df.columns:
            df["MACD_Price_Divergence"] = (
                np.sign(c.diff(5)) - np.sign(df["MACD_Hist"].diff(5)))

        # ── Mean Reversion Signals ───────────────────────────────────
        if "BB_PctB_20" in df.columns:
            # How far from Bollinger midline
            df["BB_MeanRev_Signal"] = 0.5 - df["BB_PctB_20"]

        # Z-score of price relative to 20-day distribution
        df["Price_ZScore_20"] = (c - c.rolling(20).mean()) / (c.rolling(20).std() + 1e-10)
        df["Price_ZScore_50"] = (c - c.rolling(50).mean()) / (c.rolling(50).std() + 1e-10)

        return df

    # ══════════════════════════════════════════════════════════════════
    #  NORMALIZATION & MISSING VALUE HANDLING
    # ══════════════════════════════════════════════════════════════════

    def _handle_missing_values(self, df: pd.DataFrame,
                                feature_cols: List[str]) -> pd.DataFrame:
        """
        Clean NaN/Inf values in feature columns:
        1. Replace infinities with NaN
        2. Forward-fill (respects time-series ordering)
        3. Fill remaining NaN with 0
        """
        df = df.copy()
        df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
        df[feature_cols] = df[feature_cols].ffill()
        df[feature_cols] = df[feature_cols].fillna(0)
        return df

    def _normalize_features(self, df: pd.DataFrame,
                             feature_cols: List[str],
                             fit: bool = True) -> pd.DataFrame:
        """
        Standardize features (zero mean, unit variance).
        Uses sklearn StandardScaler; fit=True learns params, fit=False transforms.
        """
        from sklearn.preprocessing import StandardScaler

        df = df.copy()
        if fit or self._scaler is None:
            self._scaler = StandardScaler()
            df[feature_cols] = self._scaler.fit_transform(df[feature_cols])
            logger.info("Fitted scaler on %d features", len(feature_cols))
        else:
            df[feature_cols] = self._scaler.transform(df[feature_cols])
        return df

    # ══════════════════════════════════════════════════════════════════
    #  SENTIMENT FEATURES (optional — only used if real data available)
    # ══════════════════════════════════════════════════════════════════

    def _add_sentiment_features(self, df: pd.DataFrame,
                                 sentiment_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Merge pre-computed daily sentiment scores.
        If sentiment_df is None and include_sentiment is False, skip entirely.
        NO SYNTHETIC/RANDOM FALLBACK — that adds noise, not signal.
        """
        if sentiment_df is None or sentiment_df.empty:
            return df

        if not self.include_sentiment:
            return df

        sent = sentiment_df.copy()
        sent.index = pd.to_datetime(sent.index).tz_localize(None)

        # Expected columns: sentiment_score, headline_count
        cols_to_merge = [c for c in sent.columns if c in (
            "sentiment_score", "headline_count", "sentiment_std",
            "positive_avg", "negative_avg", "neutral_avg"
        )]

        if not cols_to_merge:
            return df

        df = df.join(sent[cols_to_merge], how="left")

        # Forward-fill sentiment (news doesn't change intraday)
        for col in cols_to_merge:
            df[col] = df[col].ffill().fillna(0)

        # Sentiment momentum
        if "sentiment_score" in df.columns:
            df["Sent_SMA_3"] = df["sentiment_score"].rolling(3).mean()
            df["Sent_SMA_7"] = df["sentiment_score"].rolling(7).mean()
            df["Sent_Momentum"] = df["sentiment_score"] - df["Sent_SMA_7"]

        return df

    # ══════════════════════════════════════════════════════════════════
    #  FEATURE SELECTION
    # ══════════════════════════════════════════════════════════════════

    EXCLUDE_COLS = {
        "Open", "High", "Low", "Close", "Volume",
        "Forward_Return", "Target",
        # Raw index prices (keep derived features)
        "NIFTY50_Close", "NIFTY50_Volume",
        "SENSEX_Close", "SENSEX_Volume",
        "NIFTY_BANK_Close", "NIFTY_BANK_Volume",
        "INDIA_VIX_Close", "INDIA_VIX_Volume",
        # Raw lag prices (keep ratios/returns)
        "Close_Lag_1", "Close_Lag_2", "Close_Lag_3", "Close_Lag_5",
        "Volume_Lag_1", "Volume_Lag_2", "Volume_Lag_3", "Volume_Lag_5",
        # Absolute-valued intermediates
        "SMA_5", "SMA_10", "SMA_20", "SMA_50", "SMA_100", "SMA_200",
        "EMA_5", "EMA_12", "EMA_26", "EMA_50",
        "BB_Upper_20", "BB_Lower_20",
        "OBV", "OBV_SMA_10", "VPT", "ADLine", "VWAP",
        # Raw momentum (keep pct versions)
        "Momentum_5", "Momentum_10", "Momentum_20",
        "Momentum_Accel_5", "Momentum_Accel_10",
    }

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Return only numeric feature columns (exclude raw prices and targets).
        These are ratio/pct features that are price-level agnostic.
        """
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in num_cols if c not in self.EXCLUDE_COLS]
        self._feature_cols = feature_cols
        return feature_cols

    @staticmethod
    def select_by_importance(X: pd.DataFrame, y: pd.Series,
                              top_k: int = 60) -> List[str]:
        """
        Use a quick Random Forest to rank features by importance.
        Returns names of top_k features.
        """
        from sklearn.ensemble import RandomForestClassifier

        rf = RandomForestClassifier(
            n_estimators=100, max_depth=8, random_state=42, n_jobs=-1
        )
        rf.fit(X.fillna(0), y)
        importances = pd.Series(rf.feature_importances_, index=X.columns)
        top_features = importances.nlargest(top_k).index.tolist()
        logger.info(f"Selected {len(top_features)} features (top importance)")
        return top_features

    # ══════════════════════════════════════════════════════════════════
    #  MAIN PIPELINE
    # ══════════════════════════════════════════════════════════════════

    def build_features(self, df: pd.DataFrame,
                        sentiment_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Apply all feature engineering steps in order.
        Returns DataFrame with 160+ features.
        """
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)

            df = df.copy()

            df = self._add_trend_indicators(df)
            df = self._add_momentum_indicators(df)
            df = self._add_volatility_indicators(df)
            df = self._add_volume_indicators(df)
            df = self._add_price_features(df)
            df = self._add_cross_asset_features(df)
            df = self._add_calendar_features(df)
            df = self._add_derived_features(df)
            df = self._add_sentiment_features(df, sentiment_df)

            # Defragment the DataFrame
            df = df.copy()

            # Replace infinities with NaN
            df.replace([np.inf, -np.inf], np.nan, inplace=True)

        feature_cols = self.get_feature_columns(df)

        # Clean missing values
        df = self._handle_missing_values(df, feature_cols)

        # Optionally normalize
        if self.normalize:
            df = self._normalize_features(df, feature_cols, fit=True)

        n_features = len(feature_cols)
        logger.info(f"Built {n_features} features ({len(df)} rows)")

        return df
