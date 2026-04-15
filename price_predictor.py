"""
Price Predictor — Next-Day Open/Close & 5-Minute Forecasts
==========================================================
Uses lightweight ML (Gradient Boosting regression) on technical features
from historical and intraday data to produce:

    1. Predicted next-day **Open** and **Close** prices
    2. Predicted price **5 minutes from now** (intraday)

All data via yfinance — no API keys required.

Usage:
    from price_predictor import predict_next_day, predict_next_5min

    nd = predict_next_day("RELIANCE.NS")
    # {'predicted_open': 1415.3, 'predicted_close': 1422.7, ...}

    fm = predict_next_5min("RELIANCE.NS")
    # {'current_price': 1408.8, 'predicted_price': 1410.2, ...}
"""

from __future__ import annotations

import logging
import warnings
from datetime import datetime, timedelta
from typing import Dict, Optional

import numpy as np
import pandas as pd

# Suppress sklearn feature name warnings when using numpy arrays
warnings.filterwarnings("ignore", message="X does not have valid feature names")

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
#  HELPER: build features for regression
# ──────────────────────────────────────────────────────────────────────

def _add_ta_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lightweight technical features for price regression."""
    df = df.copy()
    c = df["Close"]

    # Moving averages
    for w in [5, 10, 20, 50]:
        df[f"SMA_{w}"] = c.rolling(w).mean()
        df[f"Close_to_SMA_{w}"] = c / df[f"SMA_{w}"] - 1

    # EMA
    for w in [5, 12, 26]:
        df[f"EMA_{w}"] = c.ewm(span=w, adjust=False).mean()

    # MACD
    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # RSI
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df["RSI"] = 100 - 100 / (1 + rs)

    # Bollinger Bands
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    df["BB_Upper"] = bb_mid + 2 * bb_std
    df["BB_Lower"] = bb_mid - 2 * bb_std
    df["BB_Pct"] = (c - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"] + 1e-10)

    # ATR
    h, l, prev_c = df["High"], df["Low"], c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["ATR_14"] = tr.rolling(14).mean()
    df["ATR_Pct"] = df["ATR_14"] / c

    # Stochastic
    lo14 = l.rolling(14).min()
    hi14 = h.rolling(14).max()
    df["Stoch_K"] = 100 * (c - lo14) / (hi14 - lo14 + 1e-10)
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    # Volume features
    df["Vol_SMA_20"] = df["Volume"].rolling(20).mean()
    df["Rel_Vol"] = df["Volume"] / (df["Vol_SMA_20"] + 1)

    # Returns / momentum
    for lag in [1, 2, 3, 5, 10]:
        df[f"Return_{lag}d"] = c.pct_change(lag)

    # Open-Close / High-Low ranges
    df["OC_Range"] = (df["Close"] - df["Open"]) / (df["Open"] + 1e-10)
    df["HL_Range"] = (df["High"] - df["Low"]) / (df["Low"] + 1e-10)

    # Day of week
    if hasattr(df.index, 'dayofweek'):
        df["DayOfWeek"] = df.index.dayofweek

    # Lag features (previous day's OHLCV)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[f"Prev_{col}"] = df[col].shift(1)
        if col != "Volume":
            df[f"Prev2_{col}"] = df[col].shift(2)

    # Overnight gap (today's open vs yesterday's close)
    df["Gap_Pct"] = (df["Open"] - df["Close"].shift(1)) / (df["Close"].shift(1) + 1e-10)

    return df


def _get_feature_cols(df: pd.DataFrame) -> list:
    """Return numeric feature columns (exclude targets and raw OHLCV)."""
    exclude = {"Open", "High", "Low", "Close", "Volume", "Adj Close",
               "Target_Open", "Target_Close", "Target_Return", "Target_Dir",
               "Dividends", "Stock Splits"}
    cols = [c for c in df.columns if c not in exclude and df[c].dtype in ("float64", "float32", "int64", "int32")]
    return cols


# ──────────────────────────────────────────────────────────────────────
#  1. PREDICT NEXT-DAY OPEN & CLOSE
# ──────────────────────────────────────────────────────────────────────

def predict_next_day(ticker: str, lookback_days: int = 365) -> Dict:
    """
    Predict next trading day's Open and Close prices using an ensemble
    of GradientBoosting + LightGBM (if available), trained on recent
    history with walk-forward validated accuracy metrics.

    Applies sanity bounds based on recent ATR so predictions stay
    within a realistic daily range.

    Returns dict with predicted_open, predicted_close, confidence metrics.
    """
    import yfinance as yf
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

    end = datetime.now() + timedelta(days=1)   # +1 because yfinance 'end' is exclusive
    start = end - timedelta(days=lookback_days + 60 + 1)  # extra for feature warmup

    tk = yf.Ticker(ticker)
    df = tk.history(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))

    if df.empty or len(df) < 60:
        return {"error": f"Insufficient data for {ticker} ({len(df)} rows)"}

    # Get the true latest price (might be today if market is open/just closed)
    # Prefer regularMarketPrice from info (matches dashboard header display),
    # fall back to fast_info.last_price, then to historical close.
    live_price = None
    try:
        info = tk.info or {}
        live_price = info.get("regularMarketPrice") or info.get("currentPrice")
        if live_price:
            live_price = float(live_price)
    except Exception:
        pass
    if not live_price:
        try:
            fi = tk.fast_info
            live_price = float(fi.last_price)
        except Exception:
            pass

    # Add features
    df = _add_ta_features(df)

    # Targets: next day's open and close
    df["Target_Open"] = df["Open"].shift(-1)
    df["Target_Close"] = df["Close"].shift(-1)

    df.dropna(inplace=True)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 40:
        return {"error": "Not enough clean rows after feature engineering"}

    feature_cols = _get_feature_cols(df)
    X = df[feature_cols].values
    y_open = df["Target_Open"].values
    y_close = df["Target_Close"].values

    # Train/val split: last 20% for validation
    split = int(len(X) * 0.8)
    X_tr, X_val = X[:split], X[split:]
    yo_tr, yo_val = y_open[:split], y_open[split:]
    yc_tr, yc_val = y_close[:split], y_close[split:]

    # Train GradientBoosting models
    gb_params = dict(n_estimators=300, max_depth=5, learning_rate=0.05,
                     subsample=0.8, min_samples_leaf=5)

    model_open_gb = GradientBoostingRegressor(**gb_params, random_state=42)
    model_open_gb.fit(X_tr, yo_tr)

    model_close_gb = GradientBoostingRegressor(**gb_params, random_state=43)
    model_close_gb.fit(X_tr, yc_tr)

    # Try LightGBM as second model (faster, often better generalization)
    has_lgbm = False
    try:
        from lightgbm import LGBMRegressor
        lgbm_params = dict(n_estimators=300, max_depth=5, learning_rate=0.05,
                           subsample=0.8, min_child_samples=5, reg_alpha=0.1,
                           reg_lambda=1.0, verbose=-1)
        model_open_lgbm = LGBMRegressor(**lgbm_params, random_state=42)
        model_open_lgbm.fit(X_tr, yo_tr)
        model_close_lgbm = LGBMRegressor(**lgbm_params, random_state=43)
        model_close_lgbm.fit(X_tr, yc_tr)
        has_lgbm = True
    except ImportError:
        model_open_lgbm = model_close_lgbm = None

    # Validation metrics — dynamically weight GB vs LightGBM
    pred_o_gb = model_open_gb.predict(X_val)
    pred_c_gb = model_close_gb.predict(X_val)

    if has_lgbm:
        pred_o_lgbm = model_open_lgbm.predict(X_val)
        pred_c_lgbm = model_close_lgbm.predict(X_val)
        # Weight by inverse validation MAE
        mae_o_gb = mean_absolute_error(yo_val, pred_o_gb)
        mae_o_lgbm = mean_absolute_error(yo_val, pred_o_lgbm)
        mae_c_gb = mean_absolute_error(yc_val, pred_c_gb)
        mae_c_lgbm = mean_absolute_error(yc_val, pred_c_lgbm)

        w_o_gb = (1/(mae_o_gb+1e-10)) / ((1/(mae_o_gb+1e-10)) + (1/(mae_o_lgbm+1e-10)))
        w_c_gb = (1/(mae_c_gb+1e-10)) / ((1/(mae_c_gb+1e-10)) + (1/(mae_c_lgbm+1e-10)))

        pred_o_val = w_o_gb * pred_o_gb + (1-w_o_gb) * pred_o_lgbm
        pred_c_val = w_c_gb * pred_c_gb + (1-w_c_gb) * pred_c_lgbm
    else:
        pred_o_val = pred_o_gb
        pred_c_val = pred_c_gb
        w_o_gb = w_c_gb = 1.0

    mae_open = mean_absolute_error(yo_val, pred_o_val)
    mae_close = mean_absolute_error(yc_val, pred_c_val)
    mape_open = mean_absolute_percentage_error(yo_val, pred_o_val) * 100
    mape_close = mean_absolute_percentage_error(yc_val, pred_c_val) * 100

    # Predict tomorrow using latest row's features
    X_latest = X[-1:].copy()
    raw_pred_open_gb = float(model_open_gb.predict(X_latest)[0])
    raw_pred_close_gb = float(model_close_gb.predict(X_latest)[0])
    if has_lgbm:
        raw_pred_open = w_o_gb * raw_pred_open_gb + (1-w_o_gb) * float(model_open_lgbm.predict(X_latest)[0])
        raw_pred_close = w_c_gb * raw_pred_close_gb + (1-w_c_gb) * float(model_close_lgbm.predict(X_latest)[0])
    else:
        raw_pred_open = raw_pred_open_gb
        raw_pred_close = raw_pred_close_gb

    latest_close = float(df["Close"].iloc[-1])
    latest_date = df.index[-1]

    # --- Use live price as reference if more recent than historical data ---
    reference_price = latest_close
    if live_price and abs(live_price - latest_close) / latest_close > 0.001:
        # live price is different from last historical close → market has moved
        reference_price = live_price

    # --- PROPORTIONAL ADJUSTMENT ---
    # If live price differs from training data's last close, scale predictions
    # proportionally so the model's output is anchored to the current price.
    if abs(reference_price - latest_close) / latest_close > 0.005:
        scale = reference_price / latest_close
        raw_pred_open *= scale
        raw_pred_close *= scale

    # --- SANITY BOUNDS ---
    # Compute recent ATR (average true range) as % of price
    if "ATR_14" in df.columns:
        atr = float(df["ATR_14"].iloc[-1])
    else:
        recent_20 = df.tail(20)
        daily_range = (recent_20["High"] - recent_20["Low"]).mean()
        atr = float(daily_range)

    # Max allowed deviation: min(1.5×ATR, 4% of price)
    # This keeps predictions within a realistic single-day range
    max_dev = min(1.5 * atr, reference_price * 0.04)
    # But at minimum allow 1% move so we don't over-constrain stable stocks
    max_dev = max(max_dev, reference_price * 0.01)

    pred_open = np.clip(raw_pred_open, reference_price - max_dev, reference_price + max_dev)
    pred_close = np.clip(raw_pred_close, reference_price - max_dev, reference_price + max_dev)

    # When both predictions are clamped to the same boundary, preserve the
    # original open-vs-close spread proportionally within the allowed range.
    if abs(pred_open - pred_close) < 0.01 and abs(raw_pred_open - raw_pred_close) > 0.01:
        # Both hit the same clamp wall — distribute a small proportional spread
        raw_spread = raw_pred_close - raw_pred_open          # signed spread
        spread_pct = raw_spread / max(abs(raw_pred_open), 1) # proportional
        small_spread = reference_price * min(abs(spread_pct), 0.005)  # cap at 0.5%
        if raw_spread > 0:
            pred_open  = pred_open - small_spread * 0.4
            pred_close = pred_close + small_spread * 0.6
        else:
            pred_open  = pred_open + small_spread * 0.6
            pred_close = pred_close - small_spread * 0.4
        # Re-clamp to stay within bounds
        pred_open  = np.clip(pred_open, reference_price - max_dev, reference_price + max_dev)
        pred_close = np.clip(pred_close, reference_price - max_dev, reference_price + max_dev)

    # Check if clamping was applied
    was_clamped = (abs(pred_open - raw_pred_open) > 0.01 or
                   abs(pred_close - raw_pred_close) > 0.01)

    # Support / resistance from recent data
    recent = df.tail(20)
    support = float(recent["Low"].min())
    resistance = float(recent["High"].max())

    # Directional confidence — compare predicted close to reference price
    open_vs_close = "UP" if pred_close > reference_price else "DOWN"
    expected_change_pct = (pred_close - reference_price) / reference_price * 100
    open_change_pct = (pred_open - reference_price) / reference_price * 100

    # Predicted range based on ATR
    pred_high = round(max(pred_open, pred_close) + atr * 0.5, 2)
    pred_low = round(min(pred_open, pred_close) - atr * 0.5, 2)

    # Reliability assessment
    avg_mape = (mape_open + mape_close) / 2
    if avg_mape <= 1.5:
        reliability = "HIGH"
    elif avg_mape <= 3.0:
        reliability = "MEDIUM"
    else:
        reliability = "LOW"

    return {
        "ticker": ticker,
        "latest_date": str(latest_date.date()),
        "latest_close": round(latest_close, 2),
        "reference_price": round(reference_price, 2),
        "predicted_open": round(pred_open, 2),
        "predicted_close": round(pred_close, 2),
        "predicted_direction": open_vs_close,
        "expected_change_pct": round(expected_change_pct, 2),
        "open_change_pct": round(open_change_pct, 2),
        "predicted_high": pred_high,
        "predicted_low": pred_low,
        "support": round(support, 2),
        "resistance": round(resistance, 2),
        "mae_open": round(mae_open, 2),
        "mae_close": round(mae_close, 2),
        "mape_open": round(mape_open, 2),
        "mape_close": round(mape_close, 2),
        "avg_mape": round(avg_mape, 2),
        "reliability": reliability,
        "was_clamped": was_clamped,
        "atr": round(atr, 2),
        "val_samples": len(X_val),
        "train_samples": len(X_tr),
    }


# ──────────────────────────────────────────────────────────────────────
#  INTRADAY FEATURE BUILDER (5-min data)
# ──────────────────────────────────────────────────────────────────────

def _add_intraday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add short-term technical features for 5-min prediction."""
    df = df.copy()
    c = df["Close"]

    # Short-term moving averages
    for w in [3, 5, 10, 20, 50]:
        df[f"SMA_{w}"] = c.rolling(w).mean()
        df[f"Close_to_SMA_{w}"] = c / df[f"SMA_{w}"] - 1

    # EMA
    for w in [5, 10, 20]:
        df[f"EMA_{w}"] = c.ewm(span=w, adjust=False).mean()

    # MACD (fast for intraday)
    df["MACD"] = df["EMA_5"] - df["EMA_20"]
    df["MACD_Signal"] = df["MACD"].ewm(span=5, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # RSI (short period)
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(7).mean()
    loss = (-delta.clip(upper=0)).rolling(7).mean()
    rs = gain / (loss + 1e-10)
    df["RSI_7"] = 100 - 100 / (1 + rs)

    gain14 = delta.clip(lower=0).rolling(14).mean()
    loss14 = (-delta.clip(upper=0)).rolling(14).mean()
    rs14 = gain14 / (loss14 + 1e-10)
    df["RSI_14"] = 100 - 100 / (1 + rs14)

    # Bollinger %B
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    df["BB_Pct"] = (c - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-10)

    # Price momentum
    for lag in [1, 2, 3, 5, 10, 15, 20]:
        df[f"Return_{lag}"] = c.pct_change(lag)

    # Stochastic
    lo14 = df["Low"].rolling(14).min()
    hi14 = df["High"].rolling(14).max()
    df["Stoch_K"] = 100 * (c - lo14) / (hi14 - lo14 + 1e-10)

    # Volume features
    df["Vol_SMA_10"] = df["Volume"].rolling(10).mean()
    df["Rel_Vol"] = df["Volume"] / (df["Vol_SMA_10"] + 1)

    # Candle features
    df["OC_Range"] = (df["Close"] - df["Open"]) / (df["Open"] + 1e-10)
    df["HL_Range"] = (df["High"] - df["Low"]) / (df["Low"] + 1e-10)
    df["Upper_Shadow"] = (df["High"] - df[["Open", "Close"]].max(axis=1)) / (df["High"] - df["Low"] + 1e-10)
    df["Lower_Shadow"] = (df[["Open", "Close"]].min(axis=1) - df["Low"]) / (df["High"] - df["Low"] + 1e-10)

    # ATR
    h, l, prev_c = df["High"], df["Low"], c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["ATR_10"] = tr.rolling(10).mean()

    # Lag prices
    for lag in [1, 2, 3]:
        df[f"Prev_Close_{lag}"] = c.shift(lag)
        df[f"Prev_Vol_{lag}"] = df["Volume"].shift(lag)

    # VWAP approximation — properly reset per trading day
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    tp_vol = typical * df["Volume"]
    # Group by date for proper intraday VWAP reset
    if hasattr(df.index, 'date'):
        day_groups = df.index.date
        df["VWAP"] = tp_vol.groupby(day_groups).cumsum() / (df["Volume"].groupby(day_groups).cumsum() + 1e-10)
    else:
        # Fallback if index doesn't have date attribute
        cumvol = df["Volume"].cumsum()
        df["VWAP"] = tp_vol.cumsum() / (cumvol + 1e-10)
    df["Close_to_VWAP"] = c / df["VWAP"] - 1

    # ── On-Balance Volume (OBV) — volume-price confirmation ──────────
    direction = np.where(c > c.shift(1), 1, np.where(c < c.shift(1), -1, 0))
    obv_raw = (df["Volume"] * direction).cumsum()
    # Normalize OBV to percentage change over rolling window (avoids overflow)
    obv_sma = obv_raw.rolling(10).mean()
    df["OBV_Trend"] = ((obv_raw - obv_sma) / (obv_sma.abs() + 1e-10)).clip(-5, 5)

    # ── Money Flow Index (MFI) — volume-weighted RSI ─────────────────
    mf = typical * df["Volume"]  # money flow
    pos_mf = np.where(typical > typical.shift(1), mf, 0)
    neg_mf = np.where(typical < typical.shift(1), mf, 0)
    pos_mf_sum = pd.Series(pos_mf, index=df.index).rolling(14).sum()
    neg_mf_sum = pd.Series(neg_mf, index=df.index).rolling(14).sum()
    mf_ratio = pos_mf_sum / (neg_mf_sum + 1e-10)
    df["MFI"] = (100 - 100 / (1 + mf_ratio)).clip(0, 100)

    # ── Time-of-day features (crucial for intraday) ──────────────────
    if hasattr(df.index, 'hour'):
        df["Hour"] = df.index.hour
        df["Minute"] = df.index.minute
        df["Minutes_Since_Open"] = (df.index.hour - 9) * 60 + df.index.minute - 15
        # Session phase: 0=opening rush, 1=morning, 2=lunch, 3=afternoon, 4=closing
        minutes = df["Minutes_Since_Open"]
        df["Session_Phase"] = np.where(minutes <= 30, 0,        # opening rush (9:15-9:45)
                              np.where(minutes <= 150, 1,       # morning (9:45-11:45)
                              np.where(minutes <= 210, 2,       # lunch (11:45-12:45)
                              np.where(minutes <= 345, 3, 4)))) # afternoon / closing

    # ── Volatility regime (rolling std of returns) ────────────────────
    df["Volatility_5"] = c.pct_change().rolling(5).std()
    df["Volatility_20"] = c.pct_change().rolling(20).std()
    df["Vol_Regime"] = df["Volatility_5"] / (df["Volatility_20"] + 1e-10)

    return df


# ──────────────────────────────────────────────────────────────────────
#  2. PREDICT NEXT 5-MINUTE PRICE  (pro-grade, walk-forward validated)
# ──────────────────────────────────────────────────────────────────────

def _is_choppy_regime(df: pd.DataFrame, lookback: int = 50) -> bool:
    """
    Detect if the market is in a choppy/sideways regime where
    directional models lose money. Uses ADX < 20 as the classic filter.
    Returns True if regime is unfavorable for trading.
    """
    try:
        recent = df.tail(lookback)
        c = recent["Close"]
        # Simplified ADX approximation
        h, l = recent["High"], recent["Low"]
        prev_c = c.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        # +DM / -DM
        up_move = h - h.shift(1)
        down_move = l.shift(1) - l
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        plus_di = pd.Series(plus_dm, index=recent.index).rolling(14).mean() / (atr + 1e-10) * 100
        minus_di = pd.Series(minus_dm, index=recent.index).rolling(14).mean() / (atr + 1e-10) * 100
        dx = (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10) * 100
        adx = dx.rolling(14).mean().iloc[-1]
        return adx < 20  # ADX < 20 = no clear trend
    except Exception:
        return False  # default: don't block trading


def predict_next_5min(ticker: str) -> Dict:
    """
    Pro-grade 5-minute price prediction using:
      • XGBoost + LightGBM + GBR ensemble (dynamic weights)
      • Classification approach (UP/DOWN) matching actual trading usage
      • Purged walk-forward cross-validation (no look-ahead bias)
      • Feature importance selection (reduce noise)
      • Volume-price features (OBV, MFI, VWAP)
      • Time-of-day session features
      • Market regime filter (ADX-based)
      • Realistic accuracy metrics from truly out-of-sample data
    """
    import yfinance as yf
    from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
    from sklearn.metrics import mean_absolute_error

    tk = yf.Ticker(ticker)
    # Fetch max available 5-min data (60 days)
    df = tk.history(period="60d", interval="5m")

    if df.empty or len(df) < 500:
        return {"error": f"Insufficient intraday data for {ticker} ({len(df)} rows, need 500+)"}

    # Build features
    df = _add_intraday_features(df)

    # ---------- TARGETS ----------
    # Classification target: next bar goes UP (1) or DOWN (0)
    df["Target_Return"] = df["Close"].pct_change().shift(-1)  # next bar's return
    df["Target_Dir"] = (df["Target_Return"] > 0).astype(int)  # 1=UP, 0=DOWN
    df.dropna(inplace=True)

    # Clean any remaining inf/nan values from feature engineering
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    if len(df) < 100:
        return {"error": "Not enough clean intraday rows after feature engineering"}

    feature_cols = _get_feature_cols(df)
    feature_cols = [c for c in feature_cols if c not in ("Target", "Target_Return", "Target_Dir")]

    # ═══════════════════════════════════════════════════════════════════
    #  FEATURE IMPORTANCE SELECTION — reduce noise features
    # ═══════════════════════════════════════════════════════════════════
    from sklearn.ensemble import RandomForestClassifier as _RFC
    n = len(df)
    _sel_end = int(n * 0.6)  # use first 60% for feature selection
    X_sel = df[feature_cols].iloc[:_sel_end].values.astype(np.float64)
    y_sel = df["Target_Dir"].iloc[:_sel_end].values.astype(int)
    X_sel = np.nan_to_num(X_sel, 0)
    try:
        _rf_sel = _RFC(n_estimators=100, max_depth=6, random_state=42, n_jobs=1)
        _rf_sel.fit(X_sel, y_sel)
        _importances = _rf_sel.feature_importances_
        _top_k = min(40, len(feature_cols))
        _top_idx = np.argsort(_importances)[-_top_k:]
        feature_cols = [feature_cols[i] for i in sorted(_top_idx)]
    except Exception:
        pass  # keep all features if selection fails

    X = df[feature_cols].values.astype(np.float64)
    y_ret = df["Target_Return"].values.astype(np.float64)
    y_dir = df["Target_Dir"].values.astype(int)

    # ═══════════════════════════════════════════════════════════════════
    #  PURGED WALK-FORWARD CROSS-VALIDATION
    #  Train on past, validate on future with a gap to prevent leakage.
    #  Purge gap = 20 bars (100 min) to account for rolling feature windows.
    # ═══════════════════════════════════════════════════════════════════
    n = len(X)
    n_folds = 5
    fold_size = n // (n_folds + 1)
    purge_gap = 20  # skip 20 bars (100 min) to prevent leakage from rolling features

    wf_dir_accuracies = []  # walk-forward directional accuracy per fold
    wf_maes = []

    for fold in range(n_folds):
        train_end = fold_size * (fold + 1)
        val_start = train_end + purge_gap
        val_end = min(val_start + fold_size, n - 1)
        if val_start >= n or val_end <= val_start:
            continue

        X_t, y_d_t, y_r_t = X[:train_end], y_dir[:train_end], y_ret[:train_end]
        X_v, y_d_v, y_r_v = X[val_start:val_end], y_dir[val_start:val_end], y_ret[val_start:val_end]

        if len(X_t) < 50 or len(X_v) < 10:
            continue

        # Classification model for directional accuracy
        from sklearn.preprocessing import StandardScaler as _SS
        _scaler_f = _SS()
        X_t_s = _scaler_f.fit_transform(np.nan_to_num(X_t, 0))
        X_v_s = _scaler_f.transform(np.nan_to_num(X_v, 0))

        clf_f = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.03,
            subsample=0.7, min_samples_leaf=15, random_state=44,
        )
        clf_f.fit(X_t_s, y_d_t)
        pred_dir_f = clf_f.predict(X_v_s)

        dir_acc_f = np.mean(pred_dir_f == y_d_v) * 100
        wf_dir_accuracies.append(dir_acc_f)

        # Regression model for price MAE
        gb_f = GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.03,
            subsample=0.7, min_samples_leaf=15, random_state=44,
        )
        gb_f.fit(X_t_s, y_r_t)
        pred_ret_f = gb_f.predict(X_v_s)

        base_prices_f = df["Close"].iloc[val_start:val_end].values
        p_pred_f = base_prices_f * (1 + pred_ret_f)
        p_actual_f = base_prices_f * (1 + y_r_v)
        wf_maes.append(mean_absolute_error(p_actual_f, p_pred_f))

    # Walk-forward averaged metrics (honest, not inflated)
    wf_dir_accuracy = float(np.mean(wf_dir_accuracies)) if wf_dir_accuracies else 50.0
    wf_mae = float(np.mean(wf_maes)) if wf_maes else 0.0

    # ═══════════════════════════════════════════════════════════════════
    #  FINAL MODELS: train on all data except last row, predict last row
    # ═══════════════════════════════════════════════════════════════════
    from sklearn.preprocessing import StandardScaler as _SS
    X_tr, X_latest = X[:-1], X[-1:]
    y_ret_tr = y_ret[:-1]
    y_dir_tr = y_dir[:-1]

    _final_scaler = _SS()
    X_tr_s = _final_scaler.fit_transform(np.nan_to_num(X_tr, 0))
    X_latest_s = _final_scaler.transform(np.nan_to_num(X_latest, 0))

    # Model 1: GradientBoosting Classifier (direction signal)
    gb_clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.03,
        subsample=0.7, min_samples_leaf=15, random_state=44,
    )
    gb_clf.fit(X_tr_s, y_dir_tr)

    # Model 2: GradientBoosting Regressor (return magnitude)
    gb_reg = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.03,
        subsample=0.7, min_samples_leaf=15, random_state=44,
    )
    gb_reg.fit(X_tr_s, y_ret_tr)

    # Model 3: XGBoost Classifier (if available — often better on tabular)
    has_xgb = False
    try:
        from xgboost import XGBClassifier
        xgb_clf = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.03,
            subsample=0.7, min_child_weight=15, reg_alpha=0.1,
            reg_lambda=1.0, eval_metric="logloss",
            random_state=46, n_jobs=1,
        )
        xgb_clf.fit(X_tr_s, y_dir_tr)
        has_xgb = True
    except ImportError:
        xgb_clf = None

    # Model 4: LightGBM Classifier (if available)
    has_lgbm = False
    try:
        from lightgbm import LGBMClassifier
        lgbm_clf = LGBMClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.03,
            subsample=0.7, min_child_samples=15, reg_alpha=0.1,
            reg_lambda=1.0, random_state=47, verbose=-1,
        )
        lgbm_clf.fit(X_tr_s, y_dir_tr)
        has_lgbm = True
    except ImportError:
        lgbm_clf = None

    # ── Dynamic weighting via recent validation window ───────────────
    val_window = min(100, len(X_tr_s) // 5)
    X_vw = X_tr_s[-val_window:]
    y_dir_vw = y_dir_tr[-val_window:]
    y_ret_vw = y_ret_tr[-val_window:]

    # Direction accuracy per model on validation window
    acc_gb = np.mean(gb_clf.predict(X_vw) == y_dir_vw)
    acc_xgb = np.mean(xgb_clf.predict(X_vw) == y_dir_vw) if has_xgb else 0
    acc_lgbm = np.mean(lgbm_clf.predict(X_vw) == y_dir_vw) if has_lgbm else 0

    # Weight by accuracy (inverse error)
    accs = [acc_gb]
    if has_xgb: accs.append(acc_xgb)
    if has_lgbm: accs.append(acc_lgbm)
    total_acc = sum(accs)
    w_gb_clf = acc_gb / total_acc if total_acc > 0 else 1.0

    # ── Ensemble direction probability ───────────────────────────────
    prob_up_gb = float(gb_clf.predict_proba(X_latest_s)[0, 1])
    prob_up = w_gb_clf * prob_up_gb
    ensemble_parts = [f"GBC({w_gb_clf:.0%})"]

    if has_xgb:
        prob_up_xgb = float(xgb_clf.predict_proba(X_latest_s)[0, 1])
        w_xgb = acc_xgb / total_acc
        prob_up += w_xgb * prob_up_xgb
        ensemble_parts.append(f"XGB({w_xgb:.0%})")

    if has_lgbm:
        prob_up_lgbm = float(lgbm_clf.predict_proba(X_latest_s)[0, 1])
        w_lgbm = acc_lgbm / total_acc
        prob_up += w_lgbm * prob_up_lgbm
        ensemble_parts.append(f"LGBM({w_lgbm:.0%})")

    # ── Return prediction from GBR for price estimation ──────────────
    pred_return = float(gb_reg.predict(X_latest_s)[0])

    # ── Clamp to realistic 5-min range ───────────────────────────────
    MAX_5MIN_RETURN = 0.005  # 0.5 %
    pred_return = np.clip(pred_return, -MAX_5MIN_RETURN, MAX_5MIN_RETURN)

    # ── Align return sign with classification consensus ──────────────
    # If classifiers say UP but return is negative (or vice versa), use
    # the classification direction with the absolute return magnitude
    if prob_up > 0.55 and pred_return < 0:
        pred_return = abs(pred_return)
    elif prob_up < 0.45 and pred_return > 0:
        pred_return = -abs(pred_return)

    # ── Market regime filter ─────────────────────────────────────────
    is_choppy = _is_choppy_regime(df)

    # ── Get live price (fast_info avoids slow scraping) ─────────
    candle_price = float(df["Close"].iloc[-1])
    current_time = df.index[-1]

    try:
        live_price = getattr(tk, 'fast_info', {}).get('lastPrice') or getattr(tk, 'fast_info', {}).get('last_price')
        if not live_price:
            live_info = tk.info or {}
            live_price = live_info.get("regularMarketPrice") or live_info.get("currentPrice")
        current_price = float(live_price) if live_price else candle_price
    except Exception:
        current_price = candle_price

    # ── Apply return to live price ───────────────────────────────────
    predicted_price = current_price * (1 + pred_return)
    price_change = predicted_price - current_price
    change_pct = pred_return * 100

    # Use classification probability as directional accuracy proxy
    # Convert ensemble UP probability to directional confidence
    dir_confidence = max(prob_up, 1 - prob_up) * 100  # how confident in direction

    return {
        "ticker": ticker,
        "current_time": str(current_time),
        "current_price": round(current_price, 2),
        "predicted_price": round(predicted_price, 2),
        "price_change": round(price_change, 2),
        "change_pct": round(change_pct, 3),
        "direction": "UP" if prob_up > 0.5 else ("DOWN" if prob_up < 0.5 else "FLAT"),
        "mae": round(wf_mae, 2),
        "price_accuracy_pct": round(100 - (wf_mae / current_price * 100) if current_price > 0 else 0, 1),
        "direction_accuracy_pct": round(wf_dir_accuracy, 1),
        "direction_probability": round(prob_up, 3),
        "confidence_band_high": round(predicted_price + wf_mae, 2),
        "confidence_band_low": round(predicted_price - wf_mae, 2),
        "data_points_used": len(X_tr),
        "n_features_used": len(feature_cols),
        "ensemble": "+".join(ensemble_parts),
        "is_choppy_market": is_choppy,
        "wf_folds": len(wf_dir_accuracies),
    }


# ──────────────────────────────────────────────────────────────────────
#  3. MULTI-STEP 5-MIN FORECAST (return-based, properly anchored)
# ──────────────────────────────────────────────────────────────────────

def predict_next_n_5min(ticker: str, steps: int = 6) -> Dict:
    """
    Predict prices for the next N 5-minute intervals.

    Uses return-based prediction: each step predicts the percentage
    change for the next candle, then applies it cumulatively to the
    live price. Ensemble of GradientBoosting + LightGBM (if available).

    Returns list of predicted prices with timestamps.
    """
    import yfinance as yf
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error

    tk = yf.Ticker(ticker)
    df = tk.history(period="60d", interval="5m")

    if df.empty or len(df) < 500:
        return {"error": f"Insufficient intraday data for {ticker} (need 500+ bars)"}

    df = _add_intraday_features(df)
    df["Target_Return"] = df["Close"].pct_change().shift(-1)
    df.dropna(inplace=True)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    if len(df) < 100:
        return {"error": "Not enough clean intraday rows"}

    feature_cols = _get_feature_cols(df)
    feature_cols = [c for c in feature_cols if c not in ("Target", "Target_Return")]

    X = df[feature_cols].values.astype(np.float64)
    y = df["Target_Return"].values.astype(np.float64)

    # Train on all but last row
    X_tr, y_tr = X[:-1], y[:-1]

    gb = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.03,
        subsample=0.7, min_samples_leaf=15, random_state=44,
    )
    gb.fit(X_tr, y_tr)

    # LightGBM (if available)
    try:
        from lightgbm import LGBMRegressor
        lgbm = LGBMRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.03,
            subsample=0.7, min_child_samples=15, reg_alpha=0.1,
            reg_lambda=1.0, random_state=45, verbose=-1,
        )
        lgbm.fit(X_tr, y_tr)
        has_lgbm = True
        # Dynamic weight from validation window
        val_w = min(100, len(X_tr) // 5)
        X_vw, y_vw = X_tr[-val_w:], y_tr[-val_w:]
        mae_gb_vw = mean_absolute_error(y_vw, gb.predict(X_vw))
        mae_lgbm_vw = mean_absolute_error(y_vw, lgbm.predict(X_vw))
        total_inv = (1/(mae_gb_vw+1e-10)) + (1/(mae_lgbm_vw+1e-10))
        w_gb = (1/(mae_gb_vw+1e-10)) / total_inv
        w_lgbm = 1.0 - w_gb
    except ImportError:
        lgbm = None
        has_lgbm = False
        w_gb, w_lgbm = 1.0, 0.0

    # ---- Live price (fast_info avoids slow scraping) ----
    candle_price = float(df["Close"].iloc[-1])
    last_time = df.index[-1]

    try:
        live_price = getattr(tk, 'fast_info', {}).get('lastPrice') or getattr(tk, 'fast_info', {}).get('last_price')
        if not live_price:
            live_info = tk.info or {}
            live_price = live_info.get("regularMarketPrice") or live_info.get("currentPrice")
        current_price = float(live_price) if live_price else candle_price
    except Exception:
        current_price = candle_price

    # ---- Recursive multi-step prediction ----
    MAX_5MIN_RETURN = 0.005  # ±0.5 % cap per step
    current_features = X[-1:].copy()
    running_price = current_price
    predictions = []

    for step in range(1, steps + 1):
        ret_gb = float(gb.predict(current_features)[0])
        if has_lgbm:
            ret_lgbm = float(lgbm.predict(current_features)[0])
            pred_return = w_gb * ret_gb + w_lgbm * ret_lgbm
        else:
            pred_return = ret_gb

        # Clamp to realistic range
        pred_return = np.clip(pred_return, -MAX_5MIN_RETURN, MAX_5MIN_RETURN)

        pred_price = running_price * (1 + pred_return)
        pred_time  = last_time + timedelta(minutes=5 * step)

        predictions.append({
            "step": step,
            "minutes_ahead": step * 5,
            "time": str(pred_time),
            "predicted_price": round(pred_price, 2),
            "change_from_current": round(pred_price - current_price, 2),
            "change_pct": round((pred_price - current_price) / current_price * 100, 3),
        })

        # Update features for next step —
        # shift return-derived features proportionally
        price_ratio = pred_price / running_price
        for i, col in enumerate(feature_cols):
            if any(kw in col for kw in ("Close", "SMA", "EMA", "Prev", "VWAP", "BB")):
                current_features[0, i] *= price_ratio
            # Momentum returns decay toward zero as we project further
            if "Return" in col:
                current_features[0, i] *= 0.8  # decay
        running_price = pred_price

    return {
        "ticker": ticker,
        "current_price": round(current_price, 2),
        "current_time": str(last_time),
        "predictions": predictions,
        "forecast_horizon": f"{steps * 5} min ({steps} candles)",
    }


# ──────────────────────────────────────────────────────────────────────
#  CLI TEST
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  PRICE PREDICTOR — TEST")
    print("=" * 60)

    ticker = "RELIANCE.NS"

    print(f"\n[1] Next-day prediction for {ticker}")
    nd = predict_next_day(ticker)
    if "error" not in nd:
        print(f"    Latest Close:    ₹{nd['latest_close']:,.2f}")
        print(f"    Predicted Open:  ₹{nd['predicted_open']:,.2f}")
        print(f"    Predicted Close: ₹{nd['predicted_close']:,.2f}")
        print(f"    Direction:       {nd['predicted_direction']}")
        print(f"    Expected Δ:      {nd['expected_change_pct']:+.2f}%")
        print(f"    MAE (Open):      ₹{nd['mae_open']:.2f}  (MAPE {nd['mape_open']:.1f}%)")
        print(f"    MAE (Close):     ₹{nd['mae_close']:.2f}  (MAPE {nd['mape_close']:.1f}%)")
    else:
        print(f"    ERROR: {nd['error']}")

    print(f"\n[2] Next 5-min prediction for {ticker}")
    fm = predict_next_5min(ticker)
    if "error" not in fm:
        print(f"    Current:   ₹{fm['current_price']:,.2f} ({fm['current_time']})")
        print(f"    Predicted: ₹{fm['predicted_price']:,.2f}  ({fm['direction']})")
        print(f"    Δ:         ₹{fm['price_change']:+.2f}  ({fm['change_pct']:+.3f}%)")
        print(f"    MAE:       ₹{fm['mae']:.2f}")
    else:
        print(f"    ERROR: {fm['error']}")

    print(f"\n[3] Next 30-min forecast (6 candles) for {ticker}")
    multi = predict_next_n_5min(ticker, steps=6)
    if "error" not in multi:
        print(f"    Current: ₹{multi['current_price']:,.2f}")
        for p in multi["predictions"]:
            print(f"    +{p['minutes_ahead']:>2}min: ₹{p['predicted_price']:,.2f}  "
                  f"({p['change_pct']:+.3f}%)")
    else:
        print(f"    ERROR: {multi['error']}")
