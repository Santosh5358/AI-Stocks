"""
GaizAlgo V2 Alpha — Multi-Factor Confluence Signal Engine
==========================================================

A rule-based technical-analysis overlay that generates BUY / SELL signals
only when multiple independent factors agree (confluence).  Designed to
complement the ML-based stacking-ensemble pipeline by providing a second,
purely TA-driven opinion.

Confluence Factors (10 total, each votes +1 / 0 / -1):
 1. EMA Ribbon alignment  (5 / 13 / 21 / 55)
 2. EMA 5-13 crossover    (recent bullish/bearish cross)
 3. RSI momentum zones    (14-period with trend check)
 4. MACD histogram shift  (acceleration / deceleration)
 5. Supertrend            (ATR-based dynamic trend)
 6. Volume confirmation   (relative volume on move day)
 7. ADX trend strength    (filter — weakens score if < 20)
 8. Stochastic crossover  (%K / %D in extreme zones)
 9. VWAP bias             (price vs VWAP)
10. Bollinger Band context (squeeze / expansion + position)

Signal rules:
  STRONG BUY  : score >= 7  and ADX > 20
  BUY         : score >= 5  and ADX > 20
  WEAK BUY    : score >= 3  and ADX > 20
  NEUTRAL     : -2 to +2    or ADX < 15
  WEAK SELL   : score <= -3 and ADX > 20
  SELL        : score <= -5 and ADX > 20
  STRONG SELL : score <= -7 and ADX > 20
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("gaizalgo")

# ---------------------------------------------------------------------------
# Helper: Supertrend (not in the existing feature engine)
# ---------------------------------------------------------------------------

def _supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
                ) -> Tuple[pd.Series, pd.Series]:
    """
    Compute Supertrend indicator.
    Returns (supertrend_line, direction)  where direction = +1 (bullish) / -1 (bearish).
    """
    hl2 = (df["High"] + df["Low"]) / 2
    atr = df["High"].combine(df["Close"].shift(1), max) - df["Low"].combine(df["Close"].shift(1), min)
    atr = atr.rolling(period).mean()

    upper_band = hl2 + multiplier * atr
    lower_band = hl2 - multiplier * atr

    st = pd.Series(np.nan, index=df.index, dtype=float)
    direction = pd.Series(1, index=df.index, dtype=int)

    for i in range(period, len(df)):
        prev_st = st.iloc[i - 1]
        prev_dir = direction.iloc[i - 1]
        ub = upper_band.iloc[i]
        lb = lower_band.iloc[i]
        close = df["Close"].iloc[i]
        prev_close = df["Close"].iloc[i - 1]

        # Adjust bands (ratchet logic)
        if not np.isnan(prev_st):
            if prev_dir == 1:  # was bullish
                lb = max(lb, st.iloc[i - 1]) if close > st.iloc[i - 1] else lb
            else:
                ub = min(ub, st.iloc[i - 1]) if close < st.iloc[i - 1] else ub

        if close > ub:
            direction.iloc[i] = 1
            st.iloc[i] = lb
        elif close < lb:
            direction.iloc[i] = -1
            st.iloc[i] = ub
        else:
            direction.iloc[i] = prev_dir
            st.iloc[i] = lb if prev_dir == 1 else ub

    return st, direction


# ---------------------------------------------------------------------------
# Data-class holding the result for one ticker
# ---------------------------------------------------------------------------

@dataclass
class GaizSignal:
    """Signal output for a single ticker / bar."""
    ticker: str = ""
    signal: str = "NEUTRAL"         # STRONG BUY / BUY / WEAK BUY / NEUTRAL / WEAK SELL / SELL / STRONG SELL
    confluence_score: int = 0       # -10 … +10
    quality: float = 0.0            # |score| / 10  (0-1)
    factors: Dict[str, int] = field(default_factory=dict)  # factor_name → vote
    sl_price: float = 0.0           # Supertrend-based stop-loss
    target_price: float = 0.0       # ATR-based take-profit
    adx: float = 0.0
    rsi: float = 0.0
    supertrend_dir: int = 0         # +1 / -1

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "gaiz_signal": self.signal,
            "gaiz_score": self.confluence_score,
            "gaiz_quality": round(self.quality, 2),
            "gaiz_factors": self.factors,
            "gaiz_sl": round(self.sl_price, 2),
            "gaiz_target": round(self.target_price, 2),
            "gaiz_adx": round(self.adx, 1),
            "gaiz_rsi": round(self.rsi, 1),
            "gaiz_supertrend_dir": self.supertrend_dir,
        }


# ---------------------------------------------------------------------------
# Core indicator computations (in-place on DataFrame)
# ---------------------------------------------------------------------------

def _ensure_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all needed TA columns if not already present."""
    c = df["Close"]
    h = df["High"]
    lo = df["Low"]
    v = df["Volume"].astype(float)

    # --- EMAs ---
    for span in (5, 13, 21, 55):
        col = f"_EMA{span}"
        if col not in df.columns:
            df[col] = c.ewm(span=span, adjust=False).mean()

    # --- RSI 14 ---
    if "_RSI14" not in df.columns:
        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df["_RSI14"] = 100 - 100 / (1 + rs)

    # --- MACD (12, 26, 9) ---
    if "_MACD_Hist" not in df.columns:
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        df["_MACD_Hist"] = macd_line - signal_line

    # --- ADX (14) ---
    if "_ADX" not in df.columns:
        tr1 = h - lo
        tr2 = (h - c.shift(1)).abs()
        tr3 = (lo - c.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr14 = tr.rolling(14).mean()

        up_move = h - h.shift(1)
        dn_move = lo.shift(1) - lo
        plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
        plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(14).mean() / atr14
        minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(14).mean() / atr14
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        df["_ADX"] = dx.rolling(14).mean()

    # --- Stochastic (14, 3) ---
    if "_StochK" not in df.columns:
        low14 = lo.rolling(14).min()
        high14 = h.rolling(14).max()
        df["_StochK"] = 100 * (c - low14) / (high14 - low14).replace(0, np.nan)
        df["_StochD"] = df["_StochK"].rolling(3).mean()

    # --- Bollinger Bands (20, 2) ---
    if "_BB_Upper" not in df.columns:
        sma20 = c.rolling(20).mean()
        std20 = c.rolling(20).std()
        df["_BB_Upper"] = sma20 + 2 * std20
        df["_BB_Lower"] = sma20 - 2 * std20
        df["_BB_Width"] = (df["_BB_Upper"] - df["_BB_Lower"]) / sma20
        df["_BB_PctB"] = (c - df["_BB_Lower"]) / (df["_BB_Upper"] - df["_BB_Lower"]).replace(0, np.nan)

    # --- VWAP (cumulative intraday-style; for daily data use rolling proxy) ---
    if "_VWAP" not in df.columns:
        tp = (h + lo + c) / 3
        cum_tp_vol = (tp * v).rolling(20).sum()
        cum_vol = v.rolling(20).sum().replace(0, np.nan)
        df["_VWAP"] = cum_tp_vol / cum_vol

    # --- Relative Volume (20-day) ---
    if "_RelVol" not in df.columns:
        vol_sma = v.rolling(20).mean().replace(0, np.nan)
        df["_RelVol"] = v / vol_sma

    # --- ATR 14 ---
    if "_ATR14" not in df.columns:
        tr1 = h - lo
        tr2 = (h - c.shift(1)).abs()
        tr3 = (lo - c.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["_ATR14"] = tr.rolling(14).mean()

    # --- Supertrend ---
    if "_ST_Dir" not in df.columns:
        st_line, st_dir = _supertrend(df, period=10, multiplier=3.0)
        df["_ST_Line"] = st_line
        df["_ST_Dir"] = st_dir

    return df


# ---------------------------------------------------------------------------
# Individual factor scorers (each returns +1 / 0 / -1)
# ---------------------------------------------------------------------------

def _score_ema_ribbon(row, prev_row) -> int:
    """EMA 5 > 13 > 21 > 55 = bullish ribbon (+1), reverse = bearish (-1)."""
    e5, e13, e21, e55 = row["_EMA5"], row["_EMA13"], row["_EMA21"], row["_EMA55"]
    if e5 > e13 > e21 > e55:
        return 1
    if e5 < e13 < e21 < e55:
        return -1
    return 0


def _score_ema_cross(row, prev_row) -> int:
    """EMA5/13 crossover in last bar."""
    cur_diff = row["_EMA5"] - row["_EMA13"]
    prev_diff = prev_row["_EMA5"] - prev_row["_EMA13"]
    if cur_diff > 0 and prev_diff <= 0:
        return 1   # bullish cross
    if cur_diff < 0 and prev_diff >= 0:
        return -1  # bearish cross
    return 0


def _score_rsi(row, prev_row) -> int:
    """RSI momentum zone with trend awareness."""
    rsi = row["_RSI14"]
    prev_rsi = prev_row["_RSI14"]
    if np.isnan(rsi):
        return 0
    # Extreme contrarian zones
    if rsi < 25:
        return 1   # heavily oversold → likely bounce
    if rsi > 75:
        return -1  # heavily overbought → likely pullback
    # Trending zones
    if 50 < rsi <= 70 and rsi > prev_rsi:
        return 1   # bullish momentum
    if 30 <= rsi < 50 and rsi < prev_rsi:
        return -1  # bearish momentum
    return 0


def _score_macd_hist(row, prev_row) -> int:
    """MACD histogram direction: accelerating = strong signal."""
    hist = row["_MACD_Hist"]
    prev_hist = prev_row["_MACD_Hist"]
    if np.isnan(hist) or np.isnan(prev_hist):
        return 0
    if hist > 0 and hist > prev_hist:
        return 1   # positive and growing
    if hist < 0 and hist < prev_hist:
        return -1  # negative and falling
    return 0


def _score_supertrend(row) -> int:
    """Supertrend direction."""
    d = row.get("_ST_Dir", 0)
    if d == 1:
        return 1
    if d == -1:
        return -1
    return 0


def _score_volume(row, prev_row) -> int:
    """Volume confirmation: relative volume > 1.2 on a directional day."""
    rel_vol = row.get("_RelVol", 1.0)
    if np.isnan(rel_vol) or rel_vol < 1.2:
        return 0   # no volume confirmation
    daily_return = (row["Close"] - prev_row["Close"]) / prev_row["Close"] if prev_row["Close"] > 0 else 0
    if daily_return > 0.002:
        return 1   # high volume on up day
    if daily_return < -0.002:
        return -1  # high volume on down day
    return 0


def _score_stochastic(row, prev_row) -> int:
    """Stochastic %K/%D crossover in extreme zones."""
    k, d = row["_StochK"], row["_StochD"]
    pk, pd_ = prev_row["_StochK"], prev_row["_StochD"]
    if any(np.isnan(x) for x in (k, d, pk, pd_)):
        return 0
    # Bullish: %K crosses above %D in oversold zone
    if k > d and pk <= pd_ and k < 30:
        return 1
    # Bearish: %K crosses below %D in overbought zone
    if k < d and pk >= pd_ and k > 70:
        return -1
    return 0


def _score_vwap(row) -> int:
    """Price above VWAP = bullish, below = bearish."""
    vwap = row.get("_VWAP", np.nan)
    if np.isnan(vwap) or vwap <= 0:
        return 0
    pct = (row["Close"] - vwap) / vwap
    if pct > 0.005:
        return 1
    if pct < -0.005:
        return -1
    return 0


def _score_bollinger(row, prev_row) -> int:
    """BB context: position within bands + width dynamics."""
    pctb = row.get("_BB_PctB", np.nan)
    width = row.get("_BB_Width", np.nan)
    prev_width = prev_row.get("_BB_Width", np.nan)
    if any(np.isnan(x) for x in (pctb, width, prev_width)):
        return 0
    expanding = width > prev_width
    # Near lower band on expansion → potential reversal buy
    if pctb < 0.15 and expanding:
        return 1
    # Near upper band on expansion → potential reversal sell
    if pctb > 0.85 and expanding:
        return -1
    return 0


# ---------------------------------------------------------------------------
# Main signal generator
# ---------------------------------------------------------------------------

_FACTOR_FUNCS = [
    ("ema_ribbon",   True),
    ("ema_cross",    True),
    ("rsi",          True),
    ("macd_hist",    True),
    ("supertrend",   False),  # no prev_row needed
    ("volume",       True),
    ("stochastic",   True),
    ("vwap",         False),
    ("bollinger",    True),
]

# Map factor names → scorer functions
_SCORERS = {
    "ema_ribbon":  _score_ema_ribbon,
    "ema_cross":   _score_ema_cross,
    "rsi":         _score_rsi,
    "macd_hist":   _score_macd_hist,
    "supertrend":  _score_supertrend,
    "volume":      _score_volume,
    "stochastic":  _score_stochastic,
    "vwap":        _score_vwap,
    "bollinger":   _score_bollinger,
}


def compute_signal(df: pd.DataFrame, ticker: str = "") -> Optional[GaizSignal]:
    """
    Compute the GaizAlgo V2 Alpha confluence signal on the **last bar** of *df*.

    Parameters
    ----------
    df : DataFrame with columns Open, High, Low, Close, Volume (min ~60 rows).
    ticker : optional label for logging.

    Returns
    -------
    GaizSignal or None if insufficient data.
    """
    if df is None or len(df) < 60:
        log.debug("%s: insufficient data (%s rows)", ticker, len(df) if df is not None else 0)
        return None

    df = df.copy()
    df = _ensure_indicators(df)

    row = df.iloc[-1]
    prev = df.iloc[-2]

    factors: Dict[str, int] = {}

    # Score each factor
    for name, needs_prev in _FACTOR_FUNCS:
        fn = _SCORERS[name]
        try:
            if needs_prev:
                factors[name] = fn(row, prev)
            else:
                factors[name] = fn(row)
        except Exception:
            factors[name] = 0

    raw_score = sum(factors.values())  # range: -9 to +9 (9 factors)

    # ADX filter — penalise signal in low-trend environments
    adx_val = row.get("_ADX", 0)
    if np.isnan(adx_val):
        adx_val = 0.0
    adx_penalty = 0
    if adx_val < 15:
        adx_penalty = -2 if raw_score > 0 else 2  # pull toward neutral
    elif adx_val < 20:
        adx_penalty = -1 if raw_score > 0 else 1

    final_score = raw_score + adx_penalty
    final_score = max(-10, min(10, final_score))

    # Signal label
    if final_score >= 7:
        signal = "STRONG BUY"
    elif final_score >= 5:
        signal = "BUY"
    elif final_score >= 3:
        signal = "WEAK BUY"
    elif final_score <= -7:
        signal = "STRONG SELL"
    elif final_score <= -5:
        signal = "SELL"
    elif final_score <= -3:
        signal = "WEAK SELL"
    else:
        signal = "NEUTRAL"

    # Supertrend-based stop-loss / ATR-based target
    st_line = row.get("_ST_Line", np.nan)
    atr = row.get("_ATR14", np.nan)
    price = row["Close"]
    sl = st_line if not np.isnan(st_line) else 0.0
    target = 0.0
    if not np.isnan(atr) and atr > 0:
        if final_score > 0:
            target = round(price + 2.0 * atr, 2)  # 2× ATR upside target
        elif final_score < 0:
            target = round(price - 2.0 * atr, 2)

    sig = GaizSignal(
        ticker=ticker,
        signal=signal,
        confluence_score=final_score,
        quality=round(abs(final_score) / 10.0, 2),
        factors=factors,
        sl_price=round(sl, 2),
        target_price=target,
        adx=adx_val,
        rsi=row.get("_RSI14", 0.0) if not np.isnan(row.get("_RSI14", 0.0)) else 0.0,
        supertrend_dir=int(row.get("_ST_Dir", 0)),
    )
    log.debug("%s gaiz → %s (score=%d, quality=%.2f)",
              ticker, signal, final_score, sig.quality)
    return sig


# ---------------------------------------------------------------------------
# Convenience: fetch data and compute signal in one call
# ---------------------------------------------------------------------------

def quick_signal(ticker: str, lookback_days: int = 200) -> Optional[GaizSignal]:
    """
    Fetch OHLCV from yfinance and compute GaizAlgo signal.
    Lightweight — no ML, no model files needed.
    """
    try:
        import yfinance as yf
        tk = yf.Ticker(ticker)
        df = tk.history(period=f"{lookback_days}d", auto_adjust=True)
        if df is None or df.empty:
            return None
        df = df.rename(columns={"Stock Splits": "Stock_Splits"})
        return compute_signal(df, ticker=ticker)
    except Exception as exc:
        log.warning("quick_signal(%s) failed: %s", ticker, exc)
        return None
