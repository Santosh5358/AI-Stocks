"""
Stock Ranking Algorithm
=======================
Combines six factor signals into a composite score and ranks stocks.

Factors & weights (configurable):
    0.30 × technical_strength   – aggregate of TA indicators
    0.30 × sentiment_score      – FinBERT news sentiment
    0.20 × momentum             – multi-horizon price momentum
    0.10 × earnings_growth      – EPS surprise & YoY growth
    0.10 × volatility_adjustment – low vol = better (risk-reward)

Volume spikes are used as an additional signal inside the technical
strength and momentum sub-scores.

Output columns:
    ticker | score | buy_probability | risk_level | recommendation

Usage:
    # Rank default 20-stock universe
    python stock_ranker.py

    # Custom tickers, top 10
    python stock_ranker.py --tickers AAPL MSFT GOOGL TSLA --top 10

    # With live FinBERT sentiment (requires transformers + torch)
    python stock_ranker.py --sentiment

    # Custom weights
    python stock_ranker.py --weights 0.25 0.25 0.25 0.15 0.10
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Project imports ──────────────────────────────────────────────────
from data.pipeline import DataPipeline
from features.engineering import FeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DEFAULT_UNIVERSE: List[str] = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "TSLA", "JPM", "V", "MA",
    "UNH", "JNJ", "WMT", "PG", "HD",
    "BAC", "XOM", "COST", "ABBV", "CRM",
]

# ══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════

@dataclass
class RankerWeights:
    """Factor weights – must sum to 1.0."""
    technical: float = 0.30
    sentiment: float = 0.30
    momentum: float = 0.20
    earnings: float = 0.10
    volatility: float = 0.10

    def as_tuple(self) -> Tuple[float, ...]:
        return (self.technical, self.sentiment, self.momentum,
                self.earnings, self.volatility)

    def validate(self) -> None:
        total = sum(self.as_tuple())
        if not math.isclose(total, 1.0, abs_tol=1e-4):
            raise ValueError(
                f"Weights must sum to 1.0, got {total:.4f}: {self.as_tuple()}"
            )


# ══════════════════════════════════════════════════════════════════════
# 1. FACTOR CALCULATORS  (each returns a float in [-1, +1] or [0, 1])
# ══════════════════════════════════════════════════════════════════════

def _clip(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def _safe_val(series: pd.Series, col: str, default: float = 0.0) -> float:
    """Get the last available value from a column, or default."""
    if col in series.index and pd.notna(series[col]):
        return float(series[col])
    return default


# ── 1a. Technical Strength ───────────────────────────────────────────

def compute_technical_strength(row: pd.Series, df: pd.DataFrame) -> float:
    """
    Aggregate multiple TA signals into a single score ∈ [-1, +1].

    Positive contributions  (bullish):
        RSI in 40–70, MACD > 0, ADX > 25, price > SMA_50,
        Aroon_Up > Aroon_Down, Stoch_K cross up, CMF > 0,
        volume spike (relative volume > 1.5).

    Negative contributions  (bearish): opposites of the above.
    """
    signals: List[float] = []

    # RSI
    rsi = _safe_val(row, "RSI", 50)
    if rsi < 30:
        signals.append(-1.0)  # oversold (contrarian bullish, but bearish trend)
    elif rsi < 40:
        signals.append(-0.3)
    elif rsi <= 60:
        signals.append(0.3)   # neutral-bullish
    elif rsi <= 70:
        signals.append(0.5)   # strong momentum
    else:
        signals.append(-0.5)  # overbought → bearish

    # MACD histogram
    macd = _safe_val(row, "MACD", 0)
    signals.append(_clip(macd * 20, -1, 1))  # scale to [-1,1]

    # ADX (trend strength)
    adx = _safe_val(row, "ADX", 0)
    # ADX > 25 = strong trend; combine with direction from return
    ret = _safe_val(row, "Return", 0)
    if adx > 25:
        signals.append(0.5 if ret > 0 else -0.5)
    else:
        signals.append(0.0)  # weak trend

    # Price vs SMA_50
    close = _safe_val(row, "Close", 0)
    sma50 = _safe_val(row, "SMA_50", close)
    if sma50 > 0:
        ratio = (close - sma50) / sma50
        signals.append(_clip(ratio * 10, -1, 1))

    # Aroon
    aroon_up = _safe_val(row, "Aroon_Up", 50)
    aroon_down = _safe_val(row, "Aroon_Down", 50)
    aroon_diff = (aroon_up - aroon_down) / 100.0  # ∈ [-1, 1]
    signals.append(aroon_diff)

    # Stochastic
    stoch_k = _safe_val(row, "Stoch_K", 50)
    stoch_d = _safe_val(row, "Stoch_D", 50)
    if stoch_k > stoch_d and stoch_k < 80:
        signals.append(0.4)
    elif stoch_k < stoch_d and stoch_k > 20:
        signals.append(-0.4)
    else:
        signals.append(0.0)

    # CMF (Chaikin Money Flow)
    cmf = _safe_val(row, "CMF", 0)
    signals.append(_clip(cmf * 5, -1, 1))

    # Bollinger %B — near lower band = potential reversal, near upper = overbought
    bb_pct = _safe_val(row, "BB_Pct", 0.5)
    if bb_pct < 0.2:
        signals.append(-0.3)  # near lower band
    elif bb_pct > 0.8:
        signals.append(-0.2)  # near upper band
    elif 0.4 <= bb_pct <= 0.7:
        signals.append(0.3)   # healthy middle zone
    else:
        signals.append(0.0)

    # CCI
    cci = _safe_val(row, "CCI", 0)
    signals.append(_clip(cci / 200, -1, 1))

    # Volume spike bonus
    rel_vol = _safe_val(row, "Rel_Volume_20", 1.0)
    if rel_vol > 2.0 and ret > 0:
        signals.append(0.5)   # high volume + up → conviction
    elif rel_vol > 2.0 and ret < 0:
        signals.append(-0.5)  # high volume + down → selling pressure
    else:
        signals.append(0.0)

    return _clip(float(np.mean(signals)), -1, 1)


# ── 1b. Sentiment Score ─────────────────────────────────────────────

def compute_sentiment_score(
    ticker: str,
    row: pd.Series,
    use_live: bool = False,
) -> float:
    """
    Return sentiment ∈ [-1, +1].
    If live=True, attempts FinBERT via news_sentiment_scorer.
    Otherwise falls back to any pre-computed columns in row, or 0.
    """
    if use_live:
        try:
            from news_sentiment_scorer import NewsSentimentScorer
            scorer = NewsSentimentScorer()
            daily = scorer.score_ticker(ticker)
            if not daily.empty:
                return _clip(float(daily["sentiment_score"].mean()), -1, 1)
        except Exception as exc:
            logger.debug("Live sentiment failed for %s: %s", ticker, exc)

    # Fall back to pre-merged sentiment columns
    score = _safe_val(row, "Sentiment_Score", np.nan)
    if not np.isnan(score):
        return _clip(score, -1, 1)

    # Synthetic fallback: mild positive bias
    return 0.0


# ── 1c. Momentum ────────────────────────────────────────────────────

def compute_momentum(row: pd.Series, df: pd.DataFrame) -> float:
    """
    Multi-horizon momentum ∈ [-1, +1].
    Combines 5-day, 10-day, 20-day rolling returns + ROC + volume trend.
    """
    signals: List[float] = []

    # Rolling returns
    for w in [5, 10, 20]:
        col = f"Return_RollMean_{w}"
        rm = _safe_val(row, col, 0)
        # Scale: 0.5% daily mean ≈ very strong, map to [-1,1]
        signals.append(_clip(rm * 200, -1, 1))

    # Rate-of-change
    roc = _safe_val(row, "ROC", 0)
    signals.append(_clip(roc / 20, -1, 1))  # 20% ROC → max

    # TSI (True Strength Index)
    tsi = _safe_val(row, "TSI", 0)
    signals.append(_clip(tsi / 40, -1, 1))

    # Volume momentum (is money flowing in?)
    up_down_ratio = _safe_val(row, "Up_Down_Vol_Ratio", 1.0)
    if up_down_ratio > 1.5:
        signals.append(0.5)
    elif up_down_ratio < 0.67:
        signals.append(-0.5)
    else:
        signals.append(0.0)

    # OBV trend (compare current vs 20-day ago)
    if "OBV" in df.columns and len(df) >= 20:
        obv_now = df["OBV"].iloc[-1]
        obv_20 = df["OBV"].iloc[-20]
        if obv_20 != 0:
            obv_chg = (obv_now - obv_20) / abs(obv_20)
            signals.append(_clip(obv_chg * 5, -1, 1))

    return _clip(float(np.mean(signals)), -1, 1)


# ── 1d. Earnings Growth ─────────────────────────────────────────────

def compute_earnings_growth(row: pd.Series, info: Dict) -> float:
    """
    Earnings strength ∈ [-1, +1].
    Uses: last EPS surprise %, revenue growth, earnings growth from info.
    """
    signals: List[float] = []

    # EPS surprise
    surprise = _safe_val(row, "Last_Surprise_Pct", 0)
    # A 10% beat → strong positive
    signals.append(_clip(surprise / 15, -1, 1))

    # Earnings growth from yfinance info
    eg = info.get("earningsGrowth")  # e.g. 0.15 = 15%
    if eg is not None and not (isinstance(eg, float) and math.isnan(eg)):
        signals.append(_clip(float(eg) * 2, -1, 1))

    # Revenue growth
    rg = info.get("revenueGrowth")
    if rg is not None and not (isinstance(rg, float) and math.isnan(rg)):
        signals.append(_clip(float(rg) * 2, -1, 1))

    # Earnings proximity: if close to earnings, slightly reduce confidence
    days_to = _safe_val(row, "Days_To_Earnings", 999)
    if 0 < days_to <= 5:
        signals.append(-0.2)  # uncertainty premium
    elif days_to < 0 and abs(days_to) <= 3 and surprise > 0:
        signals.append(0.3)   # post-beat optimism

    if not signals:
        return 0.0
    return _clip(float(np.mean(signals)), -1, 1)


# ── 1e. Volatility Adjustment ───────────────────────────────────────

def compute_volatility_adjustment(row: pd.Series) -> float:
    """
    Volatility factor ∈ [-1, +1].
    LOW volatility → positive (better risk-adjusted return potential).
    HIGH volatility → negative (more risk).

    Uses realised vol, Garman-Klass vol, ATR%.
    """
    signals: List[float] = []

    # Realised vol (20-day, annualised) — median stock ≈ 25%, range 10-80%
    rv20 = _safe_val(row, "Realised_Vol_20", 0.25)
    # 15% → good (+0.6), 25% → neutral (0), 50% → bad (-0.8)
    rv_score = _clip((0.30 - rv20) / 0.25, -1, 1)
    signals.append(rv_score)

    # Garman-Klass vol (20-day)
    gk20 = _safe_val(row, "GK_Vol_20", 0.25)
    gk_score = _clip((0.30 - gk20) / 0.25, -1, 1)
    signals.append(gk_score)

    # ATR as % of price — smaller = less volatile
    atr_pct = _safe_val(row, "ATR_Pct", 0.02)
    # 1% ATR → good, 3% → bad
    atr_score = _clip((0.02 - atr_pct) / 0.02, -1, 1)
    signals.append(atr_score)

    # Vol ratio (5/20) — ratio > 1 means vol expanding → riskier
    vol_ratio = _safe_val(row, "Vol_Ratio_5_20", 1.0)
    if vol_ratio > 1.3:
        signals.append(-0.5)  # vol expanding
    elif vol_ratio < 0.7:
        signals.append(0.4)   # vol contracting
    else:
        signals.append(0.0)

    return _clip(float(np.mean(signals)), -1, 1)


# ══════════════════════════════════════════════════════════════════════
# 2. COMPOSITE SCORER
# ══════════════════════════════════════════════════════════════════════

def _score_to_buy_probability(score: float) -> float:
    """
    Map composite score ∈ [-1, +1] to buy probability ∈ [0, 1]
    via sigmoid-like mapping:  prob = 1 / (1 + exp(-4 * score))
    """
    return round(1.0 / (1.0 + math.exp(-4.0 * score)), 4)


def _score_to_risk_level(vol_adj: float, composite: float) -> str:
    """
    Assign risk level based on volatility adjustment and composite score.
    """
    # vol_adj: positive = low vol, negative = high vol
    if vol_adj < -0.4:
        return "HIGH"
    elif vol_adj < 0.0:
        return "MEDIUM-HIGH"
    elif vol_adj < 0.3:
        return "MEDIUM"
    elif vol_adj < 0.6:
        return "MEDIUM-LOW"
    else:
        return "LOW"


def _score_to_recommendation(score: float) -> str:
    """Map composite score to BUY / HOLD / SELL."""
    if score >= 0.15:
        return "BUY"
    elif score <= -0.15:
        return "SELL"
    return "HOLD"


# ══════════════════════════════════════════════════════════════════════
# 3. STOCK RANKER  (main class)
# ══════════════════════════════════════════════════════════════════════

class StockRanker:
    """
    Fetch data for a universe of tickers, compute factor sub-scores,
    combine into a weighted composite, and output a ranked table.

    Parameters
    ----------
    weights : RankerWeights
        Factor weights.
    lookback_days : int
        How many calendar days of history to fetch.
    use_live_sentiment : bool
        If True, runs FinBERT on live headlines.
    """

    def __init__(
        self,
        weights: Optional[RankerWeights] = None,
        lookback_days: int = 365,
        use_live_sentiment: bool = False,
    ):
        self.weights = weights or RankerWeights()
        self.weights.validate()
        self.lookback_days = lookback_days
        self.use_live_sentiment = use_live_sentiment

    # ------------------------------------------------------------------ #
    #  Build features for one ticker
    # ------------------------------------------------------------------ #
    def _build_features(self, ticker: str) -> Optional[Tuple[pd.DataFrame, Dict]]:
        """
        Fetch OHLCV, compute all features, return (feature_df, info_dict).
        Returns None on failure.
        """
        # +1 day because yfinance treats 'end' as exclusive
        end = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")
        start = (datetime.today() - timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")

        try:
            dp = DataPipeline(ticker, start=start, end=end)
            df = dp.fetch()
            df = DataPipeline.clean(df)
        except Exception as exc:
            logger.warning("Data fetch failed for %s: %s", ticker, exc)
            return None

        if len(df) < 60:
            logger.warning("Insufficient data for %s (%d rows)", ticker, len(df))
            return None

        # Earnings
        earnings_df = pd.DataFrame()
        try:
            earnings_df = dp.fetch_earnings()
        except Exception:
            pass

        # Sentiment (pre-compute synthetic so columns exist)
        sentiment_df = None
        try:
            from news.sentiment import NewsSentimentAnalyzer
            sentiment_df = NewsSentimentAnalyzer.generate_synthetic_sentiment(
                df.index, seed=hash(ticker) % 2**31,
            )
        except Exception:
            pass

        # Feature engineering
        fe = FeatureEngineer(lag_days=5, rolling_windows=[5, 10, 20])
        try:
            df = fe.build(df, sentiment_df=sentiment_df, earnings_df=earnings_df)
        except Exception as exc:
            logger.warning("Feature engineering failed for %s: %s", ticker, exc)
            return None

        # Fundamentals
        info: Dict = {}
        try:
            info = dp.fetch_info()
        except Exception:
            pass

        return df, info

    # ------------------------------------------------------------------ #
    #  Score one ticker
    # ------------------------------------------------------------------ #
    def _score_one(self, ticker: str) -> Optional[Dict]:
        result = self._build_features(ticker)
        if result is None:
            return None

        df, info = result
        latest = df.iloc[-1]

        tech  = compute_technical_strength(latest, df)
        sent  = compute_sentiment_score(ticker, latest, use_live=self.use_live_sentiment)
        mom   = compute_momentum(latest, df)
        earn  = compute_earnings_growth(latest, info)
        vol   = compute_volatility_adjustment(latest)

        w = self.weights
        composite = (
            w.technical * tech
            + w.sentiment * sent
            + w.momentum * mom
            + w.earnings * earn
            + w.volatility * vol
        )
        composite = _clip(composite, -1, 1)

        buy_prob = _score_to_buy_probability(composite)
        risk = _score_to_risk_level(vol, composite)
        rec = _score_to_recommendation(composite)

        return {
            "ticker": ticker,
            "score": round(composite, 4),
            "buy_probability": buy_prob,
            "risk_level": risk,
            "recommendation": rec,
            # Sub-scores for diagnostics
            "technical_strength": round(tech, 4),
            "sentiment_score": round(sent, 4),
            "momentum": round(mom, 4),
            "earnings_growth": round(earn, 4),
            "volatility_adjustment": round(vol, 4),
            "close": round(float(latest["Close"]), 2),
            "date": str(df.index[-1].date()),
        }

    # ------------------------------------------------------------------ #
    #  Rank universe
    # ------------------------------------------------------------------ #
    def rank(
        self, tickers: List[str], top_n: int = 20,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Score all tickers and return (full_df, top_n_df).

        Returns
        -------
        full_df : DataFrame
            All scored tickers, sorted by composite score descending.
        top_df : DataFrame
            Top-N slice with Rank column.
        """
        logger.info("=" * 66)
        logger.info("  STOCK RANKER – scoring %d tickers …", len(tickers))
        logger.info("  Weights: tech=%.2f  sent=%.2f  mom=%.2f  earn=%.2f  vol=%.2f",
                     *self.weights.as_tuple())
        logger.info("=" * 66)

        rows: List[Dict] = []
        for t in tickers:
            logger.info("  Scoring %s …", t)
            r = self._score_one(t)
            if r is not None:
                rows.append(r)
            else:
                logger.warning("  ⚠ Skipped %s", t)

        if not rows:
            logger.error("No tickers could be scored.")
            empty = pd.DataFrame(columns=[
                "ticker", "score", "buy_probability", "risk_level", "recommendation",
            ])
            return empty, empty

        full_df = pd.DataFrame(rows)
        full_df.sort_values("score", ascending=False, inplace=True)
        full_df.reset_index(drop=True, inplace=True)

        top_df = full_df.head(top_n).copy()
        top_df.insert(0, "rank", range(1, len(top_df) + 1))

        return full_df, top_df


# ══════════════════════════════════════════════════════════════════════
# 4. PRETTY PRINTING
# ══════════════════════════════════════════════════════════════════════

def _print_top(top_df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("  TOP STOCK RANKINGS")
    print("=" * 90)
    hdr = (f"  {'Rank':<6}{'Ticker':<8}{'Score':>8}{'Buy Prob':>10}"
           f"{'Risk':>14}{'Rec':>7}"
           f"  {'Tech':>6}{'Sent':>6}{'Mom':>6}{'Earn':>6}{'Vol':>6}")
    print(hdr)
    print("-" * 90)
    for _, r in top_df.iterrows():
        rec = r["recommendation"]
        marker = {"BUY": "▲", "SELL": "▼"}.get(rec, "●")
        print(
            f"  {int(r['rank']):<6}{r['ticker']:<8}{r['score']:>+8.4f}"
            f"{r['buy_probability']:>10.1%}{r['risk_level']:>14}"
            f"  {marker} {rec:<4}"
            f"  {r['technical_strength']:>+5.2f}"
            f"  {r['sentiment_score']:>+5.2f}"
            f"  {r['momentum']:>+5.2f}"
            f"  {r['earnings_growth']:>+5.2f}"
            f"  {r['volatility_adjustment']:>+5.2f}"
        )
    print("=" * 90)

    # Summary
    buys  = (top_df["recommendation"] == "BUY").sum()
    holds = (top_df["recommendation"] == "HOLD").sum()
    sells = (top_df["recommendation"] == "SELL").sum()
    print(f"\n  Summary: {buys} BUY  |  {holds} HOLD  |  {sells} SELL"
          f"  (of {len(top_df)} ranked)\n")


# ══════════════════════════════════════════════════════════════════════
# 5. CLI
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Rank stocks by composite score (technicals + sentiment "
                    "+ momentum + earnings + volatility).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="Tickers to rank (space-separated). Default: 20-stock universe.",
    )
    parser.add_argument(
        "--top", type=int, default=20,
        help="Number of top stocks to display (default: 20).",
    )
    parser.add_argument(
        "--sentiment", action="store_true",
        help="Use live FinBERT sentiment (requires transformers + torch).",
    )
    parser.add_argument(
        "--weights", nargs=5, type=float, default=None,
        metavar=("TECH", "SENT", "MOM", "EARN", "VOL"),
        help="Custom factor weights (must sum to 1.0). "
             "Default: 0.30 0.30 0.20 0.10 0.10",
    )
    parser.add_argument(
        "--lookback", type=int, default=365,
        help="Calendar days of price history to fetch (default: 365).",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Save full results to a specific CSV path.",
    )
    args = parser.parse_args()

    # Weights
    if args.weights:
        w = RankerWeights(*args.weights)
    else:
        w = RankerWeights()

    # Tickers
    tickers = args.tickers or DEFAULT_UNIVERSE

    ranker = StockRanker(
        weights=w,
        lookback_days=args.lookback,
        use_live_sentiment=args.sentiment,
    )

    full_df, top_df = ranker.rank(tickers, top_n=args.top)

    if top_df.empty:
        print("No stocks could be scored.")
        return

    _print_top(top_df)

    # Save
    out_path = args.output or os.path.join(RESULTS_DIR, "stock_rankings.csv")
    full_df.to_csv(out_path, index=False)
    print(f"  Full rankings saved to {out_path}")

    top_path = os.path.join(RESULTS_DIR, "top_stock_rankings.csv")
    top_df.to_csv(top_path, index=False)
    print(f"  Top {args.top} saved to {top_path}\n")


if __name__ == "__main__":
    main()
