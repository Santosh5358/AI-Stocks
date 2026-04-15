"""
Autonomous Daily Stock Recommendation Agent
============================================

An AI agent that runs every day before market open and produces a
professional report with the **top 10 stocks to buy**, along with
confidence scores, risk scores, and expected returns.

Pipeline (executed in order):
    1.  Fetch S&P 500 ticker universe
    2.  Download latest OHLCV data (parallel)
    3.  Fetch financial news headlines
    4.  Analyse sentiment (FinBERT / synthetic fallback)
    5.  Run 4-model ensemble prediction  (RF, XGB, GB, LSTM)
    6.  Compute composite factor scores  (technicals, momentum, vol)
    7.  Calculate risk scores & expected returns
    8.  Generate daily recommendation report

Usage:
    # Run full agent (S&P 500)
    python daily_agent.py

    # Quick test with 10 tickers
    python daily_agent.py --test

    # Custom tickers
    python daily_agent.py --tickers AAPL MSFT GOOGL NVDA

    # With live FinBERT sentiment
    python daily_agent.py --live-sentiment

    # Don't print, just save report
    python daily_agent.py --quiet
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ── Project imports ─────────────────────────────────────────────────
from data.pipeline import DataPipeline
from features.engineering import FeatureEngineer
from news.sentiment import NewsSentimentAnalyzer
from models.base import BaseModel, SAVED_MODELS_DIR
from stock_ranker import (
    StockRanker,
    RankerWeights,
    compute_technical_strength,
    compute_momentum,
    compute_volatility_adjustment,
    compute_sentiment_score,
    compute_earnings_growth,
    _clip,
    _safe_val,
)
from sp500_scanner import fetch_sp500_tickers, load_all_models, prefetch_data

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("daily_agent")

# ── Paths ───────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

MODEL_NAMES = ["RandomForest", "XGBoost", "GradientBoosting", "LSTM"]


# ══════════════════════════════════════════════════════════════════════
#  1.  RISK & RETURN CALCULATORS
# ══════════════════════════════════════════════════════════════════════

def compute_risk_score(
    df: pd.DataFrame,
    row: pd.Series,
    vol_adj: float,
) -> Dict[str, Any]:
    """
    Compute a composite risk score (0-100, lower = safer).

    Components:
        - Realised volatility (20d)
        - Max drawdown (60d)
        - Beta vs. market proxy (if available)
        - Volatility regime (expanding/contracting)
        - Gap risk (average overnight gaps)

    Returns dict with: risk_score, risk_grade, components
    """
    components: Dict[str, float] = {}

    # --- Realised volatility (20d annualised) ---
    rv20 = _safe_val(row, "Realised_Vol_20", 0.25)
    # Map: 10% → 15, 25% → 40, 50% → 75, 80% → 95
    vol_risk = _clip(rv20 / 0.80, 0, 1) * 100
    components["volatility"] = round(vol_risk, 1)

    # --- Max drawdown (60d) ---
    if len(df) >= 60:
        recent = df["Close"].iloc[-60:]
        rolling_max = recent.cummax()
        drawdown = (recent - rolling_max) / rolling_max
        max_dd = abs(float(drawdown.min()))
    else:
        max_dd = 0.10
    # Map: 5% dd → 20, 15% → 50, 30% → 80
    dd_risk = _clip(max_dd / 0.35, 0, 1) * 100
    components["max_drawdown"] = round(dd_risk, 1)

    # --- Volatility regime ---
    vol_ratio = _safe_val(row, "Vol_Ratio_5_20", 1.0)
    if vol_ratio > 1.5:
        regime_risk = 80.0
    elif vol_ratio > 1.2:
        regime_risk = 55.0
    elif vol_ratio > 0.8:
        regime_risk = 30.0
    else:
        regime_risk = 15.0
    components["vol_regime"] = regime_risk

    # --- ATR risk ---
    atr_pct = _safe_val(row, "ATR_Pct", 0.02)
    atr_risk = _clip(atr_pct / 0.05, 0, 1) * 100
    components["atr"] = round(atr_risk, 1)

    # --- Gap risk (average |overnight gap|) ---
    if "Open" in df.columns and "Close" in df.columns and len(df) >= 20:
        gaps = (df["Open"].iloc[-20:] - df["Close"].shift(1).iloc[-20:]) / df["Close"].shift(1).iloc[-20:]
        gaps = gaps.dropna().abs()
        avg_gap = float(gaps.mean()) if len(gaps) > 0 else 0.005
    else:
        avg_gap = 0.005
    gap_risk = _clip(avg_gap / 0.03, 0, 1) * 100
    components["gap_risk"] = round(gap_risk, 1)

    # Weighted composite
    weights = {
        "volatility": 0.30,
        "max_drawdown": 0.25,
        "vol_regime": 0.15,
        "atr": 0.15,
        "gap_risk": 0.15,
    }
    risk_score = sum(components[k] * weights[k] for k in weights)
    risk_score = round(_clip(risk_score, 0, 100), 1)

    # Grade
    if risk_score <= 25:
        grade = "LOW"
    elif risk_score <= 45:
        grade = "MODERATE"
    elif risk_score <= 65:
        grade = "ELEVATED"
    elif risk_score <= 80:
        grade = "HIGH"
    else:
        grade = "VERY HIGH"

    return {
        "risk_score": risk_score,
        "risk_grade": grade,
        "components": components,
        "max_drawdown_60d": round(max_dd * 100, 2),
        "realised_vol_20d": round(rv20 * 100, 2),
    }


def compute_expected_return(
    prob_up: float,
    df: pd.DataFrame,
    row: pd.Series,
) -> Dict[str, Any]:
    """
    Estimate expected 1-day return using:
        E[R] = P(UP) × avg_up_move  -  P(DOWN) × avg_down_move

    Also provides a 5-day expected return estimate and annualised
    projection (for context only — NOT a guarantee).

    Returns dict with: expected_return_1d, expected_return_5d,
                       annualised_estimate, avg_up_move, avg_down_move
    """
    # Calculate historical average up/down moves from recent data
    if "Return" in df.columns:
        returns = df["Return"].dropna().iloc[-60:]
    elif "Close" in df.columns and len(df) > 1:
        returns = df["Close"].pct_change().dropna().iloc[-60:]
    else:
        returns = pd.Series([0.005, -0.005])

    up_returns = returns[returns > 0]
    down_returns = returns[returns < 0]

    avg_up = float(up_returns.mean()) if len(up_returns) > 0 else 0.008
    avg_down = abs(float(down_returns.mean())) if len(down_returns) > 0 else 0.008

    # Cap extremes
    avg_up = min(avg_up, 0.10)
    avg_down = min(avg_down, 0.10)

    prob_down = 1.0 - prob_up

    # Expected 1-day return
    expected_1d = (prob_up * avg_up) - (prob_down * avg_down)

    # 5-day estimate (simple linear scaling — rough)
    expected_5d = expected_1d * 5 * 0.8  # slight decay factor

    # Annualised (252 trading days — illustrative only)
    annualised = expected_1d * 252

    return {
        "expected_return_1d": round(expected_1d * 100, 4),   # percent
        "expected_return_5d": round(expected_5d * 100, 4),
        "annualised_estimate": round(annualised * 100, 2),
        "avg_up_move": round(avg_up * 100, 4),
        "avg_down_move": round(avg_down * 100, 4),
        "win_rate_60d": round(float(len(up_returns)) / max(len(returns), 1) * 100, 1),
    }


# ══════════════════════════════════════════════════════════════════════
#  2.  FULL TICKER ANALYSIS
# ══════════════════════════════════════════════════════════════════════

def analyse_ticker(
    ticker: str,
    models: Dict[str, BaseModel],
    lookback_days: int = 365,
    use_live_sentiment: bool = False,
) -> Optional[Dict]:
    """
    Full analysis pipeline for one ticker:
        data → features → sentiment → ML prediction → risk → expected return

    Returns a comprehensive dict or None on failure.
    """
    try:
        # ── 1. Data download ────────────────────────────────────────
        end = datetime.today().strftime("%Y-%m-%d")
        start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

        dp = DataPipeline(ticker, start=start, end=end)
        df = dp.fetch()
        if df is None or df.empty:
            return None
        df = DataPipeline.clean(df)
        if len(df) < 60:
            return None

        # ── 2. Earnings ─────────────────────────────────────────────
        earnings_df = pd.DataFrame()
        try:
            earnings_df = dp.fetch_earnings()
        except Exception:
            pass

        # ── 3 & 4. News & Sentiment ────────────────────────────────
        sentiment_df = None
        news_headline_count = 0

        if use_live_sentiment:
            try:
                analyser = NewsSentimentAnalyzer()
                sentiment_df = analyser.build_daily_sentiment(ticker)
                if sentiment_df is not None and not sentiment_df.empty:
                    news_headline_count = int(
                        sentiment_df["News_Count"].sum()
                        if "News_Count" in sentiment_df.columns
                        else len(sentiment_df)
                    )
            except Exception:
                sentiment_df = None

        if sentiment_df is None or sentiment_df.empty:
            sentiment_df = NewsSentimentAnalyzer.generate_synthetic_sentiment(
                df.index, seed=hash(ticker) % 2**31
            )

        # ── 5. Feature engineering ──────────────────────────────────
        fe = FeatureEngineer(lag_days=5, rolling_windows=[5, 10, 20])
        df = fe.build(df, sentiment_df=sentiment_df, earnings_df=earnings_df)
        feature_cols = fe.get_feature_columns(df)

        if len(df) < 20:
            return None

        scaler = StandardScaler()
        X_all = scaler.fit_transform(df[feature_cols].values)

        latest = df.iloc[-1]
        latest_date = df.index[-1]
        latest_close = float(latest["Close"])

        # ── 6. ML Prediction (ensemble) ─────────────────────────────
        model_probs: Dict[str, float] = {}
        prob_list: List[float] = []

        for name, m in models.items():
            try:
                if name == "LSTM":
                    probs = m.predict_proba(X_all)
                    p_up = float(probs[-1, 1])
                else:
                    probs = m.predict_proba(X_all[-1:, :])
                    p_up = float(probs[0, 1])
                model_probs[name] = round(p_up, 4)
                prob_list.append(p_up)
            except Exception:
                pass

        if not prob_list:
            return None

        # Equal-weight ensemble
        prob_up = float(np.mean(prob_list))

        # ── 7. Factor sub-scores ────────────────────────────────────
        info: Dict = {}
        try:
            info = dp.fetch_info()
        except Exception:
            pass

        tech = compute_technical_strength(latest, df)
        sent = compute_sentiment_score(ticker, latest, use_live=use_live_sentiment)
        mom = compute_momentum(latest, df)
        earn = compute_earnings_growth(latest, info)
        vol_adj = compute_volatility_adjustment(latest)

        # ── 8. Confidence score ─────────────────────────────────────
        # Based on model agreement + number of models + factor alignment
        model_std = float(np.std(prob_list)) if len(prob_list) > 1 else 0.2
        model_agreement = max(0, 1 - model_std * 4)  # 0 std → 1.0, 0.25 std → 0.0

        factor_avg = (tech + mom + vol_adj) / 3  # [-1, 1]
        factor_alignment = (factor_avg + 1) / 2  # [0, 1]

        # Blend: 50% model agreement, 30% factor alignment, 20% model count
        n_model_score = min(len(prob_list) / len(MODEL_NAMES), 1.0)
        confidence = (
            0.50 * model_agreement
            + 0.30 * factor_alignment
            + 0.20 * n_model_score
        )
        confidence = round(_clip(confidence, 0, 1) * 100, 1)

        # ── 9. Risk score ───────────────────────────────────────────
        risk_info = compute_risk_score(df, latest, vol_adj)

        # ── 10. Expected return ─────────────────────────────────────
        return_info = compute_expected_return(prob_up, df, latest)

        # ── Assemble result ─────────────────────────────────────────
        return {
            "ticker": ticker,
            "date": str(latest_date.date()),
            "close": round(latest_close, 2),
            # ML
            "prob_up": round(prob_up, 4),
            "prediction": "UP" if prob_up >= 0.5 else "DOWN",
            "model_probs": model_probs,
            "num_models": len(prob_list),
            # Confidence
            "confidence_score": confidence,
            "model_agreement": round(model_agreement * 100, 1),
            # Risk
            "risk_score": risk_info["risk_score"],
            "risk_grade": risk_info["risk_grade"],
            "max_drawdown_60d": risk_info["max_drawdown_60d"],
            "realised_vol_20d": risk_info["realised_vol_20d"],
            # Expected return
            "expected_return_1d": return_info["expected_return_1d"],
            "expected_return_5d": return_info["expected_return_5d"],
            "annualised_estimate": return_info["annualised_estimate"],
            "win_rate_60d": return_info["win_rate_60d"],
            # Factors
            "technical": round(tech, 4),
            "sentiment": round(sent, 4),
            "momentum": round(mom, 4),
            "earnings": round(earn, 4),
            "volatility": round(vol_adj, 4),
            # Meta
            "news_headlines": news_headline_count,
        }

    except Exception as exc:
        logger.warning("  %s – analysis error: %s", ticker, exc)
        return None


# ══════════════════════════════════════════════════════════════════════
#  3.  REPORT GENERATOR
# ══════════════════════════════════════════════════════════════════════

def _market_outlook(results_df: pd.DataFrame) -> str:
    """Generate a one-line market outlook from aggregate stats."""
    n = len(results_df)
    n_up = (results_df["prediction"] == "UP").sum()
    pct_up = n_up / n * 100 if n > 0 else 50
    avg_prob = results_df["prob_up"].mean() * 100
    avg_risk = results_df["risk_score"].mean()

    if pct_up >= 70 and avg_prob >= 60:
        outlook = "BULLISH"
        desc = "Strong upward breadth across the market"
    elif pct_up >= 55:
        outlook = "MODERATELY BULLISH"
        desc = "More stocks leaning positive than negative"
    elif pct_up >= 45:
        outlook = "NEUTRAL"
        desc = "Mixed signals — no clear directional bias"
    elif pct_up >= 30:
        outlook = "MODERATELY BEARISH"
        desc = "Majority of stocks showing downward pressure"
    else:
        outlook = "BEARISH"
        desc = "Broad market weakness detected"

    return (
        f"{outlook} — {desc}\n"
        f"  {n_up}/{n} stocks predicted UP ({pct_up:.0f}%)  |  "
        f"Avg P(UP) = {avg_prob:.1f}%  |  Avg Risk = {avg_risk:.0f}/100"
    )


def generate_report(
    results_df: pd.DataFrame,
    top_n: int = 10,
    scan_time: float = 0.0,
    total_tickers: int = 0,
    failed_count: int = 0,
) -> str:
    """
    Generate a formatted daily recommendation report as a string.
    """
    now = datetime.now()
    date_str = now.strftime("%A, %B %d, %Y")
    time_str = now.strftime("%H:%M:%S")

    top = results_df.head(top_n)
    bottom = results_df.tail(5).iloc[::-1]

    lines: List[str] = []
    w = lines.append

    # Header
    w("=" * 80)
    w(f"  DAILY STOCK RECOMMENDATION REPORT")
    w(f"  {date_str}  |  Generated at {time_str}")
    w("=" * 80)
    w("")

    # Market overview
    w("  MARKET OUTLOOK")
    w("  " + "-" * 40)
    w("  " + _market_outlook(results_df))
    w("")

    # Scan stats
    w(f"  Scanned: {len(results_df)} / {total_tickers} tickers  |  "
      f"Failed: {failed_count}  |  Time: {scan_time:.0f}s")
    w("")

    # ── TOP 10 TO BUY ───────────────────────────────────────────────
    w("=" * 80)
    w(f"  TOP {top_n} STOCKS TO BUY")
    w("=" * 80)
    w("")

    hdr = (
        f"  {'#':<4}{'Ticker':<8}{'Close':>8}{'P(UP)':>8}"
        f"{'Confidence':>12}{'Risk':>8}{'Risk Grade':>13}"
        f"{'E[R] 1d':>9}{'E[R] 5d':>9}"
    )
    w(hdr)
    w("  " + "-" * 76)

    for i, (_, r) in enumerate(top.iterrows(), 1):
        w(
            f"  {i:<4}{r['ticker']:<8}"
            f"{r['close']:>8.2f}"
            f"{r['prob_up']:>7.1%}"
            f"{r['confidence_score']:>10.1f}%"
            f"{r['risk_score']:>8.1f}"
            f"{r['risk_grade']:>13}"
            f"{r['expected_return_1d']:>+8.3f}%"
            f"{r['expected_return_5d']:>+8.3f}%"
        )

    w("")

    # ── DETAILED ANALYSIS (per-stock) ───────────────────────────────
    w("=" * 80)
    w("  DETAILED ANALYSIS")
    w("=" * 80)

    for i, (_, r) in enumerate(top.iterrows(), 1):
        w("")
        w(f"  {'─' * 72}")
        w(f"  #{i}  {r['ticker']}  —  ${r['close']:.2f}")
        w(f"  {'─' * 72}")
        w("")
        w(f"    Prediction:      {r['prediction']}  (P(UP) = {r['prob_up']:.1%})")
        w(f"    Confidence:      {r['confidence_score']:.1f}%  "
          f"(Model Agreement: {r['model_agreement']:.1f}%)")
        w(f"    Risk Score:      {r['risk_score']:.1f}/100  ({r['risk_grade']})")
        w(f"    Expected Return: {r['expected_return_1d']:+.4f}% (1d)  |  "
          f"{r['expected_return_5d']:+.4f}% (5d)  |  "
          f"{r['annualised_estimate']:+.2f}% (ann.)")
        w(f"    Win Rate (60d):  {r['win_rate_60d']:.1f}%")
        w(f"    Volatility:      {r['realised_vol_20d']:.1f}% (20d realised)  |  "
          f"Max Drawdown: {r['max_drawdown_60d']:.1f}% (60d)")
        w("")

        # Model breakdown
        mp = r.get("model_probs", {})
        if isinstance(mp, str):
            try:
                mp = json.loads(mp.replace("'", '"'))
            except Exception:
                mp = {}

        w(f"    Model Predictions:")
        for mname in MODEL_NAMES:
            p = mp.get(mname, None)
            if p is not None:
                bar_len = int(p * 20)
                bar = "█" * bar_len + "░" * (20 - bar_len)
                w(f"      {mname:<20}  {bar}  {p:.1%}")

        w("")
        w(f"    Factor Scores:")
        w(f"      Technical:  {r['technical']:+.4f}   |  Sentiment: {r['sentiment']:+.4f}")
        w(f"      Momentum:   {r['momentum']:+.4f}   |  Earnings:  {r['earnings']:+.4f}")
        w(f"      Volatility: {r['volatility']:+.4f}")

    # ── BOTTOM 5 ────────────────────────────────────────────────────
    w("")
    w("=" * 80)
    w("  BOTTOM 5 — LEAST LIKELY TO INCREASE (AVOID)")
    w("=" * 80)
    w("")

    hdr2 = (
        f"  {'Ticker':<8}{'Close':>8}{'P(UP)':>8}"
        f"{'Risk':>8}{'Risk Grade':>13}{'E[R] 1d':>9}"
    )
    w(hdr2)
    w("  " + "-" * 52)
    for _, r in bottom.iterrows():
        w(
            f"  {r['ticker']:<8}"
            f"{r['close']:>8.2f}"
            f"{r['prob_up']:>7.1%}"
            f"{r['risk_score']:>8.1f}"
            f"{r['risk_grade']:>13}"
            f"{r['expected_return_1d']:>+8.3f}%"
        )
    w("")

    # ── SUMMARY STATISTICS ──────────────────────────────────────────
    w("=" * 80)
    w("  SUMMARY STATISTICS")
    w("=" * 80)
    w("")

    n_up = (results_df["prediction"] == "UP").sum()
    n_down = len(results_df) - n_up
    w(f"    Market breadth:     {n_up} UP  /  {n_down} DOWN")
    w(f"    Avg P(UP):          {results_df['prob_up'].mean():.1%}")
    w(f"    Avg Confidence:     {results_df['confidence_score'].mean():.1f}%")
    w(f"    Avg Risk Score:     {results_df['risk_score'].mean():.1f}")
    w(f"    Avg E[R] 1d:        {results_df['expected_return_1d'].mean():+.4f}%")
    w(f"    Top-10 Avg P(UP):   {top['prob_up'].mean():.1%}")
    w(f"    Top-10 Avg E[R] 1d: {top['expected_return_1d'].mean():+.4f}%")
    w(f"    Top-10 Avg Risk:    {top['risk_score'].mean():.1f}")
    w("")

    # Risk distribution
    risk_bins = {
        "LOW": (results_df["risk_score"] <= 25).sum(),
        "MODERATE": ((results_df["risk_score"] > 25) & (results_df["risk_score"] <= 45)).sum(),
        "ELEVATED": ((results_df["risk_score"] > 45) & (results_df["risk_score"] <= 65)).sum(),
        "HIGH": ((results_df["risk_score"] > 65) & (results_df["risk_score"] <= 80)).sum(),
        "VERY HIGH": (results_df["risk_score"] > 80).sum(),
    }
    w("    Risk Distribution:")
    for grade, count in risk_bins.items():
        pct = count / len(results_df) * 100 if len(results_df) > 0 else 0
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        w(f"      {grade:<12}  {bar}  {count:>3} ({pct:.0f}%)")
    w("")

    # ── DISCLAIMER ──────────────────────────────────────────────────
    w("=" * 80)
    w("  DISCLAIMER")
    w("=" * 80)
    w("  This report is generated by an automated AI system for informational")
    w("  purposes only. It does NOT constitute financial advice. Stock markets")
    w("  are inherently risky. Past performance does not guarantee future results.")
    w("  Always do your own research and consult a licensed financial advisor")
    w("  before making investment decisions.")
    w("=" * 80)
    w("")

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
#  4.  MAIN AGENT
# ══════════════════════════════════════════════════════════════════════

class DailyRecommendationAgent:
    """
    Autonomous agent that scans the market, analyses every stock, and
    produces a daily recommendation report.
    """

    def __init__(
        self,
        tickers: Optional[List[str]] = None,
        top_n: int = 10,
        workers: int = 8,
        lookback_days: int = 365,
        use_live_sentiment: bool = False,
    ):
        self.tickers = tickers
        self.top_n = top_n
        self.workers = workers
        self.lookback_days = lookback_days
        self.use_live_sentiment = use_live_sentiment

        self.models: Dict[str, BaseModel] = {}
        self.results_df: Optional[pd.DataFrame] = None
        self.report: str = ""

    def run(self, quiet: bool = False) -> pd.DataFrame:
        """
        Execute the full daily pipeline and return the results DataFrame.

        Steps:
            1. Resolve ticker universe
            2. Load ML models
            3. Pre-fetch data (parallel)
            4. Analyse every ticker
            5. Rank & score
            6. Generate report
            7. Save outputs
        """
        wall_start = time.time()
        today = datetime.now().strftime("%Y-%m-%d")

        # ── Step 1: Ticker universe ─────────────────────────────────
        if self.tickers is None:
            self.tickers = fetch_sp500_tickers()

        total_tickers = len(self.tickers)
        logger.info("=" * 70)
        logger.info("  DAILY RECOMMENDATION AGENT")
        logger.info("  Date: %s  |  Tickers: %d  |  Models: 4", today, total_tickers)
        logger.info("=" * 70)

        # ── Step 2: Load models ─────────────────────────────────────
        logger.info("[Step 2/7] Loading pre-trained models ...")
        self.models = load_all_models()
        logger.info("  Models: %s", ", ".join(self.models.keys()))

        # ── Step 3: Pre-fetch data ──────────────────────────────────
        logger.info("[Step 3/7] Downloading latest stock data ...")
        prefetch_data(
            self.tickers,
            lookback_days=self.lookback_days,
            workers=self.workers,
        )

        # ── Step 4: Analyse each ticker ─────────────────────────────
        logger.info("[Step 4/7] Analysing %d tickers ...", total_tickers)
        results: List[Dict] = []
        failed: List[str] = []

        for i, ticker in enumerate(self.tickers, 1):
            res = analyse_ticker(
                ticker,
                models=self.models,
                lookback_days=self.lookback_days,
                use_live_sentiment=self.use_live_sentiment,
            )
            if res is not None:
                results.append(res)
            else:
                failed.append(ticker)

            if i % 25 == 0 or i == total_tickers:
                logger.info(
                    "  Progress: %d / %d  (success=%d, fail=%d)",
                    i, total_tickers, len(results), len(failed),
                )

        if not results:
            logger.error("No tickers produced results. Aborting.")
            return pd.DataFrame()

        # ── Step 5: Build ranked DataFrame ──────────────────────────
        logger.info("[Step 5/7] Ranking stocks ...")
        df = pd.DataFrame(results)
        df.sort_values("prob_up", ascending=False, inplace=True)
        df.reset_index(drop=True, inplace=True)

        self.results_df = df
        wall_elapsed = time.time() - wall_start

        # ── Step 6: Generate report ─────────────────────────────────
        logger.info("[Step 6/7] Generating recommendation report ...")
        self.report = generate_report(
            df,
            top_n=self.top_n,
            scan_time=wall_elapsed,
            total_tickers=total_tickers,
            failed_count=len(failed),
        )

        if not quiet:
            print(self.report)

        # ── Step 7: Save outputs ────────────────────────────────────
        logger.info("[Step 7/7] Saving outputs ...")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # CSV
        csv_path = os.path.join(RESULTS_DIR, f"daily_recommendations_{timestamp}.csv")
        df.to_csv(csv_path, index=False)
        logger.info("  CSV → %s", csv_path)

        # Report (text)
        report_path = os.path.join(REPORTS_DIR, f"daily_report_{timestamp}.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(self.report)
        logger.info("  Report → %s", report_path)

        # JSON (top N)
        top_json = df.head(self.top_n).to_dict(orient="records")
        json_path = os.path.join(REPORTS_DIR, f"top{self.top_n}_{timestamp}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(top_json, f, indent=2, default=str)
        logger.info("  JSON → %s", json_path)

        # Latest (overwrite for easy access)
        latest_csv = os.path.join(RESULTS_DIR, "latest_recommendations.csv")
        df.to_csv(latest_csv, index=False)

        latest_report = os.path.join(REPORTS_DIR, "latest_report.txt")
        with open(latest_report, "w", encoding="utf-8") as f:
            f.write(self.report)

        logger.info("  Completed in %.1f seconds", wall_elapsed)
        logger.info("=" * 70)

        return df


# ══════════════════════════════════════════════════════════════════════
#  5.  CLI
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Daily Stock Recommendation Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python daily_agent.py                     # Full S&P 500 scan
  python daily_agent.py --test              # Quick 10-ticker test
  python daily_agent.py --top 20            # Top 20 picks
  python daily_agent.py --live-sentiment    # Use real FinBERT news analysis
  python daily_agent.py --tickers AAPL MSFT GOOGL NVDA
        """,
    )
    parser.add_argument(
        "--top", type=int, default=10,
        help="Number of top stocks in the report (default: 10)",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Parallel download workers (default: 8)",
    )
    parser.add_argument(
        "--lookback", type=int, default=365,
        help="Days of historical data (default: 365)",
    )
    parser.add_argument(
        "--live-sentiment", action="store_true",
        help="Fetch real news & run FinBERT (slower but better)",
    )
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="Custom ticker list (overrides S&P 500)",
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Quick test — 10 major tickers only",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Don't print report to stdout (still saves files)",
    )
    args = parser.parse_args()

    tickers = None
    if args.test:
        tickers = [
            "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
            "META", "TSLA", "JPM", "V", "UNH",
        ]
    elif args.tickers:
        tickers = args.tickers

    agent = DailyRecommendationAgent(
        tickers=tickers,
        top_n=args.top,
        workers=args.workers,
        lookback_days=args.lookback,
        use_live_sentiment=args.live_sentiment,
    )
    agent.run(quiet=args.quiet)


if __name__ == "__main__":
    main()
