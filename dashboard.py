"""
AI Stock Recommendations Dashboard
===================================
Interactive Streamlit dashboard displaying:
  • Top stocks to buy today
  • Sentiment scores
  • Technical indicators
  • Price predictions & confidence scores
  • Portfolio backtest performance

Launch:
    streamlit run dashboard.py
"""

from __future__ import annotations

import ast
import glob
import json
import logging
import warnings

# Silence Streamlit deprecation warnings for `use_container_width`
# (deprecated in favour of width='stretch' / width='content' in Streamlit 1.37+)
warnings.filterwarnings("ignore", message=".*use_container_width.*")


class _SuppressUseContainerWidth(logging.Filter):
    """Drop log records about use_container_width deprecation."""
    def filter(self, record: logging.LogRecord) -> bool:
        return "use_container_width" not in record.getMessage()


logging.getLogger("streamlit").addFilter(_SuppressUseContainerWidth())

import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Project root on sys.path ────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_data import (
    fetch_live_quote, fetch_live_details, fetch_news_headlines,
    fetch_batch_quotes, fetch_market_overview, fetch_sector_performance,
    fetch_intraday, _fmt_large,
)
from price_predictor import predict_next_day, predict_next_5min, predict_next_n_5min
from daily_report import generate_daily_report
from pipeline.prediction import Predictor as PipelinePredictor
from pipeline.ensemble_model import EnsembleTrainer
from pipeline.sentiment_pipeline import SentimentPipeline
import gaizalgo

# ── IST timezone helper (robust: works regardless of system timezone) ──
# IST = UTC + 5:30.  Uses stdlib zoneinfo (3.9+), pytz, or manual offset.
_IST_OFFSET = timedelta(hours=5, minutes=30)
_IST_TZ: timezone | None = None
_IST_METHOD = "unknown"

try:
    from zoneinfo import ZoneInfo
    _IST_TZ = ZoneInfo("Asia/Kolkata")
    _IST_METHOD = "zoneinfo"
except ImportError:
    try:
        import pytz
        _IST_TZ = pytz.timezone("Asia/Kolkata")
        _IST_METHOD = "pytz"
    except ImportError:
        # Pure-stdlib fallback: fixed UTC+5:30
        _IST_TZ = timezone(_IST_OFFSET, name="IST")
        _IST_METHOD = "manual-utc-offset"

_ist_logger = logging.getLogger("ist-tz")


def _now_ist() -> datetime:
    """
    Return the current time in IST (Asia/Kolkata, UTC+5:30).
    Works correctly regardless of the system's local timezone by
    converting from UTC.
    """
    utc_now = datetime.now(timezone.utc)
    ist_now = utc_now.astimezone(_IST_TZ)
    return ist_now

# Log timezone setup once at import time so the user can verify
_ist_logger.info(
    "Timezone method: %s | System local: %s | IST now: %s",
    _IST_METHOD,
    datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z"),
    _now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
)

# ── Auto-refresh interval for st.fragment(run_every=…) ───────────────
REFRESH_INTERVAL = timedelta(seconds=10)

# ── Page config — called inside main() for Streamlit 1.55+ compatibility ──
def _set_page_config():
    st.set_page_config(
        page_title="AI Stock Recommendations",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

# ──────────────────────────────────────────────────────────────────────
#  COLOUR PALETTE & HELPERS
# ──────────────────────────────────────────────────────────────────────
GREEN = "#00c853"
RED = "#ff1744"
GOLD = "#ffd600"
BLUE = "#2979ff"
GREY = "#78909c"
PURPLE = "#7c4dff"
DARK_BG = "#0e1117"

RISK_COLOURS = {
    "LOW": GREEN,
    "MEDIUM-LOW": "#66bb6a",
    "MODERATE": GOLD,
    "MEDIUM": GOLD,
    "MEDIUM-HIGH": "#ff9100",
    "ELEVATED": "#ff9100",
    "HIGH": RED,
}


def _pct_colour(val: float) -> str:
    """Return green/red colour based on sign."""
    return GREEN if val >= 0 else RED


def _safe_float(val, default=0.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


# ──────────────────────────────────────────────────────────────────────
#  DATA LOADING  (cached to avoid re-running on every widget change)
# ──────────────────────────────────────────────────────────────────────
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"


@st.cache_data(ttl=120)
def load_recommendations() -> pd.DataFrame:
    """Load latest_recommendations.csv produced by daily_agent."""
    path = RESULTS_DIR / "latest_recommendations.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df


@st.cache_data(ttl=120)
def load_stock_rankings() -> pd.DataFrame:
    path = RESULTS_DIR / "stock_rankings.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl=120)
def load_scan_results() -> pd.DataFrame:
    """Load most recent sp500_scan_*.csv."""
    files = sorted(glob.glob(str(RESULTS_DIR / "sp500_scan_*.csv")))
    if not files:
        return pd.DataFrame()
    return pd.read_csv(files[-1])


@st.cache_data(ttl=120)
def load_price_data(ticker: str, days: int = 365) -> pd.DataFrame:
    """Fetch OHLCV via DataPipeline (cached parquet)."""
    try:
        from data.pipeline import DataPipeline
        start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        dp = DataPipeline(ticker, start=start)
        df = dp.fetch(use_cache=True)
        df = DataPipeline.clean(df)
        return df
    except Exception as e:
        st.warning(f"Could not load price data for {ticker}: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=120)
def load_technical_indicators(ticker: str, days: int = 365) -> pd.DataFrame:
    """Load price data with full technical indicators."""
    try:
        from data.pipeline import DataPipeline
        from features.engineering import FeatureEngineer
        start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        dp = DataPipeline(ticker, start=start)
        df = dp.fetch(use_cache=True)
        df = DataPipeline.clean(df)
        fe = FeatureEngineer()
        df = fe.add_technical_indicators(df)
        df = fe.add_volume_features(df)
        df = fe.add_volatility_features(df)
        df = fe.add_price_features(df)
        return df.dropna(subset=["RSI", "MACD"], how="all")
    except Exception as e:
        st.warning(f"Could not compute indicators for {ticker}: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=10)
def load_live_quote(ticker: str) -> dict:
    """Fetch live quote from yfinance (free API). Refreshes every 10s."""
    return fetch_live_quote(ticker)


@st.cache_data(ttl=10)
def load_live_details(ticker: str) -> dict:
    """Fetch full stock details from yfinance (free API). Refreshes every 10s."""
    return fetch_live_details(ticker)


@st.cache_data(ttl=120)
def load_news(ticker: str, company_name: str = None) -> list:
    """Fetch news headlines from Google News RSS (free, no API key)."""
    return fetch_news_headlines(ticker, max_items=15, company_name=company_name)


@st.cache_data(ttl=300)
def load_finbert_sentiment(ticker: str) -> dict:
    """Run FinBERT sentiment pipeline and return headline scores + daily aggregate."""
    try:
        pipe = SentimentPipeline(finbert_device=-1, lookback_days=30)
        headline_df = pipe.get_headline_scores(ticker)
        daily_df = pipe.score_sentiment(ticker)
        if headline_df.empty:
            return {"error": "No headlines found"}
        return {
            "headlines": headline_df,
            "daily": daily_df,
            "avg_sentiment": round(float(daily_df["sentiment_score"].mean()), 4) if not daily_df.empty else 0,
            "total_headlines": len(headline_df),
        }
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=10)
def load_market_overview() -> list:
    """Fetch major index quotes (free via yfinance). Refreshes every 10s."""
    return fetch_market_overview()


@st.cache_data(ttl=10)
def load_sector_performance() -> pd.DataFrame:
    """Fetch sector ETF performance (free via yfinance). Refreshes every 10s."""
    return fetch_sector_performance()


@st.cache_data(ttl=10)
def load_intraday(ticker: str, period: str = "5d", interval: str = "15m") -> pd.DataFrame:
    """Fetch intraday OHLCV. Refreshes every 10s."""
    return fetch_intraday(ticker, period=period, interval=interval)


@st.cache_data(ttl=10)
def load_batch_quotes(tickers: tuple) -> pd.DataFrame:
    """Fetch live quotes for multiple tickers. Refreshes every 10s."""
    return fetch_batch_quotes(list(tickers))


@st.cache_data(ttl=120)
def load_stock_signal(ticker: str) -> dict:
    """
    Run StockRanker on a single ticker to get BUY/HOLD/SELL signal.
    Returns dict with recommendation, buy_probability, risk_level, sub-scores.
    """
    try:
        from stock_ranker import StockRanker
        ranker = StockRanker(use_live_sentiment=False)
        result = ranker._score_one(ticker)
        if result:
            return result
        return {"error": "Could not compute signal for this stock."}
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=120)
def load_pipeline_signal(ticker: str) -> dict:
    """
    Run the new ML pipeline (stacking meta-learner) on a single ticker.
    Returns dict with direction, probability, confidence, agreement, etc.
    """
    try:
        predictor = PipelinePredictor(lookback_days=500, use_mlp=False)
        return predictor.predict(ticker)
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=120)
def load_ensemble_signal(ticker: str) -> dict:
    """
    Load the weighted ensemble prediction (XGBoost 40% + LSTM 30% + RF 30%).
    Auto-trains if no saved model exists for this ticker.
    Returns dict with direction, probability, model_probabilities, etc.
    """
    try:
        from pipeline.data_ingestion import DataIngestion
        from pipeline.feature_engineering import FeatureEngine

        trainer = EnsembleTrainer()
        if not trainer.load(ticker):
            # ── Auto-train: no saved model, train on the fly ─────────
            import logging
            logger = logging.getLogger("dashboard.auto_train")
            logger.info(f"No ensemble model for {ticker} — auto-training...")

            ing = DataIngestion(ticker=ticker, lookback_days=2500)
            df, _ = ing.run(horizon=3, dead_zone=0.005)
            if df is None or len(df) < 200:
                return {"error": f"Not enough data to train ({0 if df is None else len(df)} rows)"}

            engine = FeatureEngine()
            df = engine.build_features(df)
            feat_cols = engine.get_feature_columns(df)

            trainer = EnsembleTrainer(n_splits=3, min_train_years=2)
            trainer.train(df, feat_cols)
            trainer.save(ticker)
            logger.info(f"Ensemble model for {ticker} trained & saved ✓")

            # Also train pipeline model if missing
            from pipeline.model_training import ModelTrainer
            pipe_trainer = ModelTrainer(use_mlp=False)
            if not pipe_trainer.load(ticker):
                logger.info(f"No pipeline model for {ticker} — auto-training...")
                pipe_trainer.train(df, feat_cols, target_col="Target")
                pipe_trainer.save(ticker)
                logger.info(f"Pipeline model for {ticker} trained & saved ✓")

        # ── Predict using trained/loaded model ───────────────────
        ing = DataIngestion(ticker=ticker, lookback_days=300)
        df, _ = ing.run(horizon=3, dead_zone=0.005)
        if df is None or len(df) < 50:
            return {"error": "Insufficient data"}

        engine = FeatureEngine()
        df = engine.build_features(df)

        res = trainer.predict(df)
        if "error" in res:
            return res

        # Take only the last row (today's prediction)
        idx = -1
        return {
            "direction": res["direction"][idx],
            "probability": float(res["probability"][idx]),
            "confidence": "high" if abs(res["probability"][idx] - 0.5) > 0.15 else (
                          "medium" if abs(res["probability"][idx] - 0.5) > 0.07 else "low"),
            "model_probabilities": {k: float(v[idx]) for k, v in res["model_probabilities"].items()},
            "weights": trainer.weights,
            "oof_accuracy": trainer.training_metrics.get("oof_accuracy"),
            "n_features": trainer.training_metrics.get("n_features"),
        }
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=120)
def load_next_day_prediction(ticker: str) -> dict:
    """Predict tomorrow's open / close via GradientBoosting."""
    try:
        return predict_next_day(ticker)
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=60)
def load_5min_prediction(ticker: str) -> dict:
    """Predict next 5-min candle price (retrain every 60s)."""
    try:
        return predict_next_5min(ticker)
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=60)
def load_multi_5min_forecast(ticker: str, steps: int = 6) -> dict:
    """Predict next N×5-min candle prices (retrain every 60s)."""
    try:
        return predict_next_n_5min(ticker, steps=steps)
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=300)
def load_backtest_equity(ticker: str) -> pd.DataFrame:
    """Load most recent backtest equity curve."""
    pattern = str(RESULTS_DIR / f"backtest_equity_{ticker}_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.read_csv(files[-1], parse_dates=["date"])


@st.cache_data(ttl=300)
def load_backtest_trades(ticker: str) -> pd.DataFrame:
    pattern = str(RESULTS_DIR / f"backtest_trades_{ticker}_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.read_csv(files[-1])


def parse_model_probs(raw: str) -> dict:
    """Parse model_probs column from '{...}' string."""
    try:
        return ast.literal_eval(raw)
    except Exception:
        return {}


# ──────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ──────────────────────────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.markdown(
        "<div style='text-align:center; font-size:3em; margin-bottom:-10px;'>📈</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.title("AI Stock Advisor")
    st.sidebar.markdown("---")

    # Restore last selected page from disk (survives refresh)
    _pages = [
        "🏠 Overview",
        "🔴 Live Market",
        "📊 Stock Detail",
        "📈 Stock Health Check",
        "💰 Past Performance",
        "🤖 Practice Trading",
    ]
    _saved_page = _load_app_settings().get("last_page", "🏠 Overview")
    _default_page_idx = _pages.index(_saved_page) if _saved_page in _pages else 0

    page = st.sidebar.radio(
        "Navigate",
        _pages,
        index=_default_page_idx,
    )
    # Persist selection
    if page != _saved_page:
        _save_app_settings({"last_page": page})
    st.sidebar.markdown("---")

    # ── Beginner-friendly glossary ───────────────────────────────────
    with st.sidebar.expander("📖 What do these terms mean?"):
        st.markdown(
            "**Chance of Going Up** — How likely the AI thinks a stock's price will rise (higher % = more likely)\n\n"
            "**Profit/Loss** — Money you made or lost on a trade\n\n"
            "**Watchlist** — Your personal list of stocks you're watching or trading\n\n"
            "**Auto-Pilot** — The AI automatically buys and sells stocks for you (virtual money only)\n\n"
            "**Win Rate** — How often the AI's picks actually made money (above 55% = good)\n\n"
            "**Confidence** — How sure the AI is about its prediction (above 70% = very sure)\n\n"
            "**Reward/Risk** — How much you could gain vs. lose. 2× means you could gain ₹2 for every ₹1 you risk\n\n"
            "**Trailing Stop** — Auto-sells a stock if its price drops too far from its peak\n\n"
            "**Stop Loss** — Auto-sells if a stock drops by a set % to limit your loss\n\n"
            "**Square Off** — All stocks are sold before market closes (3:15 PM)\n\n"
            "**Fees** — Brokerage (₹20/trade) + taxes (STT, GST, etc.) deducted from each trade\n\n"
            "**News Mood** — Whether recent news about a stock is positive or negative\n\n"
        )

    # ── Broker Mode Toggle ─────────────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Trading Mode")
    # Restore saved broker mode from disk (survives page refresh)
    _saved_broker = _load_app_settings().get("broker_mode", "PAPER")
    _default_idx = 1 if _saved_broker == "LIVE" else 0
    broker_mode = st.sidebar.radio(
        "Select broker",
        ["🧪 Practice (Virtual Money)", "💰 AngelOne (Real Money)"],
        index=_default_idx,
        key="broker_mode_radio",
        help="Practice mode uses virtual money. Switch to AngelOne only after thorough testing!",
    )
    _new_mode = "PAPER" if "Practice" in broker_mode else "LIVE"
    st.session_state["broker_mode"] = _new_mode
    # Persist to disk so it survives page refresh
    if _new_mode != _saved_broker:
        _save_app_settings({"broker_mode": _new_mode})

    if st.session_state["broker_mode"] == "LIVE":
        st.sidebar.warning(
            "⚠️ **REAL MONEY MODE** — Orders will be placed on your "
            "AngelOne demat account. Make sure your .env credentials are set."
        )

    # ── Daily Report Download ────────────────────────────────────────
    st.sidebar.subheader("📊 Daily Report")
    if st.sidebar.button("📥 Generate & Download Report", use_container_width=True):
        with st.sidebar:
            with st.spinner("Generating daily report..."):
                try:
                    buf = generate_daily_report(return_bytes=True)
                    fname = f"Daily_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
                    st.download_button(
                        label="⬇️ Download Excel Report",
                        data=buf,
                        file_name=fname,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                    st.success("✅ Report ready!")
                except Exception as e:
                    st.error(f"Report failed: {e}")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    st.sidebar.caption("🔄 Prices auto-refresh every 15s (no page reload)")
    return page


# ──────────────────────────────────────────────────────────────────────
#  PAGE 1 – OVERVIEW / TOP STOCKS TO BUY
# ──────────────────────────────────────────────────────────────────────
def page_overview():
    st.title("🏠 AI Stock Recommendations")
    st.markdown(
        "Real-time stock picks powered by **4 AI models** that analyse prices, "
        "trends, and news to find the best stocks for you."
    )
    st.info("💡 **New here?** Green = good to buy, Red = be careful, Yellow = wait and watch. "
            "Check the 📖 glossary in the sidebar if any term is confusing.")

    recs = load_recommendations()
    rankings = load_stock_rankings()

    if recs.empty:
        st.warning(
            "No recommendation data found. Run `python daily_agent.py` first."
        )
        return

    # ── KPI row ──────────────────────────────────────────────────────
    buy_stocks = recs[recs["prediction"] == "UP"].sort_values(
        "prob_up", ascending=False
    )
    sell_stocks = recs[recs["prediction"] == "DOWN"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Stocks Analysed", len(recs))
    col2.metric("Stocks to Buy", len(buy_stocks), delta="UP", delta_color="normal")
    col3.metric(
        "Stocks to Avoid",
        len(sell_stocks),
        delta="DOWN" if len(sell_stocks) > 0 else None,
        delta_color="inverse",
    )
    avg_conf = recs["confidence_score"].mean()
    col4.metric("Avg AI Confidence", f"{avg_conf:.1f}%",
                help="How sure the AI is about its picks. Above 70% = high confidence, below 50% = uncertain.")

    st.markdown("---")

    # ── TOP STOCKS TO BUY TODAY ──────────────────────────────────────
    st.subheader("🔥 Top Stocks to Buy Today")

    @st.fragment(run_every=REFRESH_INTERVAL)
    def _overview_live_buy_cards():
        """Auto-refreshing fragment for buy-signal stock cards with live prices."""
        if buy_stocks.empty:
            st.info("No strong BUY signals today.")
            return

        # Fetch live prices for all buy-signal tickers in one batch
        buy_tickers = tuple(buy_stocks["ticker"].tolist())
        live_quotes_df = load_batch_quotes(buy_tickers)
        live_price_map = {}
        live_change_map = {}
        if not live_quotes_df.empty:
            for _, lq in live_quotes_df.iterrows():
                t = lq.get("ticker", "")
                if lq.get("price"):
                    live_price_map[t] = lq["price"]
                    live_change_map[t] = lq.get("change_pct", 0) or 0

        for _, row in buy_stocks.iterrows():
            ticker = row["ticker"]
            prob = row["prob_up"]
            conf = row.get("confidence_score", 0)
            risk = row.get("risk_grade", "N/A")
            # Use live price if available, fall back to CSV close
            live_p = live_price_map.get(ticker.upper()) or live_price_map.get(ticker)
            close = live_p if live_p else row["close"]
            chg_pct = live_change_map.get(ticker.upper()) or live_change_map.get(ticker, 0)
            sent = row.get("sentiment", 0)
            tech = row.get("technical", 0)
            mom = row.get("momentum", 0)
            risk_col = RISK_COLOURS.get(risk, GREY)

            with st.container():
                c1, c2, c3, c4, c5 = st.columns([1.5, 1.5, 1.5, 1.5, 1.5])

                # Ticker & live price
                _chg_col = GREEN if chg_pct >= 0 else RED
                _chg_arrow = "▲" if chg_pct >= 0 else "▼"
                c1.markdown(
                    f"### {ticker}\n"
                    f"**₹{close:,.2f}** "
                    f"<span style='color:{_chg_col}; font-size:0.7em'>"
                    f"{_chg_arrow} {chg_pct:+.2f}%</span>",
                    unsafe_allow_html=True,
                )

                # Prediction gauge
                c2.metric(
                    "Chance of Going Up",
                    f"{prob:.1%}",
                    delta=f"{'✅ Looks good' if prob >= 0.6 else '⏳ Wait & watch'}",
                    delta_color="normal" if prob >= 0.6 else "off",
                    help="Higher % = more likely to rise. Above 60% is a good sign.",
                )

                # Confidence
                c3.metric("AI Confidence", f"{conf:.1f}%",
                          help="How sure the AI is. Above 70% = very confident.")

                # Sentiment
                sent_label = "Positive ☀️" if sent > 0.1 else ("Negative 🌧️" if sent < -0.1 else "Mixed ☁️")
                c4.metric(
                    "News Mood",
                    sent_label,
                    delta_color="normal" if sent > 0 else ("inverse" if sent < 0 else "off"),
                )

                # Risk
                c5.markdown(
                    f"**Risk**  \n"
                    f"<span style='color:{risk_col}; font-size:1.3em'>"
                    f"● {risk}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown("---")

    _overview_live_buy_cards()

    # ── Probability Bar Chart ────────────────────────────────────────
    st.subheader("📊 How Likely Each Stock Is to Go Up")
    fig_prob = go.Figure()
    colours = [
        GREEN if p >= 0.6 else (RED if p < 0.45 else GOLD)
        for p in recs["prob_up"]
    ]
    fig_prob.add_trace(
        go.Bar(
            x=recs["ticker"],
            y=recs["prob_up"],
            marker_color=colours,
            text=[f"{p:.1%}" for p in recs["prob_up"]],
            textposition="outside",
        )
    )
    fig_prob.add_hline(y=0.65, line_dash="dash", line_color=GREEN,
                       annotation_text="Above this = strong buy (65%+)")
    fig_prob.add_hline(y=0.35, line_dash="dash", line_color=RED,
                       annotation_text="Below this = consider avoiding (<35%)")
    fig_prob.update_layout(
        yaxis_title="Chance of price going up tomorrow",
        yaxis_range=[0, 1],
        template="plotly_dark",
        height=400,
        margin=dict(t=30, b=40),
    )
    st.plotly_chart(fig_prob, use_container_width=True)

    # ── Confidence vs Probability scatter ────────────────────────────
    st.subheader("🎯 AI Confidence Map")
    st.caption("💡 Stocks in the **top-right** are the best picks — high chance of going up AND the AI is very sure.")
    fig_scatter = px.scatter(
        recs,
        x="prob_up",
        y="confidence_score",
        text="ticker",
        color="prediction",
        color_discrete_map={"UP": GREEN, "DOWN": RED},
        size="close",
        hover_data=["risk_grade", "sentiment", "technical"],
        template="plotly_dark",
    )
    fig_scatter.update_traces(textposition="top center", textfont_size=11)
    fig_scatter.update_layout(
        xaxis_title="Chance of going up (%)",
        yaxis_title="How sure the AI is (%)",
        height=450,
        margin=dict(t=30),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Model Agreement Heatmap ──────────────────────────────────────
    st.subheader("🤖 How Each AI Model Voted")
    st.caption("Our AI uses 4 different models. Green = thinks stock will go up. This section is for advanced users.")
    model_data = []
    for _, row in recs.iterrows():
        probs = parse_model_probs(row.get("model_probs", "{}"))
        for model, p in probs.items():
            model_data.append(
                {"Ticker": row["ticker"], "Model": model, "Chance of Going Up": p}
            )
    if model_data:
        mdf = pd.DataFrame(model_data)
        pivot = mdf.pivot(index="Ticker", columns="Model", values="Chance of Going Up")
        # Sort by average probability
        pivot["avg"] = pivot.mean(axis=1)
        pivot = pivot.sort_values("avg", ascending=False).drop(columns=["avg"])

        fig_heat = px.imshow(
            pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            color_continuous_scale=["#ff1744", "#ffd600", "#00c853"],
            zmin=0, zmax=1,
            text_auto=".2f",
            aspect="auto",
        )
        fig_heat.update_layout(
            template="plotly_dark",
            height=max(300, len(pivot) * 40 + 80),
            margin=dict(t=30),
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    # ── Factor Scores Radar ──────────────────────────────────────────
    if not rankings.empty:
        st.subheader("📡 What's Driving Each Stock")
        factors = ["technical_strength", "sentiment_score", "momentum",
                    "earnings_growth", "volatility_adjustment"]
        factor_labels = ["Price Trend", "News Mood", "Recent Growth",
                         "Company Profits", "Price Stability"]

        # Pick top 5 tickers
        top5 = rankings.head(5)
        fig_radar = go.Figure()
        for _, row in top5.iterrows():
            vals = [_safe_float(row.get(f, 0)) for f in factors]
            vals.append(vals[0])  # close the polygon
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals,
                    theta=factor_labels + [factor_labels[0]],
                    name=row["ticker"],
                    fill="toself",
                    opacity=0.6,
                )
            )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(range=[-1, 1])),
            template="plotly_dark",
            height=500,
            margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── Rankings Table ───────────────────────────────────────────────
    st.subheader("📋 Full Rankings")

    @st.fragment(run_every=REFRESH_INTERVAL)
    def _overview_live_rankings():
        """Auto-refreshing fragment for the full rankings table with live prices."""
        # Fetch live prices for all tickers in the rankings
        all_tickers = tuple(recs["ticker"].tolist())
        all_live_df = load_batch_quotes(all_tickers)
        all_live_map = {}
        if not all_live_df.empty:
            for _, lq in all_live_df.iterrows():
                t = lq.get("ticker", "")
                if lq.get("price"):
                    all_live_map[t] = lq["price"]

        display_cols = [
            "ticker", "prob_up", "prediction", "confidence_score",
            "risk_grade", "sentiment", "technical", "momentum",
            "expected_return_1d", "expected_return_5d", "close",
        ]
        existing = [c for c in display_cols if c in recs.columns]
        styled = recs[existing].copy()

        # Replace CSV close with live prices where available
        if "close" in styled.columns:
            styled["close"] = styled.apply(
                lambda r: all_live_map.get(r["ticker"].upper(),
                          all_live_map.get(r["ticker"], r["close"])),
                axis=1,
            )
            styled.rename(columns={"close": "live_price"}, inplace=True)

        st.dataframe(
            styled,
            use_container_width=True,
            hide_index=True,
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", width="small"),
                "prob_up": st.column_config.ProgressColumn(
                    "Chance of Going Up", min_value=0, max_value=1, format="%.1%%"
                ),
                "confidence_score": st.column_config.ProgressColumn(
                    "AI Confidence", min_value=0, max_value=100, format="%.0f%%"
                ),
                "live_price": st.column_config.NumberColumn("Live Price", format="₹%.2f"),
                "expected_return_1d": st.column_config.NumberColumn(
                    "Expected 1-Day Gain", format="%.2f%%"
                ),
                "expected_return_5d": st.column_config.NumberColumn(
                    "Expected 5-Day Gain", format="%.2f%%"
                ),
            },
        )

    _overview_live_rankings()


# ──────────────────────────────────────────────────────────────────────
#  PAGE 2 – LIVE MARKET  (free API data)
# ──────────────────────────────────────────────────────────────────────
def page_live_market():
    st.title("🔴 Live Market Data")
    st.caption("🔄 Live prices update automatically every 15 seconds.")

    # ── Market Indices + Sector Heatmap (auto-refreshing fragment) ──
    @st.fragment(run_every=REFRESH_INTERVAL)
    def _live_indices_and_sectors():
        """Auto-refreshing fragment for market indices and sector performance."""
        st.subheader("🌍 Market Overview")
        indices = load_market_overview()

        if indices:
            idx_cols = st.columns(len(indices))
            for col, idx in zip(idx_cols, indices):
                chg = idx.get("change_pct", 0) or 0
                col.metric(
                    idx["name"],
                    f"{idx['price']:,.2f}",
                    delta=f"{chg:+.2f}%",
                    delta_color="normal" if chg >= 0 else "inverse",
                )
        st.markdown("---")

        st.subheader("📊 Sector Performance")
        sectors = load_sector_performance()

        if not sectors.empty:
            fig_sec = go.Figure()
            colours = [GREEN if c >= 0 else RED for c in sectors["change_pct"]]
            fig_sec.add_trace(go.Bar(
                x=sectors["sector"], y=sectors["change_pct"],
                marker_color=colours,
                text=[f"{c:+.2f}%" for c in sectors["change_pct"]],
                textposition="outside",
            ))
            fig_sec.add_hline(y=0, line_color=GREY, line_width=1)
            fig_sec.update_layout(
                yaxis_title="Change %",
                template="plotly_dark",
                height=350,
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig_sec, use_container_width=True)

    _live_indices_and_sectors()

    st.markdown("---")

    # ── Live Stock Lookup ────────────────────────────────────────────
    st.subheader("🔍 Live Stock Lookup")
    st.caption("Type a company name or ticker to search — e.g. Reliance, SBI, Swiggy, TCS")

    _live_display_opts = _build_options(NSE_ALL_STOCKS)
    lc1, lc2 = st.columns([3, 1])
    with lc1:
        _live_selected = st.selectbox(
            "\U0001f50d Search stock by name or ticker",
            _live_display_opts,
            index=_live_display_opts.index(_ticker_display("RELIANCE.NS")) if _ticker_display("RELIANCE.NS") in _live_display_opts else 0,
            key="live_lookup",
        )
        lookup_ticker = _display_to_ticker(_live_selected) if _live_selected else "RELIANCE.NS"
    with lc2:
        st.caption("Custom ticker?")
        _custom_live = st.text_input("Enter ticker", placeholder="e.g. NEWSTOCK", key="live_custom")
        if _custom_live.strip():
            lookup_ticker = _custom_live.strip().upper()
            if not lookup_ticker.endswith(".NS") and not lookup_ticker.endswith(".BO"):
                lookup_ticker = lookup_ticker + ".NS"
    do_lookup = st.button("Fetch Live Data", type="primary", key="btn_live")

    if do_lookup:
        # ── Live Price Header & KPIs (auto-refreshing fragment) ──
        @st.fragment(run_every=REFRESH_INTERVAL)
        def _live_stock_price_kpis():
            """Auto-refreshing fragment for live stock price and KPIs."""
            details = load_live_details(lookup_ticker)

            if "error" in details:
                st.error(f"Error: {details['error']}")
                return

            quote = details.get("quote", {})
            company = details.get("company", {})

            price = quote.get("price") or 0
            change = quote.get("change") or 0
            change_pct = quote.get("change_pct") or 0

            # ── Header ───────────────────────────────────────────
            hc1, hc2 = st.columns([3, 1])
            with hc1:
                st.markdown(
                    f"## {company.get('name', lookup_ticker)}  "
                    f"<span style='color:{GREY}'>({lookup_ticker})</span>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"{company.get('sector', '')} · {company.get('industry', '')} · "
                    f"{company.get('exchange', '')}"
                )
            with hc2:
                mkt_state = quote.get("market_state", "CLOSED")
                state_col = GREEN if mkt_state == "REGULAR" else GOLD
                st.markdown(
                    f"<span style='color:{state_col}; font-size:1.2em'>● {mkt_state}</span>",
                    unsafe_allow_html=True,
                )

            # ── Price KPIs ───────────────────────────────────────
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric(
                "Price", f"\u20b9{price:,.2f}",
                delta=f"{change:+.2f} ({change_pct:+.2f}%)",
                delta_color="normal" if change >= 0 else "inverse",
            )
            k2.metric("Open", f"\u20b9{quote.get('open', 0):,.2f}")
            k3.metric("Day High", f"\u20b9{quote.get('high', 0):,.2f}")
            k4.metric("Day Low", f"\u20b9{quote.get('low', 0):,.2f}")
            k5.metric("Volume", _fmt_large(quote.get("volume")))
            k6.metric("Market Cap", _fmt_large(quote.get("market_cap")))

        _live_stock_price_kpis()

        # ── Fetch full details once (for fundamentals, analyst, etc.) ──
        with st.spinner(f"Fetching full data for {lookup_ticker}..."):
            details = load_live_details(lookup_ticker)

        if "error" in details:
            return

        quote = details.get("quote", {})
        company = details.get("company", {})
        fund = details.get("fundamentals", {})
        analyst = details.get("analyst", {})
        divs = details.get("dividends", {})
        perf = details.get("performance", {})

        price = quote.get("price") or 0
        change = quote.get("change") or 0
        change_pct = quote.get("change_pct") or 0

        st.markdown("---")

        # ── AI BUY / SELL Recommendation ───────────────────────────
        st.subheader("🤖 AI Recommendation")
        with st.spinner("Analysing technical indicators, momentum & risk..."):
            signal = load_stock_signal(lookup_ticker)

        if "error" in signal:
            st.warning(f"Could not generate recommendation: {signal['error']}")
        else:
            rec = signal.get("recommendation", "HOLD")
            buy_prob = signal.get("buy_probability", 0.5)
            risk = signal.get("risk_level", "MEDIUM")
            score = signal.get("score", 0)

            rec_colour = GREEN if rec == "BUY" else (RED if rec == "SELL" else GOLD)
            risk_colour = RISK_COLOURS.get(risk, GREY)

            # ── Main signal card ──
            rc1, rc2, rc3, rc4 = st.columns([1.5, 1.5, 1.5, 1.5])
            with rc1:
                st.markdown(
                    f"<div style='text-align:center; padding:15px; "
                    f"border-radius:12px; border:2px solid {rec_colour}; "
                    f"background:rgba({','.join(str(int(rec_colour.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.12)'>"
                    f"<p style='margin:0; font-size:0.9em; color:{GREY}'>Signal</p>"
                    f"<p style='margin:0; font-size:2.4em; font-weight:800; color:{rec_colour}'>"
                    f"{rec}</p></div>",
                    unsafe_allow_html=True,
                )
            with rc2:
                st.metric(
                    "Buy Probability",
                    f"{buy_prob:.1%}",
                    delta=f"Score: {score:+.3f}",
                    delta_color="normal" if score > 0 else ("inverse" if score < 0 else "off"),
                )
            with rc3:
                st.markdown(
                    f"<div style='text-align:center; padding:15px; "
                    f"border-radius:12px; border:1px solid {risk_colour}'>"
                    f"<p style='margin:0; font-size:0.9em; color:{GREY}'>Risk Level</p>"
                    f"<p style='margin:0; font-size:1.5em; font-weight:700; color:{risk_colour}'>"
                    f"{risk}</p></div>",
                    unsafe_allow_html=True,
                )
            with rc4:
                # Buy probability gauge
                gauge_col = GREEN if buy_prob >= 0.6 else (RED if buy_prob < 0.4 else GOLD)
                st.markdown(
                    f"<div style='text-align:center; padding:15px; "
                    f"border-radius:12px; border:1px solid {gauge_col}'>"
                    f"<p style='margin:0; font-size:0.9em; color:{GREY}'>Confidence</p>"
                    f"<p style='margin:0; font-size:1.5em; font-weight:700; color:{gauge_col}'>"
                    f"{'High' if buy_prob >= 0.65 or buy_prob <= 0.35 else 'Medium' if buy_prob >= 0.55 or buy_prob <= 0.45 else 'Low'}"
                    f"</p></div>",
                    unsafe_allow_html=True,
                )

            # ── Sub-score breakdown ──
            with st.expander("📊 Factor Breakdown (what drives this signal)", expanded=False):
                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                tech = signal.get("technical_strength", 0)
                sent = signal.get("sentiment_score", 0)
                mom  = signal.get("momentum", 0)
                earn = signal.get("earnings_growth", 0)
                vol  = signal.get("volatility_adjustment", 0)

                sc1.metric("Price Trend", f"{tech:+.3f}",
                           help="Analyses chart patterns. Positive = upward trend, Negative = downward.")
                sc2.metric("News Mood", f"{sent:+.3f}",
                           help="What recent news says about this stock. Positive = good news.")
                sc3.metric("Recent Growth", f"{mom:+.3f}",
                           help="How fast the stock has been rising recently.")
                sc4.metric("Company Profits", f"{earn:+.3f}",
                           help="Company's earnings and profit growth.")
                sc5.metric("Price Stability", f"{vol:+.3f}",
                           help="How stable the price is. Positive = stable, Negative = volatile (risky).")

                # Visual bar chart of sub-scores
                factor_df = pd.DataFrame({
                    "Factor": ["Price Trend", "News Mood", "Recent Growth", "Company Profits", "Price Stability"],
                    "Score": [tech, sent, mom, earn, vol],
                    "Weight": [0.30, 0.30, 0.20, 0.10, 0.10],
                })
                factor_df["Weighted"] = factor_df["Score"] * factor_df["Weight"]
                factor_df["Color"] = factor_df["Score"].apply(
                    lambda x: GREEN if x > 0.05 else (RED if x < -0.05 else GOLD)
                )

                fig_factors = go.Figure()
                fig_factors.add_trace(go.Bar(
                    x=factor_df["Factor"],
                    y=factor_df["Score"],
                    marker_color=factor_df["Color"].tolist(),
                    text=[f"{s:+.3f}" for s in factor_df["Score"]],
                    textposition="outside",
                    name="Raw Score",
                ))
                fig_factors.add_hline(y=0, line_dash="dash", line_color=GREY)
                fig_factors.update_layout(
                    yaxis_title="Score (-1 to +1)",
                    yaxis_range=[-1.1, 1.1],
                    template="plotly_dark",
                    height=300,
                    margin=dict(t=20, b=20),
                )
                st.plotly_chart(fig_factors, use_container_width=True)

                st.caption(
                    "ℹ️ **How it works**: The AI combines price patterns, news mood, company profits, recent "
                    "growth direction, and price stability to decide if a stock is worth buying. "
                    "Score above 0.15 = BUY, below -0.15 = SELL, otherwise HOLD. "
                    "Higher chance of going up = stronger buy signal."
                )

        # ── ML PIPELINE PREDICTION (new stacking model) ──────
        with st.expander("🤖 Advanced AI Prediction (tap to expand)", expanded=False):
            st.caption("This is our most sophisticated AI model. It combines multiple prediction methods for higher accuracy.")
            with st.spinner(f"Loading AI models for {lookup_ticker} (first time may take a few minutes to train)..."):
                pipe_sig = load_pipeline_signal(lookup_ticker)
            if "error" not in pipe_sig:
                p_direction = pipe_sig.get("direction", "?")
                p_prob = pipe_sig.get("probability", 0.5)
                p_conf = pipe_sig.get("confidence", "?")
                p_agree = pipe_sig.get("agreement", 0)
                p_total = pipe_sig.get("total_models", 0)
                p_meta_acc = pipe_sig.get("meta_accuracy")

                pp1, pp2, pp3, pp4 = st.columns(4)
                dir_colour = GREEN if p_direction == "UP" else RED
                pp1.markdown(
                    f"<div style='text-align:center; padding:10px; border-radius:10px; "
                    f"border:2px solid {dir_colour}; "
                    f"background:rgba({','.join(str(int(dir_colour.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.12)'>"
                    f"<p style='margin:0; font-size:0.85em; color:{GREY}'>ML Signal</p>"
                    f"<p style='margin:0; font-size:2em; font-weight:800; color:{dir_colour}'>"
                    f"{p_direction}</p></div>",
                    unsafe_allow_html=True,
                )
                pp2.metric("Chance of Going Up", f"{p_prob:.1%}",
                           help="Higher % = more likely the stock will rise.")
                pp3.metric("AI Confidence", p_conf.title(),
                           help="How sure the AI is. High = very confident.")
                pp4.metric("AI Consensus", f"{p_agree}/{p_total} models",
                           help="How many AI models agree. 4/4 = all agree = very strong signal.")

                if p_meta_acc:
                    st.caption(f"ℹ️ This AI model has been **{p_meta_acc:.0%}** accurate in past tests.")

                # Per-model probabilities bar chart
                mp = pipe_sig.get("model_probabilities", {})
                if mp:
                    fig_mp = go.Figure()
                    names = list(mp.keys())
                    vals = [mp[n] for n in names]
                    colours = [GREEN if v >= 0.5 else RED for v in vals]
                    fig_mp.add_trace(go.Bar(
                        x=names, y=vals,
                        marker_color=colours,
                        text=[f"{v:.1%}" for v in vals],
                        textposition="outside",
                    ))
                    fig_mp.add_hline(y=0.5, line_dash="dash", line_color=GOLD)
                    fig_mp.update_layout(
                        yaxis_title="Chance of Going Up", yaxis_range=[0, 1],
                        template="plotly_dark", height=250,
                        margin=dict(t=10, b=20),
                    )
                    st.plotly_chart(fig_mp, use_container_width=True)
            else:
                st.info(f"ML Pipeline not available: {pipe_sig.get('error', 'No saved model. Run `python run_pipeline.py` first.')}")

        # ── WEIGHTED ENSEMBLE PREDICTION (XGB + LSTM + RF) ────
        with st.expander("🧠 Combined AI Prediction (3 models working together)", expanded=False):
            with st.spinner(f"Loading ensemble models for {lookup_ticker} (first time may take a few minutes to train)..."):
                ens_sig = load_ensemble_signal(lookup_ticker)
            if "error" not in ens_sig:
                e_dir = ens_sig.get("direction", "?")
                e_prob = ens_sig.get("probability", 0.5)
                e_conf = ens_sig.get("confidence", "?")
                e_weights = ens_sig.get("weights", {})
                e_oof = ens_sig.get("oof_accuracy")

                ec1, ec2, ec3, ec4 = st.columns(4)
                dir_col = GREEN if e_dir == "UP" else RED
                ec1.markdown(
                    f"<div style='text-align:center; padding:10px; border-radius:10px; "
                    f"border:2px solid {dir_col}; "
                    f"background:rgba({','.join(str(int(dir_col.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.12)'>"
                    f"<p style='margin:0; font-size:0.85em; color:{GREY}'>Ensemble Signal</p>"
                    f"<p style='margin:0; font-size:2em; font-weight:800; color:{dir_col}'>"
                    f"{e_dir}</p></div>",
                    unsafe_allow_html=True,
                )
                ec2.metric("Chance of Going Up", f"{e_prob:.1%}",
                           help="Higher % = more likely to rise.")
                ec3.metric("AI Confidence", e_conf.title())
                wt_str = " | ".join(f"{k}:{v:.0%}" for k, v in e_weights.items())
                ec4.metric("Model Mix", wt_str,
                           help="How much each AI model contributes to the final prediction.")

                if e_oof:
                    st.caption(f"ℹ️ Past accuracy: **{e_oof:.0%}** (tested on data it wasn't trained on)")

                # Per-model bar chart
                emp = ens_sig.get("model_probabilities", {})
                if emp:
                    fig_ens = go.Figure()
                    enames = list(emp.keys())
                    evals = [emp[n] for n in enames]
                    ecolours = [GREEN if v >= 0.5 else RED for v in evals]
                    # Add weight annotations
                    elabels = [f"{n} ({e_weights.get(n, 0):.0%})" if n in e_weights else n for n in enames]
                    fig_ens.add_trace(go.Bar(
                        x=elabels, y=evals,
                        marker_color=ecolours,
                        text=[f"{v:.1%}" for v in evals],
                        textposition="outside",
                    ))
                    fig_ens.add_hline(y=0.5, line_dash="dash", line_color=GOLD)
                    fig_ens.update_layout(
                        yaxis_title="Chance of Going Up", yaxis_range=[0, 1],
                        template="plotly_dark", height=250,
                        margin=dict(t=10, b=20),
                    )
                    st.plotly_chart(fig_ens, use_container_width=True)
            else:
                st.info(f"Ensemble not available: {ens_sig.get('error', f'Run `python run_pipeline.py {lookup_ticker}` to train all models.')}")

        st.markdown("---")

        # ── PRICE PREDICTIONS ──────────────────────────────────
        st.subheader("🔮 Price Predictions")

        pred_tab1, pred_tab2 = st.tabs([
            "📅 Next-Day Open & Close", "⏱️ 5-Minute Forecast",
        ])

        # -------- TAB 1: Next-day Open / Close --------
        with pred_tab1:
            with st.spinner("Training model & predicting next-day prices..."):
                nd = load_next_day_prediction(lookup_ticker)

            if "error" in nd:
                st.warning(f"Could not predict: {nd['error']}")
            else:
                pred_open = nd["predicted_open"]
                pred_close = nd["predicted_close"]
                ref_price = nd.get("reference_price", nd["latest_close"])
                exp_chg = nd["expected_change_pct"]
                direction = nd["predicted_direction"]
                dir_col = GREEN if direction == "UP" else RED
                reliability = nd.get("reliability", "MEDIUM")

                # Reliability warning
                if reliability == "LOW":
                    st.warning(
                        f"\u26a0\ufe0f **Low reliability** — average prediction error is "
                        f"{nd.get('avg_mape', 0):.1f}% for this stock. "
                        f"Predictions may be inaccurate. Use with caution."
                    )
                if nd.get("was_clamped"):
                    st.info(
                        "\u2139\ufe0f Raw model predictions were outside realistic bounds and "
                        "have been clamped to a reasonable daily range."
                    )

                # Main prediction cards
                pd1, pd2, pd3, pd4 = st.columns(4)
                open_chg_pct = nd.get("open_change_pct", (pred_open - ref_price) / ref_price * 100)
                pd1.metric(
                    "Predicted Open",
                    f"\u20b9{pred_open:,.2f}",
                    delta=f"{open_chg_pct:+.2f}% vs current",
                    delta_color="normal" if open_chg_pct >= 0 else "inverse",
                )
                pd2.metric(
                    "Predicted Close",
                    f"\u20b9{pred_close:,.2f}",
                    delta=f"{exp_chg:+.2f}%",
                    delta_color="normal" if exp_chg >= 0 else "inverse",
                )
                pd3.metric(
                    "Predicted Range",
                    f"\u20b9{nd['predicted_low']:,.2f} - \u20b9{nd['predicted_high']:,.2f}",
                )
                pd4.markdown(
                    f"<div style='text-align:center; padding:12px; "
                    f"border-radius:10px; border:2px solid {dir_col}; "
                    f"background:rgba({','.join(str(int(dir_col.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.10)'>"
                    f"<p style='margin:0; color:{GREY}; font-size:0.85em'>Direction</p>"
                    f"<p style='margin:0; font-size:2em; font-weight:800; color:{dir_col}'>"
                    + ("\u25b2" if direction == "UP" else "\u25bc")
                    + f" {direction}</p></div>",
                    unsafe_allow_html=True,
                )

                # Visual: today vs predicted
                fig_nd = go.Figure()
                labels = ["Current Price", "Pred. Open", "Pred. Close"]
                values = [ref_price, pred_open, pred_close]
                colours = [BLUE, GOLD, GREEN if pred_close >= ref_price else RED]
                fig_nd.add_trace(go.Bar(
                    x=labels, y=values,
                    marker_color=colours,
                    text=[f"\u20b9{v:,.2f}" for v in values],
                    textposition="outside",
                ))
                # Support & resistance lines
                fig_nd.add_hline(y=nd["support"], line_dash="dot", line_color=RED,
                                 annotation_text=f"Support \u20b9{nd['support']:,.2f}")
                fig_nd.add_hline(y=nd["resistance"], line_dash="dot", line_color=GREEN,
                                 annotation_text=f"Resistance \u20b9{nd['resistance']:,.2f}")
                # Zoom y-axis to relevant range (not starting from 0)
                all_vals = [ref_price, pred_open, pred_close, nd["support"], nd["resistance"],
                            nd["predicted_low"], nd["predicted_high"]]
                y_min = min(all_vals) * 0.97
                y_max = max(all_vals) * 1.03
                fig_nd.update_layout(
                    template="plotly_dark", height=350,
                    yaxis_title="Price (\u20b9)",
                    yaxis_range=[y_min, y_max],
                    margin=dict(t=20, b=20),
                )
                st.plotly_chart(fig_nd, use_container_width=True)

                ac1, ac2, ac3 = st.columns(3)
                with ac1:
                    st.markdown("**Model Accuracy (validation)**")
                    rel_col = GREEN if reliability == "HIGH" else (GOLD if reliability == "MEDIUM" else RED)
                    st.markdown(
                        f"- Reliability: **<span style='color:{rel_col}'>{reliability}</span>**\n"
                        f"- Open MAE: **\u20b9{nd['mae_open']:.2f}** (MAPE {nd['mape_open']:.1f}%)\n"
                        f"- Close MAE: **\u20b9{nd['mae_close']:.2f}** (MAPE {nd['mape_close']:.1f}%)",
                        unsafe_allow_html=True,
                    )
                with ac2:
                    st.markdown("**Support & Resistance (20-day)**")
                    st.markdown(
                        f"- Support: **\u20b9{nd['support']:,.2f}**\n"
                        f"- Resistance: **\u20b9{nd['resistance']:,.2f}**\n"
                        f"- ATR(14): **\u20b9{nd.get('atr', 0):,.2f}**"
                    )
                with ac3:
                    st.markdown("**Training Data**")
                    st.markdown(
                        f"- Trained on **{nd['train_samples']}** days\n"
                        f"- Validated on **{nd['val_samples']}** days\n"
                        f"- Last data: **{nd['latest_date']}**"
                    )
                st.caption(
                    "\u26a0\ufe0f Predictions use Gradient Boosting regression on technical features. "
                    "Predictions are clamped within 2\u00d7ATR of current price to prevent unrealistic values. "
                    "Past accuracy does not guarantee future results."
                )

        # -------- TAB 2: 5-Minute Forecast --------
        with pred_tab2:
            st.markdown(
                "Real-time 5-minute price forecast using short-term price analysis.  \n"
                "Click **Refresh Forecast** to fetch the **latest live price** and re-run the model."
            )
            fc1, fc2 = st.columns([1, 3])
            with fc1:
                n_steps = st.selectbox(
                    "Forecast horizon",
                    [3, 6, 9, 12],
                    index=1,
                    format_func=lambda x: f"{x * 5} min ({x} candles)",
                    key="fmin_steps",
                )
                refresh_5m = st.button("🔄 Refresh Forecast", key="btn_5min", type="primary")

            # Clear prediction cache on Refresh button so fresh data is fetched
            if refresh_5m:
                load_5min_prediction.clear()
                load_multi_5min_forecast.clear()

            def _parse_time(t_str):
                """Parse time string into HH:MM AM/PM IST format."""
                try:
                    from dateutil import parser as dtparser
                    dt = dtparser.parse(str(t_str))
                    ms = dt.microsecond // 1000
                    return dt.strftime("%I:%M:%S") + f".{ms:03d}" + dt.strftime(" %p")
                except Exception:
                    return str(t_str)

            with st.spinner("Predicting next 5-minute prices..."):
                fm = load_5min_prediction(lookup_ticker)
                multi = load_multi_5min_forecast(lookup_ticker, steps=n_steps)

            if "error" in fm:
                st.warning(f"Could not predict: {fm['error']}")
            else:
                # Use the same live price as the header to avoid discrepancy
                cur_p = price  # from load_live_details() above
                pred_p = fm["predicted_price"]
                price_change = pred_p - cur_p
                change_pct_5m = (price_change / cur_p * 100) if cur_p else 0
                p_dir = "UP" if price_change > 0 else ("DOWN" if price_change < 0 else "FLAT")
                p_col = GREEN if p_dir == "UP" else (RED if p_dir == "DOWN" else GOLD)

                # Show actual current clock time (not last candle time)
                _now = datetime.now()
                _ms = _now.microsecond // 1000
                cur_time_str = _now.strftime("%I:%M:%S") + f".{_ms:03d}" + _now.strftime(" %p")

                fm1, fm2, fm3, fm4 = st.columns(4)
                fm1.metric(
                    f"Current Price ({cur_time_str})",
                    f"\u20b9{cur_p:,.2f}",
                )
                fm2.metric(
                    "Next 5-Min Predicted",
                    f"\u20b9{pred_p:,.2f}",
                    delta=f"{change_pct_5m:+.3f}% (\u20b9{price_change:+.2f})",
                    delta_color="normal" if price_change >= 0 else "inverse",
                )
                fm3.metric(
                    "Confidence Band",
                    f"\u20b9{fm['confidence_band_low']:,.2f} - \u20b9{fm['confidence_band_high']:,.2f}",
                )
                _arrow_5m = "\u25b2" if p_dir == "UP" else ("\u25bc" if p_dir == "DOWN" else "\u25c0")
                fm4.markdown(
                    f"<div style='text-align:center; padding:10px; "
                    f"border-radius:10px; border:2px solid {p_col}'>"
                    f"<p style='margin:0; color:{GREY}; font-size:0.85em'>Next 5 Min</p>"
                    f"<p style='margin:0; font-size:1.8em; font-weight:800; color:{p_col}'>"
                    f"{_arrow_5m} {p_dir}</p></div>",
                    unsafe_allow_html=True,
                )

                # Accuracy metrics
                am1, am2 = st.columns(2)
                am1.metric("Price Accuracy", f"{fm['price_accuracy_pct']:.1f}%")
                am2.metric("Direction Accuracy", f"{fm['direction_accuracy_pct']:.1f}%")

                # ── Prediction-hit notification ─────────────────────────
                # Store prediction; when target time arrives, compare live
                # price with predicted price and fire a toast if they match.
                _pred_key = f"_pred_{lookup_ticker}"
                _notif_key = f"_notif_{lookup_ticker}"

                # Parse the target time (last candle + 5 min)
                try:
                    from dateutil import parser as _dtp
                    _candle_dt = _dtp.parse(fm["current_time"])
                    _target_dt = _candle_dt + timedelta(minutes=5)
                except Exception:
                    _target_dt = None

                if _target_dt:
                    _now_dt = datetime.now(_target_dt.tzinfo) if _target_dt.tzinfo else datetime.now()

                    # Save new prediction if target time is still in the future
                    if _now_dt < _target_dt:
                        st.session_state[_pred_key] = {
                            "predicted_price": pred_p,
                            "target_time": _target_dt,
                            "mae": fm.get("mae", 0.5),
                            "ticker": lookup_ticker,
                        }
                        # Reset notification flag for this new prediction
                        st.session_state[_notif_key] = False

                    # Check if we've reached the target time & haven't notified yet
                    stored = st.session_state.get(_pred_key)
                    notified = st.session_state.get(_notif_key, False)

                    if stored and not notified and _now_dt >= stored["target_time"]:
                        s_pred = stored["predicted_price"]
                        s_mae  = stored["mae"]
                        diff   = abs(cur_p - s_pred)
                        tol    = max(s_mae, cur_p * 0.001)  # within MAE or 0.1%

                        if diff <= tol:
                            st.toast(
                                f"🎯 **Prediction HIT!**  {lookup_ticker} is "
                                f"₹{cur_p:,.2f} — predicted ₹{s_pred:,.2f} "
                                f"(Δ ₹{diff:.2f}, within tolerance ₹{tol:.2f})",
                                icon="✅",
                            )
                        else:
                            direction = "above" if cur_p > s_pred else "below"
                            st.toast(
                                f"📊 **Prediction check:**  {lookup_ticker} is "
                                f"₹{cur_p:,.2f} — predicted ₹{s_pred:,.2f} "
                                f"(₹{diff:.2f} {direction})",
                                icon="📈" if cur_p > s_pred else "📉",
                            )
                        st.session_state[_notif_key] = True

            # Multi-step forecast chart
            if "error" not in multi and multi.get("predictions"):
                preds = multi["predictions"]
                cur_p = price  # same live price as header

                # Recalculate changes relative to the live price
                for p in preds:
                    p["change_from_current"] = round(p["predicted_price"] - cur_p, 2)
                    p["change_pct"] = round((p["predicted_price"] - cur_p) / cur_p * 100, 3) if cur_p else 0

                # Build dataframe for chart — use actual clock times as labels
                chart_data = pd.DataFrame(preds)
                chart_data["label"] = chart_data["time"].apply(_parse_time)

                # Insert current price as first point
                now_label = _parse_time(multi["current_time"])
                now_row = pd.DataFrame([{
                    "step": 0, "minutes_ahead": 0, "time": multi["current_time"],
                    "predicted_price": cur_p, "change_from_current": 0,
                    "change_pct": 0, "label": f"Now ({now_label})",
                }])
                chart_data = pd.concat([now_row, chart_data], ignore_index=True)

                col_line = GREEN if preds[-1]["predicted_price"] >= cur_p else RED

                fig_5m = go.Figure()
                fig_5m.add_trace(go.Scatter(
                    x=chart_data["label"],
                    y=chart_data["predicted_price"],
                    mode="lines+markers+text",
                    text=[f"\u20b9{p:,.2f}" for p in chart_data["predicted_price"]],
                    textposition="top center",
                    line=dict(color=col_line, width=3),
                    marker=dict(size=10),
                    name="Predicted",
                ))
                fig_5m.add_hline(
                    y=cur_p, line_dash="dash", line_color=BLUE,
                    annotation_text=f"Current \u20b9{cur_p:,.2f}",
                )
                fig_5m.update_layout(
                    title=f"Price Forecast — Next {n_steps * 5} Minutes",
                    xaxis_title="Time (IST)",
                    yaxis_title="Price (\u20b9)",
                    template="plotly_dark",
                    height=400,
                    margin=dict(t=40, b=20),
                )
                st.plotly_chart(fig_5m, use_container_width=True)

                # Table with actual times
                with st.expander("📊 Detailed Forecast Table", expanded=True):
                    tbl = pd.DataFrame(preds)
                    tbl["time"] = tbl["time"].apply(_parse_time)
                    tbl["predicted_price"] = tbl["predicted_price"].apply(lambda x: f"\u20b9{x:,.2f}")
                    tbl["change_from_current"] = tbl["change_from_current"].apply(lambda x: f"\u20b9{x:+,.2f}")
                    tbl["change_pct"] = tbl["change_pct"].apply(lambda x: f"{x:+.3f}%")
                    tbl.columns = ["Step", "Min Ahead", "Time (IST)", "Predicted Price", "Δ from Now", "Δ %"]
                    st.dataframe(tbl, use_container_width=True, hide_index=True)

            st.caption(
                "\u26a0\ufe0f 5-min predictions use Gradient Boosting on short-term price features (5-day history). "
                "Multi-step forecasts use recursive prediction — accuracy decreases with horizon. "
                "Intended for short-term guidance only."
            )

        st.markdown("---")

        # ── Intraday Chart ───────────────────────────────────────
        st.subheader("📈 Today's Price Movement")
        intra_period = st.selectbox(
            "Period", ["1d", "5d", "1mo"], index=1, key="intra_period"
        )
        intra_interval = "5m" if intra_period == "1d" else (
            "15m" if intra_period == "5d" else "1h"
        )
        with st.spinner("Loading recent price data..."):
            intra = load_intraday(lookup_ticker, period=intra_period, interval=intra_interval)

        if not intra.empty:
            fig_intra = go.Figure()
            fig_intra.add_trace(go.Candlestick(
                x=intra.index, open=intra["Open"], high=intra["High"],
                low=intra["Low"], close=intra["Close"],
                increasing_line_color=GREEN, decreasing_line_color=RED,
                name="OHLC",
            ))
            fig_intra.update_layout(
                template="plotly_dark", height=400,
                xaxis_rangeslider_visible=False,
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig_intra, use_container_width=True)

        st.markdown("---")

        # ── Fundamentals / Analyst / Performance ─────────────────
        tab_fund, tab_analyst, tab_perf, tab_news = st.tabs([
            "💰 Fundamentals", "🎯 Analyst Estimates",
            "📊 Performance", "📰 News",
        ])

        with tab_fund:
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                st.markdown("**Valuation** *(Is the stock cheap or expensive?)*")
                _kv("P/E (TTM)", fund.get("pe_trailing"), ".2f",
                    "Price-to-Earnings: How many years of profit you're paying for. Lower = cheaper")
                _kv("P/E (Forward)", fund.get("pe_forward"), ".2f",
                    "Expected P/E next year. Lower = cheaper based on future profits")
                _kv("PEG Ratio", fund.get("peg_ratio"), ".2f",
                    "P/E divided by growth. Below 1 = undervalued, above 2 = expensive")
                _kv("P/S", fund.get("ps_ratio"), ".2f",
                    "Price-to-Sales: How much you pay per rupee of revenue")
                _kv("P/B", fund.get("pb_ratio"), ".2f",
                    "Price-to-Book: Stock price vs company assets. Below 1 = potential bargain")
                _kv("EV/EBITDA", fund.get("ev_ebitda"), ".2f",
                    "Enterprise Value / Earnings: Company's total cost vs profit. Lower = better deal")
            with fc2:
                st.markdown("**Profitability** *(Does the company make money?)*")
                _kv("EPS (TTM)", fund.get("eps_trailing"), "$.2f",
                    "Earnings Per Share: Profit per share you own")
                _kv("EPS (Forward)", fund.get("eps_forward"), "$.2f",
                    "Expected earnings per share next year")
                _kv("Profit Margin", fund.get("profit_margins"), ".1%",
                    "% of revenue kept as profit. Higher = more profitable")
                _kv("Gross Margin", fund.get("gross_margins"), ".1%",
                    "% of revenue after production costs. Higher = more efficient")
                _kv("Operating Margin", fund.get("operating_margins"), ".1%",
                    "% of revenue after all operating costs")
                _kv("ROE", fund.get("roe"), ".1%",
                    "Return on Equity: How well the company uses shareholder money. Above 15% = great")
                _kv("ROA", fund.get("roa"), ".1%",
                    "Return on Assets: Profit per rupee of assets. Higher = better")
            with fc3:
                st.markdown("**Balance Sheet** *(Financial health)*")
                _kv("Revenue", _fmt_large(fund.get("revenue")), "s",
                    "Total money earned from sales")
                _kv("Revenue Growth", fund.get("revenue_growth"), ".1%",
                    "How fast sales are growing year-over-year")
                _kv("EBITDA", _fmt_large(fund.get("ebitda")), "s",
                    "Earnings before deductions — shows core profitability")
                _kv("Free Cash Flow", _fmt_large(fund.get("free_cashflow")), "s",
                    "Cash left after all expenses — the real money available")
                _kv("Total Cash", _fmt_large(fund.get("total_cash")), "s",
                    "Money in the bank")
                _kv("Total Debt", _fmt_large(fund.get("total_debt")), "s",
                    "Money the company owes")
                _kv("D/E Ratio", fund.get("debt_to_equity"), ".1f",
                    "Debt-to-Equity: How much debt vs shareholder money. Below 1 = healthy")
                _kv("Beta", fund.get("beta"), ".3f",
                    "Price volatility vs market. 1=same, above 1=more volatile, below 1=calmer")

            # Dividends
            if divs.get("dividend_rate"):
                st.markdown("---")
                st.markdown("**Dividends** *(Cash paid to shareholders)*")
                dc1, dc2, dc3, dc4 = st.columns(4)
                dc1.metric("Dividend Rate", f"\u20b9{divs['dividend_rate']:.2f}",
                           help="Amount paid per share per year")
                dy = divs.get('dividend_yield')
                dc2.metric("Yield", f"{dy:.2%}" if dy else "N/A",
                           help="Annual dividend as % of stock price")
                pr = divs.get('payout_ratio')
                dc3.metric("Payout Ratio", f"{pr:.1%}" if pr else "N/A",
                           help="% of profit paid as dividends")
                dc4.metric("Ex-Div Date", divs.get("ex_dividend_date", "N/A"),
                           help="Buy before this date to get the next dividend")

        with tab_analyst:
            ac1, ac2 = st.columns(2)
            with ac1:
                rec_key = analyst.get("recommendation", "N/A")
                rec_colour = GREEN if rec_key in ("buy", "strong_buy") else (
                    RED if rec_key in ("sell", "strong_sell") else GOLD
                )
                st.markdown(
                    f"**Expert Analyst Opinion**  \n"
                    f"<span style='font-size:2em; font-weight:700; color:{rec_colour}'>"
                    f"{(rec_key or 'N/A').upper()}</span>  \n"
                    f"Based on {analyst.get('num_analysts', 'N/A')} professional analysts",
                    unsafe_allow_html=True,
                )
                st.metric("Rating Score", f"{analyst.get('recommendation_mean', 'N/A')}")

            with ac2:
                target_mean = analyst.get("target_mean")
                if target_mean and price:
                    upside = (target_mean - price) / price * 100
                    st.metric(
                        "Target Price (Mean)",
                        f"\u20b9{target_mean:,.2f}",
                        delta=f"{upside:+.1f}% upside",
                        delta_color="normal" if upside > 0 else "inverse",
                    )
                tgt_hi = analyst.get("target_high")
                tgt_lo = analyst.get("target_low")
                tgt_med = analyst.get("target_median")
                if tgt_hi and tgt_lo:
                    # Price target range chart
                    fig_tgt = go.Figure()
                    fig_tgt.add_trace(go.Bar(
                        x=["Low", "Median", "Mean", "High"],
                        y=[tgt_lo, tgt_med or target_mean, target_mean or 0, tgt_hi],
                        marker_color=[RED, GOLD, BLUE, GREEN],
                        text=[f"\u20b9{v:,.0f}" for v in [tgt_lo, tgt_med or 0, target_mean or 0, tgt_hi]],
                        textposition="outside",
                    ))
                    fig_tgt.add_hline(y=price, line_dash="dash", line_color="white",
                                      annotation_text=f"Current \u20b9{price:,.2f}")
                    fig_tgt.update_layout(
                        template="plotly_dark", height=300,
                        yaxis_title="Price (\u20b9)",
                        margin=dict(t=20, b=20),
                    )
                    st.plotly_chart(fig_tgt, use_container_width=True)

        with tab_perf:
            pc1, pc2, pc3, pc4 = st.columns(4)
            w52h = perf.get("52w_high") or 0
            w52l = perf.get("52w_low") or 0
            pc1.metric("52-Week High", f"\u20b9{w52h:,.2f}")
            pc2.metric("52-Week Low", f"\u20b9{w52l:,.2f}")
            d50 = perf.get("50d_avg") or 0
            d200 = perf.get("200d_avg") or 0
            pc3.metric("50-Day Avg", f"\u20b9{d50:,.2f}")
            pc4.metric("200-Day Avg", f"\u20b9{d200:,.2f}")

            # 52-week range visualisation
            if w52h > w52l and price:
                pct_in_range = (price - w52l) / (w52h - w52l)
                st.markdown("**52-Week Range Position**")
                st.progress(min(max(pct_in_range, 0.0), 1.0))
                st.caption(f"\u20b9{w52l:,.2f} ← Current \u20b9{price:,.2f} → \u20b9{w52h:,.2f}")

            w52c = perf.get("52w_change")
            if w52c:
                st.metric("52-Week Change", f"{w52c:+.1%}")

        with tab_news:
            st.markdown("**Latest News** *(Google News RSS — free)*")
            with st.spinner("Fetching headlines..."):
                news = load_news(lookup_ticker, company.get("name"))
            if news:
                for item in news:
                    src = item.get("source", "")
                    pub = item.get("published", "")
                    st.markdown(
                        f"🔹 [{item['title']}]({item['link']})  \n"
                        f"<span style='color:{GREY}; font-size:0.85em'>"
                        f"{src} · {pub}</span>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No recent news found.")

            # ── FinBERT Sentiment Analysis ────────────────────────
            st.markdown("---")
            with st.expander("🧠 AI News Mood Analysis (FinBERT)", expanded=False):
                with st.spinner("Analyzing recent news headlines..."):
                    sent_data = load_finbert_sentiment(lookup_ticker)
                if "error" not in sent_data:
                    avg_s = sent_data["avg_sentiment"]
                    total_h = sent_data["total_headlines"]
                    s_col = GREEN if avg_s > 0.05 else (RED if avg_s < -0.05 else GOLD)
                    sc1, sc2, sc3 = st.columns(3)
                    sc1.metric("Avg News Mood", f"{avg_s:+.4f}",
                              help="Average mood of news headlines. Positive = good news, Negative = bad news")
                    sc2.metric("Headlines Analyzed", total_h)
                    label = "Positive \u2600\ufe0f" if avg_s > 0.05 else ("Negative \ud83c\udf27\ufe0f" if avg_s < -0.05 else "Neutral")
                    sc3.markdown(
                        f"<div style='text-align:center; padding:10px; border-radius:8px; "
                        f"border:2px solid {s_col}; margin-top:4px'>"
                        f"<p style='margin:0; font-size:0.85em; color:{GREY}'>News Mood</p>"
                        f"<p style='margin:0; font-size:1.5em; font-weight:700; color:{s_col}'>{label}</p>"
                        f"</div>", unsafe_allow_html=True)

                    # Daily sentiment chart
                    daily_df = sent_data["daily"]
                    if not daily_df.empty and len(daily_df) > 0:
                        daily_df = daily_df.copy()
                        daily_df["date"] = pd.to_datetime(daily_df["date"])
                        fig_sent = go.Figure()
                        colours = [GREEN if v > 0 else RED for v in daily_df["sentiment_score"]]
                        fig_sent.add_trace(go.Bar(
                            x=daily_df["date"], y=daily_df["sentiment_score"],
                            marker_color=colours,
                            text=[f"{v:+.3f}" for v in daily_df["sentiment_score"]],
                            textposition="outside",
                        ))
                        fig_sent.add_hline(y=0, line_dash="dash", line_color=GREY)
                        fig_sent.update_layout(
                            yaxis_title="News Mood Score", yaxis_range=[-1, 1],
                            template="plotly_dark", height=250,
                            margin=dict(t=10, b=20))
                        st.plotly_chart(fig_sent, use_container_width=True)

                    # Per-headline table
                    hdf = sent_data["headlines"]
                    if not hdf.empty:
                        st.markdown("**News Headlines & Mood Scores:**")
                        display_df = hdf[["date", "headline", "compound", "label"]].copy()
                        display_df.columns = ["Date", "Headline", "Mood Score", "Verdict"]
                        display_df["Mood Score"] = display_df["Mood Score"].apply(lambda x: f"{x:+.4f}")
                        st.dataframe(display_df, use_container_width=True, hide_index=True)
                else:
                    st.info(f"AI news analysis not available: {sent_data.get('error', 'Unknown error')}. "
                            f"Requires: `pip install transformers torch`")


def _kv(label: str, value, fmt: str = "s", tip: str = ""):
    """Render a key-value pair for fundamentals display with optional tooltip."""
    tip_html = (f" <span title='{tip}' style='cursor:help;opacity:0.5;font-size:0.85em'>"
                f"ℹ️</span>") if tip else ""
    if value is None:
        st.markdown(f"{label}{tip_html}: **N/A**", unsafe_allow_html=True)
        return
    try:
        if fmt == "s":
            st.markdown(f"{label}{tip_html}: **{value}**", unsafe_allow_html=True)
        elif fmt.endswith("%"):
            st.markdown(f"{label}{tip_html}: **{float(value):{fmt}}**", unsafe_allow_html=True)
        elif fmt.startswith("$"):
            st.markdown(f"{label}{tip_html}: **\u20b9{float(value):{fmt[1:]}}**", unsafe_allow_html=True)
        else:
            st.markdown(f"{label}{tip_html}: **{float(value):{fmt}}**", unsafe_allow_html=True)
    except (TypeError, ValueError):
        st.markdown(f"{label}{tip_html}: **{value}**", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
#  PAGE 3 – STOCK DETAIL
# ──────────────────────────────────────────────────────────────────────
def page_stock_detail():
    st.title("📊 Stock Details")

    recs = load_recommendations()
    tickers = recs["ticker"].tolist() if not recs.empty else [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"
    ]
    _sd_display_opts = [_ticker_display(t) for t in tickers]
    _sd_selected = st.selectbox("\U0001f50d Select Stock (type to search)", _sd_display_opts, index=0)
    ticker = _display_to_ticker(_sd_selected) if _sd_selected else tickers[0]
    days = st.slider("Lookback (days)", 30, 730, 365)

    # ── Fetch data ───────────────────────────────────────────────────
    df = load_price_data(ticker, days)
    if df.empty:
        st.error("No data available.")
        return

    rec_row = recs[recs["ticker"] == ticker].iloc[0] if (
        not recs.empty and ticker in recs["ticker"].values
    ) else None

    # ── Live quote banner (auto-refreshing fragment) ───────────────
    @st.fragment(run_every=REFRESH_INTERVAL)
    def _stock_detail_live_banner():
        """Auto-refreshing fragment for Stock Detail's live price banner & KPIs."""
        live = load_live_quote(ticker)
        if live and "error" not in live:
            lp = live.get("price") or 0
            lc = live.get("change") or 0
            lcp = live.get("change_pct") or 0
            mkt_state = live.get("market_state", "CLOSED")
            state_col = GREEN if mkt_state == "REGULAR" else GOLD
            st.markdown(
                f"**{live.get('name', ticker)}** · "
                f"<span style='font-size:1.3em; font-weight:700'>₹{lp:,.2f}</span> "
                f"<span style='color:{GREEN if lc >= 0 else RED}'>"
                f"{lc:+.2f} ({lcp:+.2f}%)</span> · "
                f"<span style='color:{state_col}'>● {mkt_state}</span>",
                unsafe_allow_html=True,
            )

        # ── KPI row ──────────────────────────────────────────────
        if rec_row is not None:
            _kpi_price = (live.get("price") if live and "error" not in live else None) or rec_row["close"]
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Live Price", f"₹{_kpi_price:,.2f}")
            c2.metric(
                "AI Prediction",
                rec_row["prediction"],
                delta=f"Chance of rise = {rec_row['prob_up']:.1%}",
                delta_color="normal" if rec_row["prediction"] == "UP" else "inverse",
            )
            c3.metric("Confidence", f"{rec_row.get('confidence_score', 0):.1f}%")

            sent_val = _safe_float(rec_row.get("sentiment", 0))
            c4.metric(
                "News Mood",
                f"{sent_val:+.3f}",
                delta="Positive ☀️" if sent_val > 0.1 else (
                    "Negative 🌧️" if sent_val < -0.1 else "Neutral"
                ),
                delta_color="normal" if sent_val > 0 else (
                    "inverse" if sent_val < 0 else "off"
                ),
            )
            c5.metric("Risk Level", rec_row.get("risk_grade", "N/A"))

    _stock_detail_live_banner()
    st.markdown("---")

    # ── Candlestick + Volume ─────────────────────────────────────────
    st.subheader(f"📈 {ticker} Price Chart")
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"], name="OHLC",
            increasing_line_color=GREEN, decreasing_line_color=RED,
        ),
        row=1, col=1,
    )

    # Add SMAs if available
    for col_name, color, dash in [
        ("SMA_20", BLUE, None),
        ("SMA_50", GOLD, "dash"),
    ]:
        if col_name in df.columns:
            display_name = "20-Day Average" if col_name == "SMA_20" else "50-Day Average"
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df[col_name], name=display_name,
                    line=dict(color=color, width=1.5, dash=dash),
                ),
                row=1, col=1,
            )

    # Volume bars
    vol_colours = [
        GREEN if c >= o else RED
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume",
               marker_color=vol_colours, opacity=0.5),
        row=2, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=600,
        xaxis_rangeslider_visible=False,
        margin=dict(t=30, b=30),
        legend=dict(orientation="h", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Model Probabilities Breakdown ────────────────────────────────
    if rec_row is not None:
        st.subheader("🤖 How Each AI Model Voted")
        probs = parse_model_probs(str(rec_row.get("model_probs", "{}")))
        if probs:
            mc1, mc2 = st.columns([2, 1])
            with mc1:
                fig_models = go.Figure()
                model_names = list(probs.keys())
                model_vals = list(probs.values())
                bar_colours = [GREEN if v >= 0.5 else RED for v in model_vals]
                fig_models.add_trace(
                    go.Bar(
                        x=model_names, y=model_vals,
                        marker_color=bar_colours,
                        text=[f"{v:.1%}" for v in model_vals],
                        textposition="outside",
                    )
                )
                fig_models.add_hline(y=0.5, line_dash="dash", line_color=GREY)
                fig_models.update_layout(
                    yaxis_range=[0, 1],
                    yaxis_title="Chance of Going Up",
                    template="plotly_dark",
                    height=350,
                    margin=dict(t=20),
                )
                st.plotly_chart(fig_models, use_container_width=True)

            with mc2:
                st.markdown("**Model Details**")
                for m, v in probs.items():
                    emoji = "🟢" if v >= 0.6 else ("🔴" if v < 0.4 else "🟡")
                    st.markdown(f"{emoji} **{m}**: {v:.1%}")

                ensemble_prob = rec_row["prob_up"]
                st.markdown("---")
                st.markdown(
                    f"**Combined AI Prediction — Chance of Going Up: {ensemble_prob:.1%}**"
                )

    # ── Price Prediction Projection ──────────────────────────────────
    if rec_row is not None:
        st.subheader("🔮 AI Price Forecast")
        er1 = _safe_float(rec_row.get("expected_return_1d", 0)) / 100
        er5 = _safe_float(rec_row.get("expected_return_5d", 0)) / 100
        current = rec_row["close"]

        proj_data = pd.DataFrame({
            "Horizon": ["Today", "1 Day", "5 Days"],
            "Price": [current, current * (1 + er1), current * (1 + er5)],
            "Return": [0, er1, er5],
        })

        pc1, pc2 = st.columns(2)
        with pc1:
            fig_proj = go.Figure()
            fig_proj.add_trace(
                go.Scatter(
                    x=proj_data["Horizon"],
                    y=proj_data["Price"],
                    mode="lines+markers+text",
                    text=[f"\u20b9{p:,.2f}" for p in proj_data["Price"]],
                    textposition="top center",
                    line=dict(color=BLUE, width=3),
                    marker=dict(size=12),
                )
            )
            fig_proj.update_layout(
                yaxis_title="Projected Price (\u20b9)",
                template="plotly_dark",
                height=300,
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig_proj, use_container_width=True)

        with pc2:
            st.metric(
                "1-Day Expected Change",
                f"{er1:+.2%}",
                delta=f"\u20b9{current * er1:+,.2f}",
                delta_color="normal" if er1 >= 0 else "inverse",
                help="How much the stock might move tomorrow",
            )
            st.metric(
                "5-Day Expected Change",
                f"{er5:+.2%}",
                delta=f"\u20b9{current * er5:+,.2f}",
                delta_color="normal" if er5 >= 0 else "inverse",
                help="How much the stock might move in a week",
            )
            ann = _safe_float(rec_row.get("annualised_estimate", 0))
            st.metric("Yearly Estimate", f"{ann:.1f}%",
                      help="Projected annual return if trend continues")
            wr = _safe_float(rec_row.get("win_rate_60d", 0))
            st.metric("60-Day Win Rate", f"{wr:.1f}%",
                      help="% of days the stock went up in the last 60 days")


# ──────────────────────────────────────────────────────────────────────
#  PAGE 3 – TECHNICAL ANALYSIS
# ──────────────────────────────────────────────────────────────────────
def page_technical():
    st.title("📈 Stock Health Check")
    st.info("📖 **What is this page?** It studies price charts and patterns to predict future price moves — "
            "like reading the 'body language' of a stock's price. Green = positive (good), Red = negative (caution).")

    recs = load_recommendations()
    tickers = recs["ticker"].tolist() if not recs.empty else [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"
    ]
    _ta_display_opts = [_ticker_display(t) for t in tickers]
    _ta_selected = st.selectbox("\U0001f50d Select Stock (type to search)", _ta_display_opts, index=0, key="ta_ticker")
    ticker = _display_to_ticker(_ta_selected) if _ta_selected else tickers[0]
    days = st.slider("Lookback (days)", 60, 730, 365, key="ta_days")

    df = load_technical_indicators(ticker, days)
    if df.empty:
        st.error("Could not load indicators.")
        return

    latest = df.iloc[-1]

    # ── Live Price Banner ────────────────────────────────────────────
    ta_live = load_live_quote(ticker)
    if ta_live and "error" not in ta_live:
        _ta_p = ta_live.get("price") or 0
        _ta_c = ta_live.get("change") or 0
        _ta_cp = ta_live.get("change_pct") or 0
        _ta_ms = ta_live.get("market_state", "CLOSED")
        _ta_sc = GREEN if _ta_ms == "REGULAR" else GOLD
        st.markdown(
            f"**{ta_live.get('name', ticker)}** · "
            f"<span style='font-size:1.3em; font-weight:700'>₹{_ta_p:,.2f}</span> "
            f"<span style='color:{GREEN if _ta_c >= 0 else RED}'>"
            f"{_ta_c:+.2f} ({_ta_cp:+.2f}%)</span> · "
            f"<span style='color:{_ta_sc}'>● {_ta_ms}</span>",
            unsafe_allow_html=True,
        )
    st.markdown("---")

    # ── Indicator Gauges ─────────────────────────────────────────────
    st.subheader("🎛️ Key Indicators (Latest)")
    g1, g2, g3, g4, g5, g6 = st.columns(6)

    def _gauge(col_obj, name, val, lo, hi, fmt=".1f"):
        colour = GREEN if val > (lo + hi) / 2 else RED
        col_obj.markdown(
            f"<div style='text-align:center'>"
            f"<span style='font-size:0.9em; color:{GREY}'>{name}</span><br>"
            f"<span style='font-size:1.8em; font-weight:700; color:{colour}'>"
            f"{val:{fmt}}</span></div>",
            unsafe_allow_html=True,
        )

    rsi = _safe_float(latest.get("RSI", 50))
    macd = _safe_float(latest.get("MACD", 0))
    adx = _safe_float(latest.get("ADX", 0))
    mfi = _safe_float(latest.get("MFI", 50))
    bb_pct = _safe_float(latest.get("BB_Pct", 0.5))
    atr_pct = _safe_float(latest.get("ATR_Pct", 0))

    _gauge(g1, "Momentum (RSI)", rsi, 30, 70)
    _gauge(g2, "Trend (MACD)", macd, -1, 1, "+.3f")
    _gauge(g3, "Trend Strength", adx, 0, 50)
    _gauge(g4, "Money Flow", mfi, 20, 80)
    _gauge(g5, "Price Band", bb_pct, 0, 1, ".2f")
    _gauge(g6, "Daily Swing %", atr_pct, 0, 5, ".2f")

    # Signal interpretation
    st.markdown("---")
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.markdown("**Momentum**")
        if rsi > 70:
            st.error("⚠️ RSI > 70 — Stock may be overpriced (too many buyers, price might drop soon)")
        elif rsi < 30:
            st.success("✅ RSI < 30 — Stock may be underpriced (could bounce back — potential buy opportunity)")
        else:
            st.info(f"➡️ RSI = {rsi:.0f} — Price is in a normal range")

    with ic2:
        st.markdown("**Trend Direction**")
        if macd > 0:
            st.success("✅ Price trend is upward — good sign")
        else:
            st.error("⚠️ Price trend is downward — be cautious")

    with ic3:
        st.markdown("**Trend Strength**")
        if adx > 25:
            st.success(f"✅ ADX = {adx:.0f} — Strong clear trend (predictions more reliable)")
        else:
            st.warning(f"➡️ ADX = {adx:.0f} — Price is moving sideways (harder to predict)")

    st.markdown("---")

    # ── RSI Chart ────────────────────────────────────────────────────
    st.subheader("📉 Momentum Indicator (RSI)")
    st.caption("💡 RSI measures buying vs selling pressure. Above 70 = possibly overpriced. Below 30 = possibly underpriced.")
    if "RSI" in df.columns:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(
            x=df.index, y=df["RSI"], name="RSI",
            line=dict(color=BLUE, width=2),
        ))
        fig_rsi.add_hrect(y0=70, y1=100, fillcolor=RED, opacity=0.1,
                          line_width=0)
        fig_rsi.add_hrect(y0=0, y1=30, fillcolor=GREEN, opacity=0.1,
                          line_width=0)
        fig_rsi.add_hline(y=70, line_dash="dash", line_color=RED, opacity=0.5)
        fig_rsi.add_hline(y=30, line_dash="dash", line_color=GREEN, opacity=0.5)
        fig_rsi.update_layout(
            template="plotly_dark", height=250,
            yaxis_range=[0, 100], margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_rsi, use_container_width=True)

    # ── MACD Chart ───────────────────────────────────────────────────
    st.subheader("📊 Trend Direction (MACD)")
    st.caption("💡 When the blue line crosses above the orange line, it's a buy signal. Below = sell signal.")
    macd_cols = ["MACD"]
    if all(c in df.columns for c in macd_cols):
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(
            x=df.index, y=df["MACD"], name="MACD",
            line=dict(color=BLUE, width=2),
        ))
        # Signal line approximation (9-period EMA of MACD)
        if "MACD" in df.columns:
            signal = df["MACD"].ewm(span=9).mean()
            fig_macd.add_trace(go.Scatter(
                x=df.index, y=signal, name="Signal",
                line=dict(color=GOLD, width=1.5, dash="dash"),
            ))
            histogram = df["MACD"] - signal
            fig_macd.add_trace(go.Bar(
                x=df.index, y=histogram, name="Histogram",
                marker_color=[GREEN if h >= 0 else RED for h in histogram],
                opacity=0.5,
            ))
        fig_macd.add_hline(y=0, line_dash="solid", line_color=GREY, opacity=0.3)
        fig_macd.update_layout(
            template="plotly_dark", height=300,
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_macd, use_container_width=True)

    # ── Bollinger Bands ──────────────────────────────────────────────
    st.subheader("📐 Price Channel (Bollinger Bands)")
    st.caption("💡 The grey band shows the normal price range. When price touches the bottom, the stock may be cheap. Top = may be expensive.")
    if "BB_High" in df.columns and "BB_Low" in df.columns:
        fig_bb = go.Figure()
        fig_bb.add_trace(go.Scatter(
            x=df.index, y=df["BB_High"], name="Upper Band",
            line=dict(color=GREY, width=1),
        ))
        fig_bb.add_trace(go.Scatter(
            x=df.index, y=df["BB_Low"], name="Lower Band",
            line=dict(color=GREY, width=1),
            fill="tonexty", fillcolor="rgba(41, 121, 255, 0.1)",
        ))
        fig_bb.add_trace(go.Scatter(
            x=df.index, y=df["Close"], name="Close",
            line=dict(color=BLUE, width=2),
        ))
        if "SMA_20" in df.columns:
            fig_bb.add_trace(go.Scatter(
                x=df.index, y=df["SMA_20"], name="SMA 20",
                line=dict(color=GOLD, width=1, dash="dot"),
            ))
        fig_bb.update_layout(
            template="plotly_dark", height=400,
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_bb, use_container_width=True)

    # ── Volume Analysis ──────────────────────────────────────────────
    st.subheader("📊 Buying & Selling Pressure")
    vol_tab_labels = {"OBV": "Buying Pressure (OBV)", "CMF": "Money Flow (CMF)", "MFI": "Money Flow Index"}
    vol_cols_present = [c for c in ["OBV", "CMF", "MFI"] if c in df.columns]
    if vol_cols_present:
        tabs = st.tabs([vol_tab_labels.get(c, c) for c in vol_cols_present])
        for tab, col_name in zip(tabs, vol_cols_present):
            with tab:
                fig_v = go.Figure()
                fig_v.add_trace(go.Scatter(
                    x=df.index, y=df[col_name], name=col_name,
                    line=dict(color=BLUE, width=2),
                    fill="tozeroy", fillcolor="rgba(41, 121, 255, 0.15)",
                ))
                if col_name in ("CMF", "MFI"):
                    fig_v.add_hline(y=0, line_dash="solid", line_color=GREY,
                                    opacity=0.4)
                fig_v.update_layout(
                    template="plotly_dark", height=250,
                    margin=dict(t=10, b=10),
                )
                st.plotly_chart(fig_v, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────
#  PAGE 4 – BACKTEST RESULTS
# ──────────────────────────────────────────────────────────────────────
def page_backtest():
    st.title("💰 AI Performance Dashboard")
    st.caption("📖 See how the AI is performing — both with real bot trades and historical simulations.")

    # ══════════════════════════════════════════════════════════════════
    #  SECTION 1: REAL BOT TRADING RESULTS
    # ══════════════════════════════════════════════════════════════════
    st.header("📊 Real Bot Trading Results")
    st.caption("These are actual buy/sell decisions made by your AI trading bot in Practice Trading mode.")

    # Load both swing and intraday trade data
    swing_state = _load_paper_state()
    intraday_state = _load_intraday_state()

    swing_closed = swing_state.get("closed_trades", [])
    intraday_closed = intraday_state.get("closed_trades", [])

    # Combine for overall stats
    all_closed = []
    for t in swing_closed:
        t_copy = dict(t)
        t_copy["mode"] = "Buy & Hold"
        all_closed.append(t_copy)
    for t in intraday_closed:
        t_copy = dict(t)
        t_copy["mode"] = "Quick Trade"
        all_closed.append(t_copy)

    # ── Current open positions (unrealised P&L) ──────────────────────
    swing_positions = swing_state.get("positions", {})
    intraday_positions = intraday_state.get("positions", {})

    if swing_positions or intraday_positions:
        st.subheader("📌 Currently Held Positions")
        open_rows = []
        for ticker, pos in swing_positions.items():
            try:
                q = load_live_quote(ticker)
                curr = q.get("price") or q.get("close") or pos["avg_price"]
            except Exception:
                curr = pos["avg_price"]
            cost = pos.get("cost", pos["shares"] * pos["avg_price"])
            curr_val = pos["shares"] * curr
            pnl = curr_val - cost
            pnl_pct = (pnl / cost * 100) if cost else 0
            open_rows.append({
                "Stock": ticker.replace(".NS", ""),
                "Mode": "Buy & Hold",
                "Shares": pos["shares"],
                "Buy Price": pos["avg_price"],
                "Current Price": round(curr, 2),
                "Invested": round(cost, 2),
                "Current Value": round(curr_val, 2),
                "P&L (₹)": round(pnl, 2),
                "P&L (%)": round(pnl_pct, 2),
                "Bought On": pos.get("date", "N/A"),
                "TP%": round(pos["dynamic_tp_pct"], 1) if pos.get("dynamic_tp_pct") else "—",
                "Trail%": round(pos["dynamic_trail_pct"], 1) if pos.get("dynamic_trail_pct") else "—",
            })
        for ticker, pos in intraday_positions.items():
            try:
                q = load_live_quote(ticker)
                curr = q.get("price") or q.get("close") or pos.get("entry_price", pos.get("avg_price", 0))
            except Exception:
                curr = pos.get("entry_price", pos.get("avg_price", 0))
            entry = pos.get("entry_price", pos.get("avg_price", 0))
            cost = pos.get("cost", pos.get("shares", 0) * entry)
            shares = pos.get("shares", 0)
            curr_val = shares * curr
            pnl = curr_val - cost
            pnl_pct = (pnl / cost * 100) if cost else 0
            open_rows.append({
                "Stock": ticker.replace(".NS", ""),
                "Mode": "Quick Trade",
                "Shares": shares,
                "Buy Price": entry,
                "Current Price": round(curr, 2),
                "Invested": round(cost, 2),
                "Current Value": round(curr_val, 2),
                "P&L (₹)": round(pnl, 2),
                "P&L (%)": round(pnl_pct, 2),
                "Bought On": pos.get("date", pos.get("entry_time", "N/A")),
                "TP%": round(pos["dynamic_tp"], 2) if pos.get("dynamic_tp") else "—",
                "Trail%": round(pos["dynamic_trail"], 2) if pos.get("dynamic_trail") else "—",
            })

        if open_rows:
            open_df = pd.DataFrame(open_rows)
            total_invested = open_df["Invested"].sum()
            total_current = open_df["Current Value"].sum()
            total_pnl = open_df["P&L (₹)"].sum()
            total_pnl_pct = (total_pnl / total_invested * 100) if total_invested else 0

            oc1, oc2, oc3, oc4 = st.columns(4)
            oc1.metric("Total Invested", f"₹{total_invested:,.0f}")
            oc2.metric("Current Value", f"₹{total_current:,.0f}")
            pnl_color = "normal" if total_pnl >= 0 else "inverse"
            oc3.metric("Unrealised P&L", f"₹{total_pnl:,.0f}", delta=f"{total_pnl_pct:+.2f}%", delta_color=pnl_color)
            oc4.metric("Open Positions", str(len(open_rows)))

            st.dataframe(
                open_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Buy Price": st.column_config.NumberColumn(format="₹%.2f"),
                    "Current Price": st.column_config.NumberColumn(format="₹%.2f"),
                    "Invested": st.column_config.NumberColumn(format="₹%.2f"),
                    "Current Value": st.column_config.NumberColumn(format="₹%.2f"),
                    "P&L (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                    "P&L (%)": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )

    # ── Completed trades overview ────────────────────────────────────
    if all_closed:
        st.subheader("✅ Completed Trades")

        trades_df = pd.DataFrame(all_closed)

        # Overall KPIs
        total_trades = len(trades_df)
        wins = sum(1 for t in all_closed if t.get("pnl", 0) > 0)
        losses = total_trades - wins
        win_rate = (wins / total_trades * 100) if total_trades else 0
        total_pnl = sum(t.get("pnl", 0) for t in all_closed)
        total_fees = sum(t.get("fees", 0) for t in all_closed)
        avg_pnl_pct = sum(t.get("pnl_pct", 0) for t in all_closed) / total_trades if total_trades else 0
        best_trade = max(all_closed, key=lambda x: x.get("pnl", 0))
        worst_trade = min(all_closed, key=lambda x: x.get("pnl", 0))

        # Capital tracking
        swing_capital = swing_state.get("capital", 100000)
        swing_cash = swing_state.get("cash", 100000)
        intraday_capital = intraday_state.get("capital", 100000)
        intraday_cash = intraday_state.get("cash", 100000)

        # Calculate total portfolio values
        swing_pos_value = sum(
            pos["shares"] * pos["avg_price"]
            for pos in swing_state.get("positions", {}).values()
        )
        intraday_pos_value = sum(
            pos.get("shares", 0) * pos.get("entry_price", pos.get("avg_price", 0))
            for pos in intraday_state.get("positions", {}).values()
        )
        total_portfolio = swing_cash + swing_pos_value + intraday_cash + intraday_pos_value
        total_starting = swing_capital + intraday_capital
        overall_return_pct = ((total_portfolio - total_starting) / total_starting * 100) if total_starting else 0

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Total Trades", str(total_trades),
                   help="Total buy+sell round trips completed by the bot")
        k2.metric("Win Rate", f"{win_rate:.1f}%",
                   help="% of trades that made money. Above 55% = good.")
        pnl_delta = f"{'+'if total_pnl >= 0 else ''}₹{total_pnl:,.0f}"
        k3.metric("Total P&L", pnl_delta,
                   help="Total profit/loss from all completed trades")
        k4.metric("Avg Return/Trade", f"{avg_pnl_pct:+.2f}%",
                   help="Average profit percentage per trade")
        k5.metric("Total Fees Paid", f"₹{total_fees:,.0f}",
                   help="Brokerage + taxes paid across all trades")
        k6.metric("Portfolio Return", f"{overall_return_pct:+.2f}%",
                   help="Overall return across both swing + intraday accounts")

        # ── P&L over time chart ──────────────────────────────────────
        if len(trades_df) >= 2 and "exit_date" in trades_df.columns:
            st.subheader("📈 Cumulative Profit/Loss Over Time")
            try:
                trades_df["exit_dt"] = pd.to_datetime(trades_df["exit_date"], errors="coerce")
                sorted_trades = trades_df.dropna(subset=["exit_dt"]).sort_values("exit_dt")
                if not sorted_trades.empty:
                    sorted_trades["cumulative_pnl"] = sorted_trades["pnl"].cumsum()
                    fig_cum = go.Figure()
                    fig_cum.add_trace(go.Scatter(
                        x=sorted_trades["exit_dt"],
                        y=sorted_trades["cumulative_pnl"],
                        mode="lines+markers",
                        line=dict(color=BLUE, width=2.5),
                        fill="tozeroy",
                        fillcolor="rgba(41, 121, 255, 0.08)",
                        marker=dict(
                            color=[GREEN if p > 0 else RED for p in sorted_trades["pnl"]],
                            size=8,
                        ),
                        hovertemplate=(
                            "<b>%{customdata[0]}</b><br>"
                            "Date: %{x|%Y-%m-%d %H:%M}<br>"
                            "Trade P&L: ₹%{customdata[1]:,.2f}<br>"
                            "Cumulative P&L: ₹%{y:,.2f}<br>"
                            "<extra></extra>"
                        ),
                        customdata=list(zip(
                            sorted_trades["ticker"],
                            sorted_trades["pnl"],
                        )),
                    ))
                    fig_cum.add_hline(y=0, line_dash="dash", line_color=GREY)
                    fig_cum.update_layout(
                        yaxis_title="Cumulative P&L (₹)",
                        template="plotly_dark",
                        height=350,
                        margin=dict(t=20, b=20),
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig_cum, use_container_width=True)
            except Exception:
                pass

        # ── Best / Worst trade ───────────────────────────────────────
        bc1, bc2 = st.columns(2)
        with bc1:
            st.markdown(
                f"🏆 **Best Trade**: {best_trade.get('ticker', '?').replace('.NS', '')} "
                f"— **₹{best_trade.get('pnl', 0):+,.2f}** ({best_trade.get('pnl_pct', 0):+.2f}%)"
            )
        with bc2:
            st.markdown(
                f"💔 **Worst Trade**: {worst_trade.get('ticker', '?').replace('.NS', '')} "
                f"— **₹{worst_trade.get('pnl', 0):+,.2f}** ({worst_trade.get('pnl_pct', 0):+.2f}%)"
            )

        # ── Win/Loss by mode breakdown ───────────────────────────────
        if len(trades_df) > 0 and "mode" in trades_df.columns:
            st.subheader("📊 Performance by Trading Mode")
            mc1, mc2 = st.columns(2)
            for col_widget, mode_name in [(mc1, "Buy & Hold"), (mc2, "Quick Trade")]:
                mode_trades = [t for t in all_closed if t.get("mode") == mode_name]
                if mode_trades:
                    m_total = len(mode_trades)
                    m_wins = sum(1 for t in mode_trades if t.get("pnl", 0) > 0)
                    m_wr = (m_wins / m_total * 100) if m_total else 0
                    m_pnl = sum(t.get("pnl", 0) for t in mode_trades)
                    with col_widget:
                        st.metric(f"{mode_name}", f"{m_total} trades")
                        st.caption(f"Win Rate: **{m_wr:.1f}%** | P&L: **₹{m_pnl:+,.0f}**")
                else:
                    with col_widget:
                        st.metric(f"{mode_name}", "0 trades")
                        st.caption("No trades yet")

        # ── Full trade log ───────────────────────────────────────────
        with st.expander("📝 Full Trade Log", expanded=False):
            display_cols = ["mode", "ticker", "shares", "entry_price", "exit_price",
                            "entry_date", "exit_date", "pnl", "pnl_pct", "fees",
                            "result", "exit_reason"]
            avail_cols = [c for c in display_cols if c in trades_df.columns]
            show_df = trades_df[avail_cols].copy()
            if "ticker" in show_df.columns:
                show_df["ticker"] = show_df["ticker"].str.replace(".NS", "", regex=False)
            st.dataframe(
                show_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "mode": st.column_config.TextColumn("Mode"),
                    "ticker": st.column_config.TextColumn("Stock"),
                    "shares": st.column_config.NumberColumn("Shares"),
                    "entry_price": st.column_config.NumberColumn("Buy Price", format="₹%.2f"),
                    "exit_price": st.column_config.NumberColumn("Sell Price", format="₹%.2f"),
                    "entry_date": st.column_config.TextColumn("Bought On"),
                    "exit_date": st.column_config.TextColumn("Sold On"),
                    "pnl": st.column_config.NumberColumn("P&L (₹)", format="₹%.2f"),
                    "pnl_pct": st.column_config.NumberColumn("P&L (%)", format="%.2f%%"),
                    "fees": st.column_config.NumberColumn("Fees (₹)", format="₹%.2f"),
                    "result": st.column_config.TextColumn("Result"),
                    "exit_reason": st.column_config.TextColumn("Reason"),
                },
            )
    else:
        # No completed trades yet
        if not swing_positions and not intraday_positions:
            st.info(
                "🤖 No bot trades yet. Go to **Practice Trading** page → "
                "enable **Auto-Pilot** or click **Full Auto** to start trading. "
                "Your real trade results will appear here automatically!"
            )
        else:
            st.info("Your bot has open positions (shown above) but hasn't completed any sell trades yet. "
                    "Results will appear here as trades are closed.")

    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════
    #  SECTION 2: HISTORICAL BACKTEST SIMULATION
    # ══════════════════════════════════════════════════════════════════
    st.header("🔬 Historical AI Simulation (Backtest)")
    st.caption("How the AI *would have* performed on years of past data. This tests the model on "
               "historical prices it never saw during training.")

    # Find available backtest tickers
    equity_files = glob.glob(str(RESULTS_DIR / "backtest_equity_*.csv"))
    available = sorted(set(
        Path(f).stem.split("_")[2] for f in equity_files
    ))

    # ── Stock picker: let user select any stock or pick from existing ──
    from config import DEFAULT_UNIVERSE as _bt_universe
    all_choices = sorted(set(available + _bt_universe))

    col_pick, col_run = st.columns([3, 1])
    with col_pick:
        ticker = st.selectbox(
            "Select a stock to view backtest results",
            all_choices,
            index=0 if all_choices else 0,
            help="Pick any stock. If no backtest exists yet, click 'Run Backtest' to generate one automatically.",
        )
    with col_run:
        st.markdown("<br>", unsafe_allow_html=True)  # vertical alignment
        run_clicked = st.button("🚀 Run Backtest", use_container_width=True,
                                help="Run a full AI backtest simulation for this stock. Takes 2-5 minutes.")

    # Check if results exist for this ticker
    has_results = any(ticker in f for f in equity_files)

    if run_clicked or not has_results:
        if not has_results:
            st.info(f"No backtest results found for **{ticker}**. Running backtest automatically...")
        else:
            st.info(f"Re-running backtest for **{ticker}**...")

        with st.spinner(f"⏳ Running AI backtest for {ticker} (this may take 2-5 minutes)..."):
            try:
                from backtester import Backtester, build_full_dataset
                import yfinance as yf

                # Check how much data is available for this stock
                # to adapt parameters for recently-listed stocks
                try:
                    hist = yf.Ticker(ticker).history(period="max")
                    n_rows = len(hist) if hist is not None else 0
                except Exception:
                    n_rows = 0

                if n_rows < 120:
                    st.error(f"Not enough historical data for {ticker} ({n_rows} days). "
                             f"Need at least 120 trading days (~6 months).")
                    return

                # Adapt training window & start date based on available data
                if n_rows >= 560:
                    # Plenty of data: standard settings
                    min_train = 500
                    start_date = "2014-01-01"
                elif n_rows >= 300:
                    # Medium data: reduce training window
                    min_train = 180
                    start_date = (hist.index[0] - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
                else:
                    # Limited data (new stocks like SWIGGY): minimal training
                    min_train = max(60, n_rows - 60)
                    start_date = (hist.index[0] - pd.Timedelta(days=30)).strftime("%Y-%m-%d")

                bt = Backtester(
                    buy_threshold=0.65,
                    sell_threshold=0.35,
                    initial_capital=100_000.0,
                    min_train_days=min_train,
                    retrain_every=min(63, max(21, min_train // 4)),
                )
                bt.run(ticker=ticker, start=start_date)
                st.success(f"✅ Backtest for {ticker} completed!")
                # Clear cache so new results are loaded
                load_backtest_equity.clear()
                load_backtest_trades.clear()
                st.rerun()
            except Exception as e:
                st.error(f"Backtest failed for {ticker}: {e}")
                return

    if not has_results:
        return

    equity = load_backtest_equity(ticker)
    trades = load_backtest_trades(ticker)

    if equity.empty:
        st.info("No equity curve data.")
        return

    # ── Parse final metrics from report file ─────────────────────────
    report_files = sorted(glob.glob(str(REPORTS_DIR / f"backtest_{ticker}_*.txt")))
    metrics = {}
    if report_files:
        try:
            with open(report_files[-1], "r") as f:
                content = f.read()
            for line in content.splitlines():
                line = line.strip()
                if "Total Return:" in line:
                    metrics["total_return"] = line.split(":")[-1].strip()
                elif "Annualised Return:" in line:
                    metrics["annual_return"] = line.split(":")[-1].strip()
                elif "Sharpe Ratio:" in line:
                    metrics["sharpe"] = line.split(":")[-1].strip()
                elif "Max Drawdown:" in line and "Duration" not in line:
                    metrics["max_dd"] = line.split(":")[-1].strip()
                elif "Win Rate:" in line:
                    metrics["win_rate"] = line.split(":")[-1].strip()
                elif "Profit Factor:" in line:
                    metrics["profit_factor"] = line.split(":")[-1].strip()
                elif "Total Trades:" in line:
                    metrics["total_trades"] = line.split(":")[-1].strip()
                elif "Buy & Hold Return:" in line:
                    metrics["bh_return"] = line.split(":")[-1].strip()
        except Exception:
            pass

    # ── KPI row ──────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Return", metrics.get("total_return", "N/A"),
              help="How much money the AI would have made overall.")
    c2.metric("Yearly Return", metrics.get("annual_return", "N/A"),
              help="Average yearly gain if you had kept trading with the AI.")
    c3.metric("Risk-Adjusted Return", metrics.get("sharpe", "N/A"),
              help="Return per unit of risk. Above 1.0 = good, above 2.0 = excellent.")
    c4.metric("Biggest Drop", metrics.get("max_dd", "N/A"),
              help="The largest peak-to-valley loss during the simulation. Smaller = safer.")
    c5.metric("Win Rate", metrics.get("win_rate", "N/A"),
              help="% of trades that made money. Above 55% = good, 50% = break-even.")
    c6.metric("Profit/Loss Ratio", metrics.get("profit_factor", "N/A"),
              help="Total profits ÷ total losses. Above 1.5 = solid, below 1.0 = losing money.")

    st.markdown("---")

    # ── Equity Curve ─────────────────────────────────────────────────
    st.subheader("📈 Portfolio Value Over Time")
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(
        x=equity["date"], y=equity["portfolio_value"],
        name="Strategy",
        line=dict(color=BLUE, width=2.5),
        fill="tozeroy", fillcolor="rgba(41, 121, 255, 0.1)",
    ))

    # Buy & Hold line if present
    if "buy_hold_value" in equity.columns:
        fig_eq.add_trace(go.Scatter(
            x=equity["date"], y=equity["buy_hold_value"],
            name="Buy & Hold",
            line=dict(color=GREY, width=1.5, dash="dash"),
        ))

    fig_eq.update_layout(
        yaxis_title="Portfolio Value (₹)",
        template="plotly_dark",
        height=450,
        margin=dict(t=30, b=30),
        hovermode="x unified",
    )
    st.plotly_chart(fig_eq, use_container_width=True)

    # ── Drawdown Chart ───────────────────────────────────────────────
    if "portfolio_value" in equity.columns:
        st.subheader("📉 Losses from Peak")
        st.caption("Shows how much value was lost from the highest point. Deeper dips = higher risk.")
        peak = equity["portfolio_value"].cummax()
        dd = (equity["portfolio_value"] - peak) / peak * 100

        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(
            x=equity["date"], y=dd,
            fill="tozeroy", fillcolor="rgba(255, 23, 68, 0.2)",
            line=dict(color=RED, width=1.5),
            name="Drawdown %",
        ))
        fig_dd.update_layout(
            yaxis_title="Loss from peak (%)",
            template="plotly_dark",
            height=250,
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_dd, use_container_width=True)

    # ── Trade Distribution ───────────────────────────────────────────
    if not trades.empty and "pnl_pct" in trades.columns:
        st.subheader("📊 How Much Each Trade Made or Lost")

        tc1, tc2 = st.columns(2)
        with tc1:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=trades["pnl_pct"],
                nbinsx=25,
                marker_color=BLUE,
                opacity=0.8,
            ))
            fig_hist.add_vline(x=0, line_dash="dash", line_color=GREY)
            fig_hist.update_layout(
                xaxis_title="Trade Return (%)",
                yaxis_title="Count",
                template="plotly_dark",
                height=350,
                margin=dict(t=10),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with tc2:
            # Win/Loss pie
            wins = (trades["pnl_pct"] > 0).sum()
            losses = (trades["pnl_pct"] <= 0).sum()
            fig_pie = go.Figure()
            fig_pie.add_trace(go.Pie(
                labels=["Wins", "Losses"],
                values=[wins, losses],
                marker_colors=[GREEN, RED],
                hole=0.5,
                textinfo="label+value+percent",
                textfont_size=14,
            ))
            fig_pie.update_layout(
                template="plotly_dark",
                height=350,
                margin=dict(t=10, b=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    # ── Trade Log ────────────────────────────────────────────────────
    if not trades.empty:
        st.subheader("📝 Trade Log")
        st.dataframe(
            trades,
            use_container_width=True,
            hide_index=True,
            column_config={
                "entry_price": st.column_config.NumberColumn(
                    "Buy Price (₹)", format="₹%.2f"
                ),
                "exit_price": st.column_config.NumberColumn(
                    "Sell Price (₹)", format="₹%.2f"
                ),
                "pnl": st.column_config.NumberColumn(
                    "Profit/Loss (₹)", format="₹%.2f"
                ),
                "pnl_pct": st.column_config.NumberColumn(
                    "Profit/Loss %", format="%.2f%%"
                ),
            },
        )


# ──────────────────────────────────────────────────────────────────────
#  PAGE 5 – BOT TRADING  (paper-trading buy / sell tracker)
# ──────────────────────────────────────────────────────────────────────

TRADES_DIR = ROOT / "trades"
PAPER_TRADES_FILE = TRADES_DIR / "paper_trades.json"
INTRADAY_TRADES_FILE = TRADES_DIR / "paper_intraday.json"
AUTO_LOG_FILE = TRADES_DIR / "auto_trade_log.json"

# ── Thread-safe file I/O lock (prevents corruption from bg thread + UI) ──
_FILE_IO_LOCK = threading.Lock()
# Cycle-level lock: prevents background thread from clobbering UI state changes
_SWING_CYCLE_LOCK = threading.Lock()
_INTRADAY_CYCLE_LOCK = threading.Lock()


def _atomic_json_write(filepath: Path, data: dict, max_retries: int = 5) -> None:
    """
    Atomically write JSON data to *filepath* with retry.
    On Windows, os.replace() can fail with PermissionError / FileNotFoundError
    when antivirus or another thread briefly locks the target file.
    """
    tmp = filepath.with_suffix(".tmp")
    text = json.dumps(data, indent=2, default=str)
    for attempt in range(max_retries):
        try:
            tmp.write_text(text)
            os.replace(str(tmp), str(filepath))
            return
        except (PermissionError, FileNotFoundError, OSError):
            if attempt < max_retries - 1:
                time.sleep(0.05 * (attempt + 1))
            else:
                # Last resort: direct write (non-atomic but won't crash)
                filepath.write_text(text)
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass

# ── Realistic trading costs (Zerodha-like flat fee model) ────────────
BROKERAGE_PER_ORDER = 20.0        # ₹20 flat per executed order
STT_DELIVERY_RATE = 0.001         # 0.1% STT for delivery (sell side)
STT_INTRADAY_RATE = 0.00025       # 0.025% STT for intraday (sell side)
GST_RATE = 0.18                   # 18% GST on brokerage
STAMP_DUTY_RATE = 0.00015         # 0.015% stamp duty (buy side)
EXCHANGE_TXN_RATE = 0.0000345     # NSE exchange turnover charge
SEBI_CHARGE_RATE = 0.000001       # SEBI regulatory charge
DP_CHARGES = 15.93                # ₹13.50 + GST — per delivery sell

# ── Pro-trader risk management constants ─────────────────────────────
MAX_SWING_POSITIONS = 10          # max simultaneous swing positions
MAX_INTRADAY_POSITIONS = 3        # max simultaneous intraday positions
MAX_DRAWDOWN_PCT = 15.0           # halt trading if portfolio drops 15%
DAILY_LOSS_LIMIT_PCT = 2.0        # halt intraday if day loss > 2% of capital
SLIPPAGE_BPS = 5                  # 0.05% slippage per side (bid-ask spread)
MAX_SWING_HOLD_DAYS = 30          # force-sell swing positions after 30 calendar days
INTRADAY_CONSEC_LOSS_LIMIT = 3    # pause after 3 consecutive intraday losses
INTRADAY_COOLDOWN_CYCLES = 6      # skip 6 scan cycles (30 min) after consec loss
INTRADAY_NO_ENTRY_AFTER = 15 * 60 + 0   # 15:00 IST — no new entries (30 min before close)
INTRADAY_OPENING_SKIP_MIN = 15    # skip first 15 min (9:15-9:30 gap fills & whipsaws)

# ── NSE Holidays 2025-2026 (Gazette-notified) ───────────────────────
# Update this list yearly from https://www.nseindia.com/resources/exchange-communication-holidays
NSE_HOLIDAYS = {
    # 2025
    "2025-02-26",  # Maha Shivaratri
    "2025-03-14",  # Holi
    "2025-03-31",  # Id-Ul-Fitr (Ramadan)
    "2025-04-10",  # Shri Mahavir Jayanti
    "2025-04-14",  # Dr. Ambedkar Jayanti
    "2025-04-18",  # Good Friday
    "2025-05-01",  # Maharashtra Day
    "2025-08-15",  # Independence Day
    "2025-08-27",  # Ganesh Chaturthi
    "2025-10-02",  # Mahatma Gandhi Jayanti / Dussehra
    "2025-10-21",  # Diwali (Lakshmi Puja)
    "2025-10-22",  # Diwali Balipratipada
    "2025-11-05",  # Guru Nanak Jayanti
    "2025-12-25",  # Christmas
    # 2026 (provisional — update when NSE publishes final list)
    "2026-01-26",  # Republic Day
    "2026-02-17",  # Maha Shivaratri
    "2026-03-03",  # Holi
    "2026-03-20",  # Id-Ul-Fitr
    "2026-03-30",  # Shri Mahavir Jayanti
    "2026-04-03",  # Good Friday
    "2026-04-14",  # Dr. Ambedkar Jayanti
    "2026-05-01",  # Maharashtra Day
    "2026-05-25",  # Buddha Purnima
    "2026-06-26",  # Id-Ul-Adha (Bakri Id)
    "2026-07-17",  # Muharram
    "2026-08-15",  # Independence Day
    "2026-09-16",  # Milad-Un-Nabi
    "2026-10-02",  # Mahatma Gandhi Jayanti
    "2026-10-20",  # Dussehra
    "2026-11-09",  # Diwali (Lakshmi Puja)
    "2026-11-10",  # Diwali Balipratipada
    "2026-11-24",  # Guru Nanak Jayanti
    "2026-12-25",  # Christmas
}

def _calc_fees(price: float, shares: int, side: str,
               is_intraday: bool = False) -> float:
    """Calculate realistic brokerage + taxes for a trade."""
    turnover = price * shares
    brokerage = BROKERAGE_PER_ORDER
    gst = brokerage * GST_RATE
    stt_rate = STT_INTRADAY_RATE if is_intraday else STT_DELIVERY_RATE
    # STT: delivery = 0.1% on buy AND sell; intraday = 0.025% on sell only
    if is_intraday:
        stt = turnover * stt_rate if side == "SELL" else 0
    else:
        stt = turnover * stt_rate  # delivery STT on both sides
    stamp = turnover * STAMP_DUTY_RATE if side == "BUY" else 0
    exchange = turnover * EXCHANGE_TXN_RATE
    sebi = turnover * SEBI_CHARGE_RATE
    dp = DP_CHARGES if (side == "SELL" and not is_intraday) else 0
    return round(brokerage + gst + stt + stamp + exchange + sebi + dp, 2)


def _load_paper_state() -> dict:
    """Load persisted paper-trading state from disk (thread-safe)."""
    with _FILE_IO_LOCK:
        if PAPER_TRADES_FILE.exists():
            try:
                s = json.loads(PAPER_TRADES_FILE.read_text())
                s.setdefault("auto_log", [])
                s.setdefault("auto_enabled", False)
                s.setdefault("last_auto_scan", None)
                s.setdefault("watchlist", [])
                return s
            except Exception:
                pass
    return {
        "capital": 100000.0,
        "cash": 100000.0,
        "positions": {},
        "closed_trades": [],
        "trade_counter": 0,
        "auto_log": [],
        "auto_enabled": False,
        "last_auto_scan": None,
        "watchlist": [],
    }


def _save_paper_state(state: dict) -> None:
    """Persist paper-trading state to disk (thread-safe, atomic write)."""
    with _FILE_IO_LOCK:
        TRADES_DIR.mkdir(parents=True, exist_ok=True)
        _atomic_json_write(PAPER_TRADES_FILE, state)


# ──────────────────────────────────────────────────────────────────────
#  FULL NSE STOCK UNIVERSE for AI Stock Discovery
# ──────────────────────────────────────────────────────────────────────
from config import DEFAULT_UNIVERSE as _DEFAULT_UNIVERSE

NSE_ALL_STOCKS = sorted(list(set(_DEFAULT_UNIVERSE + [
    # Nifty 50 & popular stocks
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "BHARTIARTL.NS", "SBIN.NS", "LICI.NS", "ITC.NS", "HINDUNILVR.NS",
    "LT.NS", "BAJFINANCE.NS", "HCLTECH.NS", "MARUTI.NS", "TATAMOTORS.NS",
    "SUNPHARMA.NS", "KOTAKBANK.NS", "TITAN.NS", "AXISBANK.NS", "WIPRO.NS",
    "SWIGGY.NS", "HINDCOPPER.NS",
    # Nifty Next 50
    "ADANIENT.NS", "ADANIPORTS.NS", "ADANIPOWER.NS", "ADANIGREEN.NS",
    "AMBUJACEM.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "BAJAJ-AUTO.NS",
    "BAJAJFINSV.NS", "BANKBARODA.NS", "BEL.NS", "BPCL.NS",
    "BRITANNIA.NS", "CANBK.NS", "CIPLA.NS", "COALINDIA.NS",
    "COLPAL.NS", "DLF.NS", "DIVISLAB.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "GAIL.NS", "GRASIM.NS", "GODREJCP.NS",
    "HAVELLS.NS", "HEROMOTOCO.NS", "HINDALCO.NS", "HINDPETRO.NS",
    "INDUSINDBK.NS", "IOC.NS", "IRCTC.NS", "IRFC.NS",
    "JIOFIN.NS", "JSWSTEEL.NS", "JUBLFOOD.NS",
    # Midcap popular
    "LTIM.NS", "M&M.NS", "MARICO.NS", "MCDOWELL-N.NS",
    "MUTHOOTFIN.NS", "NAVINFLUOR.NS", "NESTLEIND.NS", "NHPC.NS",
    "NMDC.NS", "NTPC.NS", "ONGC.NS", "PAGEIND.NS",
    "PEL.NS", "PERSISTENT.NS", "PIDILITIND.NS", "PNB.NS",
    "POLYCAB.NS", "POWERGRID.NS", "PVR.NS",
    "RECLTD.NS", "SBICARD.NS", "SBILIFE.NS", "SHREECEM.NS",
    "SIEMENS.NS", "SRF.NS", "TATACONSUM.NS", "TATAPOWER.NS",
    "TATASTEEL.NS", "TECHM.NS", "TORNTPHARM.NS", "TRENT.NS",
    "ULTRACEMCO.NS", "UNIONBANK.NS", "UPL.NS", "VEDL.NS",
    "VOLTAS.NS", "ZOMATO.NS", "ZYDUSLIFE.NS",
    # Popular small/mid caps
    "AARTIIND.NS", "ABB.NS", "ABCAPITAL.NS", "ABFRL.NS",
    "ACC.NS", "ALKEM.NS", "APLAPOLLO.NS", "ASTRAL.NS",
    "ATUL.NS", "AUBANK.NS", "AUROPHARMA.NS", "BATAINDIA.NS",
    "BERGEPAINT.NS", "BIOCON.NS", "BOSCHLTD.NS", "CANFINHOME.NS",
    "CHAMBLFERT.NS", "CHOLAFIN.NS", "COFORGE.NS", "CONCOR.NS",
    "CROMPTON.NS", "CUB.NS", "CUMMINSIND.NS", "DABUR.NS",
    "DEEPAKNTR.NS", "DELTACORP.NS", "DEVYANI.NS", "DIXON.NS",
    "ESCORTS.NS", "EXIDEIND.NS", "FEDERALBNK.NS", "FORTIS.NS",
    "GLENMARK.NS", "GMRINFRA.NS", "GNFC.NS", "GRANULES.NS",
    "HAL.NS", "HDFCAMC.NS", "HDFCLIFE.NS", "HONAUT.NS",
    "IDFCFIRSTB.NS", "IEX.NS", "INDHOTEL.NS", "INDUSTOWER.NS",
    "IREDA.NS", "JKCEMENT.NS", "JSL.NS", "KALYANKJIL.NS",
    "KEI.NS", "LALPATHLAB.NS", "LAURUSLABS.NS", "LICHSGFIN.NS",
    "LTTS.NS", "LUPIN.NS", "MANAPPURAM.NS", "MAXHEALTH.NS",
    "MCX.NS", "METROPOLIS.NS", "MFSL.NS", "MGL.NS",
    "MOTHERSON.NS", "MPHASIS.NS", "MRF.NS", "NAUKRI.NS",
    "OBEROIRLTY.NS", "OFSS.NS", "PAYTM.NS", "PETRONET.NS",
    "PIIND.NS", "PRESTIGE.NS", "RBLBANK.NS", "SAIL.NS",
    "SJVN.NS", "SONACOMS.NS", "STARHEALTH.NS", "SUNTV.NS",
    "SUPREMEIND.NS", "SYNGENE.NS", "TATACOMM.NS", "TATAELXSI.NS",
    "TIINDIA.NS", "TORNTPOWER.NS", "TVSMOTOR.NS", "UBL.NS",
    "WHIRLPOOL.NS", "YESBANK.NS",
])))


DISCOVERY_FILE = TRADES_DIR / "discovery_cache.json"
APP_SETTINGS_FILE = TRADES_DIR / "app_settings.json"


def _load_app_settings() -> dict:
    """Load persistent app settings (survives page refresh)."""
    with _FILE_IO_LOCK:
        if APP_SETTINGS_FILE.exists():
            try:
                return json.loads(APP_SETTINGS_FILE.read_text())
            except Exception:
                pass
    return {}


def _save_app_settings(settings: dict) -> None:
    """Persist app settings to disk (atomic write)."""
    with _FILE_IO_LOCK:
        TRADES_DIR.mkdir(parents=True, exist_ok=True)
        existing = {}
        if APP_SETTINGS_FILE.exists():
            try:
                existing = json.loads(APP_SETTINGS_FILE.read_text())
            except Exception:
                pass
        existing.update(settings)
        _atomic_json_write(APP_SETTINGS_FILE, existing)

# ── Ticker → Company Name mapping (for smart search in watchlist) ────
from live_data import INDIAN_STOCKS as _INDIAN_STOCKS_MAP
_TICKER_TO_NAME: dict[str, str] = {}
for _cname, _cticker in _INDIAN_STOCKS_MAP.items():
    # Keep the *shortest* company name per ticker (e.g. "SBI" over "State Bank of India")
    if _cticker not in _TICKER_TO_NAME or len(_cname) < len(_TICKER_TO_NAME[_cticker]):
        _TICKER_TO_NAME[_cticker] = _cname


def _ticker_display(ticker: str) -> str:
    """Return 'Company Name — TICKER.NS' for searchable multiselect display."""
    name = _TICKER_TO_NAME.get(ticker)
    if name:
        return f"{name}  —  {ticker}"
    # Unknown ticker: just show ticker
    return ticker


def _display_to_ticker(display: str) -> str:
    """Extract raw ticker from display string like 'Reliance  —  RELIANCE.NS'."""
    if "  —  " in display:
        return display.rsplit("  —  ", 1)[-1].strip()
    return display.strip()


def _build_options(ticker_list: list[str], extra: list[str] | None = None) -> list[str]:
    """Build sorted display-option list for a multiselect from raw tickers."""
    all_tickers = sorted(set(ticker_list + (extra or [])))
    return sorted([_ticker_display(t) for t in all_tickers])


def _tickers_to_displays(tickers: list[str]) -> list[str]:
    """Convert a list of raw tickers to display strings (for multiselect defaults)."""
    return [_ticker_display(t) for t in tickers]


def _displays_to_tickers(displays: list[str]) -> list[str]:
    """Convert display strings back to raw tickers."""
    return [_display_to_ticker(d) for d in displays]


# ── Top 30 popular NSE stocks for quick scan (Nifty 50 leaders) ──────
QUICK_SCAN_STOCKS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "BHARTIARTL.NS", "SBIN.NS", "ITC.NS", "HINDUNILVR.NS", "LT.NS",
    "BAJFINANCE.NS", "HCLTECH.NS", "MARUTI.NS", "TATAMOTORS.NS",
    "SUNPHARMA.NS", "KOTAKBANK.NS", "TITAN.NS", "AXISBANK.NS",
    "WIPRO.NS", "TATASTEEL.NS", "NTPC.NS", "POWERGRID.NS",
    "ADANIENT.NS", "JSWSTEEL.NS", "TATAPOWER.NS", "ZOMATO.NS",
    "HAL.NS", "BEL.NS", "IRFC.NS", "COALINDIA.NS",
]

# ── Dynamic Sector → Stocks mapping (fetched live from yfinance) ─────
# Maps yfinance sector names to NIFTY sector index names for matching
_YF_SECTOR_TO_NIFTY = {
    "Technology":           "NIFTY IT",
    "Financial Services":   "NIFTY Bank",
    "Healthcare":           "NIFTY Pharma",
    "Consumer Cyclical":    "NIFTY Auto",
    "Consumer Defensive":   "NIFTY FMCG",
    "Basic Materials":      "NIFTY Metal",
    "Energy":               "NIFTY Energy",
    "Real Estate":          "NIFTY Realty",
    "Industrials":          "NIFTY Infra",
    "Communication Services": "NIFTY Media",
    "Utilities":            "NIFTY Energy",
}

# Day-level cache for the sector map (avoids re-fetching 170+ stocks repeatedly)
_SECTOR_MAP_CACHE: dict = {}   # {"date": "2026-03-16", "map": {"NIFTY IT": [...], ...}}


def _build_live_sector_map(progress_bar=None) -> dict[str, list[str]]:
    """
    Fetch sector info for all NSE stocks in real-time from yfinance.
    Returns {nifty_sector_name: [ticker1, ticker2, ...]}
    Cached per day so it only fetches once.
    """
    import yfinance as yf

    today = _now_ist().strftime("%Y-%m-%d")
    if _SECTOR_MAP_CACHE.get("date") == today and _SECTOR_MAP_CACHE.get("map"):
        return _SECTOR_MAP_CACHE["map"]

    # Also check disk cache
    cache_file = TRADES_DIR / "sector_map_cache.json"
    if cache_file.exists():
        try:
            disk_cache = json.loads(cache_file.read_text())
            if disk_cache.get("date") == today and disk_cache.get("map"):
                _SECTOR_MAP_CACHE["date"] = today
                _SECTOR_MAP_CACHE["map"] = disk_cache["map"]
                return disk_cache["map"]
        except Exception:
            pass

    sector_map: dict[str, list[str]] = {}
    total = len(NSE_ALL_STOCKS)

    for i, ticker in enumerate(NSE_ALL_STOCKS):
        if progress_bar and i % 10 == 0:
            progress_bar.progress(
                min(0.02 + (i / total) * 0.15, 0.17),
                text=f"Fetching sector info: {ticker} ({i+1}/{total})..."
            )
        try:
            t = yf.Ticker(ticker)
            info = t.info or {}
            yf_sector = info.get("sector", "")
            if not yf_sector:
                continue
            # Map to NIFTY sector name
            nifty_sector = _YF_SECTOR_TO_NIFTY.get(yf_sector, yf_sector)
            sector_map.setdefault(nifty_sector, []).append(ticker)
        except Exception:
            continue

    # Save to caches
    _SECTOR_MAP_CACHE["date"] = today
    _SECTOR_MAP_CACHE["map"] = sector_map
    try:
        TRADES_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"date": today, "map": sector_map}, indent=2))
    except Exception:
        pass

    return sector_map


# ── Market Regime Filter ─────────────────────────────────────────────
def _get_market_regime() -> dict:
    """
    Assess overall market regime using NIFTY50 and India VIX.
    Returns:
        {
            "regime": "trending_up" | "trending_down" | "ranging" | "volatile",
            "nifty_trend": float (5-day return %),
            "vix_level": float,
            "trade_bias": "long" | "short" | "neutral" | "avoid",
            "confidence_boost": float (0.8 - 1.3 multiplier for signals)
        }
    """
    import yfinance as yf

    result = {"regime": "unknown", "nifty_trend": 0, "vix_level": 15,
              "trade_bias": "neutral", "confidence_boost": 1.0}
    try:
        # Fetch NIFTY50 and VIX
        nifty = yf.Ticker("^NSEI").history(period="30d")
        vix_df = yf.Ticker("^INDIAVIX").history(period="10d")

        if nifty.empty or len(nifty) < 10:
            return result

        nifty_close = nifty["Close"]
        ret_5d = float((nifty_close.iloc[-1] / nifty_close.iloc[-5] - 1) * 100) if len(nifty_close) >= 5 else 0
        ret_20d = float((nifty_close.iloc[-1] / nifty_close.iloc[max(0, len(nifty_close)-20)] - 1) * 100)

        # VIX level
        vix = float(vix_df["Close"].iloc[-1]) if not vix_df.empty else 15.0

        # ADX approximation for trend strength
        h, l, c = nifty["High"], nifty["Low"], nifty["Close"]
        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        up_move = h - h.shift(1)
        down_move = l.shift(1) - l
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        plus_di = pd.Series(plus_dm, index=nifty.index).rolling(14).mean() / (atr + 1e-10) * 100
        minus_di = pd.Series(minus_dm, index=nifty.index).rolling(14).mean() / (atr + 1e-10) * 100
        dx = (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10) * 100
        adx = float(dx.rolling(14).mean().iloc[-1])

        result["nifty_trend"] = round(ret_5d, 2)
        result["vix_level"] = round(vix, 1)

        # Classify regime
        if vix > 25:
            result["regime"] = "volatile"
            result["trade_bias"] = "avoid"
            result["confidence_boost"] = 0.7  # reduce confidence in volatile markets
        elif adx > 25 and ret_5d > 0.5:
            result["regime"] = "trending_up"
            result["trade_bias"] = "long"
            result["confidence_boost"] = 1.2  # boost long signals in uptrend
        elif adx > 25 and ret_5d < -0.5:
            result["regime"] = "trending_down"
            result["trade_bias"] = "short"
            result["confidence_boost"] = 0.8  # reduce long signals in downtrend
        else:
            result["regime"] = "ranging"
            result["trade_bias"] = "neutral"
            result["confidence_boost"] = 0.9  # slight reduction in ranging markets

    except Exception:
        pass

    return result


def _get_best_sector_stocks(top_n_sectors: int = 3, progress_bar=None) -> tuple[list[str], list[str], dict]:
    """
    Fast discovery pipeline:
      1. Batch-download live prices for ALL 100+ NSE stocks in ONE yfinance call (~5-10s)
      2. Find today's top movers (biggest % change — real money is where volatility is)
      3. Also check sector ETFs to know which sectors are hot
      4. Return (prioritised_stocks, top_sector_names)
    This replaces the old slow per-stock info call that took 5-10 minutes.
    """
    # ── Step 1: Fast batch scan of entire universe (~5-10 seconds) ─────
    if progress_bar:
        progress_bar.progress(0.02, text="⚡ Scanning all 100+ NSE stocks for today's biggest movers...")

    movers = _get_cached_movers(top_n=50)
    top_gainers = movers.get("top_gainers", [])
    top_volume = movers.get("top_volume", [])
    all_movers = movers.get("all_movers", [])
    total_scanned = movers.get("total_scanned", 0)

    if progress_bar:
        progress_bar.progress(0.10, text=f"Scanned {total_scanned} stocks — picking best movers...")

    # ── Step 2: Also get sector performance ────────────────────────────
    top_sectors = []
    try:
        sector_df = fetch_sector_performance()
        if not sector_df.empty and not (sector_df["change_pct"] == 0).all():
            sector_df = sector_df.sort_values("change_pct", ascending=False)
            top_sectors = sector_df.head(top_n_sectors)["sector"].tolist()
    except Exception:
        pass

    top_losers = movers.get("top_losers", [])

    if not all_movers:
        # Batch download failed — fall back to static list
        return NSE_ALL_STOCKS, top_sectors, movers

    # ── Step 3: Build prioritised list ─────────────────────────────────
    # Priority order:
    #   1. Top gainers today (momentum — stocks moving UP now)
    #   2. Top losers today (reversal/bounce candidates for swing)
    #   3. Top volume stocks (liquidity — easiest to trade)
    #   4. Remaining movers by absolute change (volatility = opportunity)
    seen = set()
    prioritised = []

    # First: top gainers (momentum BUY signals)
    for m in top_gainers[:20]:
        t = m["ticker"]
        if t not in seen:
            seen.add(t)
            prioritised.append(t)

    # Second: top losers (oversold bounce / reversal plays)
    for m in top_losers[:15]:
        t = m["ticker"]
        if t not in seen:
            seen.add(t)
            prioritised.append(t)

    # Third: top volume (liquid = safer to trade)
    for m in top_volume[:15]:
        t = m["ticker"]
        if t not in seen:
            seen.add(t)
            prioritised.append(t)

    # Fourth: fill up with biggest absolute movers
    for m in all_movers:
        t = m["ticker"]
        if t not in seen:
            seen.add(t)
            prioritised.append(t)
        if len(prioritised) >= 80:
            break

    # Pad with remaining NSE stocks (in case batch download missed some)
    for t in NSE_ALL_STOCKS:
        if t not in seen:
            prioritised.append(t)

    if progress_bar:
        cats = []
        if top_gainers: cats.append(f"{len(top_gainers)} gainers")
        if top_losers:  cats.append(f"{len(top_losers)} losers")
        if top_volume:  cats.append(f"{len(top_volume)} high-vol")
        cat_str = ", ".join(cats)
        sec_str = f" | Sectors: {', '.join(top_sectors)}" if top_sectors else ""
        progress_bar.progress(0.15, text=f"Found {cat_str}{sec_str}")

    return prioritised, top_sectors, movers


def _auto_discover_and_populate(progress_bar=None) -> dict:
    """
    Smart discovery flow:
      1. Check which sectors are performing best today
      2. Pick stocks from those sectors first
      3. If sector data unavailable, fall back to scanning all top stocks
      4. Populate both Swing and Intraday watchlists automatically
    Returns a summary dict with results.
    """
    summary = {"swing_added": [], "intra_added": [], "errors": [],
               "top_sectors": [], "strategy": ""}

    # ── 0. Sector-first stock selection ──────────────────────────
    scan_stocks, top_sectors, movers_data = _get_best_sector_stocks(
        top_n_sectors=3, progress_bar=progress_bar,
    )
    if top_sectors:
        summary["top_sectors"] = top_sectors
        summary["strategy"] = f"Sector-focused: {', '.join(top_sectors)}"
    else:
        summary["strategy"] = "Full market scan (sector data unavailable)"

    # ── 1. Discover swing picks ──────────────────────────────────
    try:
        swing_picks = _discover_top_stocks(
            scan_stocks, top_n=10, mode="swing",
            progress_bar=progress_bar,
            movers_data=movers_data,
        )
        swing_buy_tickers = [p["ticker"] for p in swing_picks
                             if p.get("signal") in ("BUY", "WEAK BUY") and p.get("score", 0) > 0]
        if swing_buy_tickers:
            state = _load_paper_state()
            _add_to_swing_watchlist(state, swing_buy_tickers)
            # Also enable auto-trade
            state["auto_enabled"] = True
            _save_paper_state(state)
            summary["swing_added"] = swing_buy_tickers
        summary["swing_picks"] = swing_picks
    except Exception as e:
        summary["errors"].append(f"Swing scan: {e}")

    # ── 2. Discover intraday picks (only during market hours) ────
    is_open, _, _ = _is_market_open()
    if is_open:
        try:
            intra_picks = _discover_top_stocks(
                scan_stocks, top_n=10, mode="intraday",
                progress_bar=progress_bar,
                movers_data=movers_data,
            )
            intra_buy_tickers = [p["ticker"] for p in intra_picks
                                 if p.get("signal") == "BUY" and p.get("score", 0) > 0]
            if intra_buy_tickers:
                _add_to_intraday_watchlist(intra_buy_tickers)
                # Also enable intraday auto-trade
                istate = _load_intraday_state()
                istate["auto_enabled"] = True
                _save_intraday_state(istate)
                summary["intra_added"] = intra_buy_tickers
            summary["intra_picks"] = intra_picks
        except Exception as e:
            summary["errors"].append(f"Intraday scan: {e}")
    else:
        summary["intra_skipped"] = "Market closed"

    # ── 3. Save discovery cache for display ──────────────────────
    try:
        cache = {
            "timestamp": _now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            "strategy": summary["strategy"],
            "top_sectors": summary["top_sectors"],
            "swing_picks": summary.get("swing_picks", []),
            "intra_picks": summary.get("intra_picks", []),
            "swing_added": summary["swing_added"],
            "intra_added": summary["intra_added"],
        }
        TRADES_DIR.mkdir(parents=True, exist_ok=True)
        DISCOVERY_FILE.write_text(json.dumps(cache, indent=2, default=str))
    except Exception:
        pass

    return summary


def _load_discovery_cache() -> dict:
    """Load the last discovery results from disk."""
    if DISCOVERY_FILE.exists():
        try:
            return json.loads(DISCOVERY_FILE.read_text())
        except Exception:
            pass
    return {}


def _discover_top_stocks(universe: list, top_n: int = 10,
                         mode: str = "swing",
                         progress_bar=None,
                         movers_data: dict | None = None) -> list:
    """
    Scan a universe of stocks and return the top_n best opportunities.
    Ranks by a composite score.  Uses a progress bar for UI feedback.

    Swing mode:
      - Fetches ALL 4 categories: top gainers, top losers, top volume,
        and all stocks sorted by absolute movement.
      - Auto-trains ML models on-the-fly for stocks that don't have models.
      - Scores each stock based on ML signal + category context.
    """
    results = []
    total = len(universe)
    # Limit: don't scan more than 80 stocks (pre-sorted by movers)
    scan_limit = min(total, 80)
    # For swing: auto-train aggressively across all categories
    MAX_AUTO_TRAIN = 25

    if mode == "swing":
        # ── Batch pre-fetch OHLCV for all scan tickers in ONE HTTP call ──
        # This eliminates 80 individual yf.Ticker.history() calls.
        if progress_bar is not None:
            progress_bar.progress(0.01, text="⚡ Batch-downloading price history for all stocks (1 call)...")
        try:
            from pipeline.data_ingestion import DataIngestion
            DataIngestion.prefetch_batch(universe[:scan_limit], lookback_days=500)
        except Exception:
            pass

        auto_trained = 0

        # ── Market regime filter ──────────────────────────────────
        _regime = _get_market_regime()
        _regime_boost = _regime.get("confidence_boost", 1.0)
        _trade_bias = _regime.get("trade_bias", "neutral")

        # ── Build category lookup from movers_data ────────────────
        _mdata = movers_data or {}
        _gainer_set = {m["ticker"] for m in _mdata.get("top_gainers", [])}
        _loser_set  = {m["ticker"] for m in _mdata.get("top_losers", [])}
        _vol_set    = {m["ticker"] for m in _mdata.get("top_volume", [])}
        # Quick lookup: ticker → {change_pct, volume}
        _mover_map: dict = {}
        for m in _mdata.get("all_movers", []):
            _mover_map[m["ticker"]] = {
                "change_pct": m.get("change_pct", 0),
                "volume": m.get("volume", 0),
            }

        def _category_of(ticker: str) -> str:
            """Return which screener bucket this stock falls in."""
            cats = []
            if ticker in _gainer_set: cats.append("gainer")
            if ticker in _loser_set:  cats.append("loser")
            if ticker in _vol_set:    cats.append("volume")
            return ",".join(cats) if cats else "mover"

        def _scan_one_swing(t, allow_train=False):
            nonlocal auto_trained
            try:
                sig = load_pipeline_signal(t)
                if "error" in sig:
                    # Model doesn't exist — auto-train if allowed and within budget
                    if allow_train and auto_trained < MAX_AUTO_TRAIN:
                        trained = _auto_train_stock(t)
                        if trained:
                            auto_trained += 1
                            # Clear cache so fresh model is used
                            try:
                                load_pipeline_signal.clear()
                            except Exception:
                                pass
                            sig = load_pipeline_signal(t)
                            if "error" in sig:
                                return None
                        else:
                            return None
                    else:
                        return None
                prob = sig.get("probability", 0.5)
                direction = sig.get("direction", "HOLD")
                confidence = sig.get("confidence", "low")
                q = load_live_quote(t)
                price = q.get("price") or q.get("close") or 0
                change_pct = q.get("change_pct", 0) or 0
                if price <= 0:
                    return None

                # Screener metadata for this stock
                mv = _mover_map.get(t, {})
                screener_chg = mv.get("change_pct", change_pct)
                category = _category_of(t)

                conf_w = {"high": 1.5, "medium": 1.0, "low": 0.6}.get(confidence, 0.6)
                fb_adj = _get_ticker_score_adjustment(t)

                # ── Multi-signal confirmation scoring ──────────────
                # Gather confirming signals beyond ML probability:
                # 1. ML probability (primary signal)
                # 2. Model agreement (how many sub-models agree)
                # 3. Number of confirming technical signals from model output
                agreement = sig.get("agreement", 0)
                total_models = sig.get("total_models", 5)
                agree_ratio = agreement / max(total_models, 1)

                confirmation_score = 0  # 0-100 composite signal
                confirmation_score += min(prob * 100, 60)  # ML prob: up to 60 pts
                confirmation_score += agree_ratio * 20       # Agreement: up to 20 pts
                confirmation_score += conf_w / 1.5 * 10      # Confidence: up to 10 pts
                confirmation_score += min(abs(screener_chg), 5) * 2  # Momentum: up to 10 pts

                # Lower thresholds with multi-signal confirmation:
                # Old: prob >= 0.58 required. New: prob >= 0.54 if confirmed
                min_prob = 0.54  # lowered from 0.58 — calibrated models are more realistic
                if direction == "UP" and prob >= min_prob:
                    edge = prob - 0.50
                    # Category bonus: gainers get momentum boost,
                    # losers with UP signal = reversal (big edge),
                    # volume stocks = liquid & safe to trade
                    cat_bonus = 1.0
                    if "gainer" in category:
                        cat_bonus = 1.2   # momentum continuation
                    if "loser" in category:
                        cat_bonus = 1.4   # reversal play (ML says UP but market says DOWN = contrarian edge)
                    if "volume" in category:
                        cat_bonus *= 1.1  # liquidity premium
                    # Factor in confirmation score + market regime
                    confirm_mult = max(0.5, confirmation_score / 50.0)  # normalize around 50
                    regime_mult = _regime_boost  # market regime confidence multiplier
                    score = edge * conf_w * cat_bonus * confirm_mult * regime_mult * (1 + abs(screener_chg) / 10) * fb_adj
                else:
                    score = 0

                # BUY signal with calibrated thresholds + confirmation
                # Require: prob >= 0.57 AND confirmation_score >= 45 for BUY
                # Or: prob >= 0.62 with any confidence for BUY
                # In "avoid" regime (VIX > 25), block new BUY signals
                if _trade_bias == "avoid":
                    sig_label = "HOLD"
                elif (prob >= 0.57 and confirmation_score >= 45 and confidence in ("high", "medium")) or \
                   (prob >= 0.62 and confidence in ("high", "medium")):
                    sig_label = "BUY"
                elif prob >= 0.54 and direction == "UP":
                    sig_label = "WEAK BUY"
                else:
                    sig_label = "HOLD"
                return {
                    "ticker": t,
                    "price": round(price, 2),
                    "change_pct": round(change_pct, 2),
                    "screener_change": round(screener_chg, 2),
                    "category": category,
                    "probability": round(prob, 4),
                    "direction": direction,
                    "confidence": confidence,
                    "risk_reward": round((prob / max(1 - prob, 0.01)), 2),
                    "fb_adjustment": fb_adj,
                    "score": round(score, 4),
                    "signal": sig_label,
                    "confirmation_score": round(confirmation_score, 1),
                    "agreement": agreement,
                }
            except Exception:
                return None

        # ── Phase 1: Auto-train models for top movers that lack them ──
        # Prioritise training across all categories so ML covers the full
        # opportunity set (gainers, losers/reversals, high-volume).
        _train_candidates = []
        for cat_key, cat_limit in [("top_gainers", 10), ("top_losers", 8),
                                    ("top_volume", 7)]:
            for m in _mdata.get(cat_key, [])[:cat_limit]:
                t = m["ticker"]
                if t not in [c[0] for c in _train_candidates]:
                    _train_candidates.append((t, cat_key))

        if _train_candidates and progress_bar is not None:
            progress_bar.progress(0.12,
                text=f"Pre-training ML models for {min(len(_train_candidates), MAX_AUTO_TRAIN)} "
                     f"top movers across gainers/losers/volume...")

        # ── Phase 1: Parallel training for models that don't exist ──
        _needs_training = []
        for t, _cat in _train_candidates[:MAX_AUTO_TRAIN]:
            sig = load_pipeline_signal(t)
            if "error" in sig:
                _needs_training.append(t)

        if _needs_training:
            if progress_bar is not None:
                progress_bar.progress(0.13,
                    text=f"Training {len(_needs_training)} missing models in parallel...")
            with ThreadPoolExecutor(max_workers=4) as _train_ex:
                _train_futures = {_train_ex.submit(_auto_train_stock, t): t
                                  for t in _needs_training}
                for _f in as_completed(_train_futures):
                    if _f.result():
                        auto_trained += 1
            # Clear signal cache so fresh models are used
            try:
                load_pipeline_signal.clear()
            except Exception:
                pass

        # ── Phase 2: Scan all stocks in parallel ──────────────────
        # Training was handled in Phase 1; disable it here to allow
        # full parallelism without threading/counter conflicts.
        if progress_bar is not None:
            progress_bar.progress(0.20,
                text=f"⚡ AI scanning {scan_limit} stocks in parallel...")
        _parallel_results = [None] * scan_limit
        _done_count = [0]  # mutable for closure
        with ThreadPoolExecutor(max_workers=8) as executor:
            future_to_idx = {
                executor.submit(_scan_one_swing, universe[i], False): i
                for i in range(scan_limit)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    _parallel_results[idx] = future.result()
                except Exception:
                    pass
                _done_count[0] += 1
                if progress_bar is not None and _done_count[0] % 5 == 0:
                    progress_bar.progress(
                        0.20 + _done_count[0] / scan_limit * 0.75,
                        text=f"AI scanning stocks ({_done_count[0]}/{scan_limit})...")
        results.extend(r for r in _parallel_results if r is not None)

    elif mode == "intraday":
        def _scan_one_intra(t):
            try:
                pred = load_5min_prediction(t)
                if "error" in pred:
                    return None
                price = pred.get("current_price", 0)
                pred_price = pred.get("predicted_price", 0)
                change_pct = pred.get("change_pct", 0)
                direction = pred.get("direction", "FLAT")
                dir_acc = pred.get("direction_accuracy_pct", 0)
                if price <= 0:
                    return None
                # Apply feedback learning adjustment
                fb_adj = _get_ticker_score_adjustment(t)
                dir_prob = pred.get("direction_probability", 0.5)
                # Confirmation: use direction probability + accuracy + change
                intra_confirms = 0
                if dir_prob > 0.55: intra_confirms += 1
                if dir_acc >= 52: intra_confirms += 1
                if abs(change_pct) > 0.08: intra_confirms += 1
                if fb_adj >= 0.8: intra_confirms += 1

                if direction == "UP" and change_pct > 0.08 and dir_acc >= 52 and intra_confirms >= 2:
                    # Score: accuracy × predicted move × feedback × dir_prob
                    score = dir_acc * abs(change_pct) * fb_adj * dir_prob
                else:
                    score = 0
                return {
                    "ticker": t,
                    "price": round(price, 2),
                    "predicted_price": round(pred_price, 2),
                    "change_pct": round(change_pct, 4),
                    "direction": direction,
                    "dir_accuracy": round(dir_acc, 1),
                    "fb_adjustment": fb_adj,
                    "score": round(score, 4),
                    "signal": "BUY" if direction == "UP" and change_pct > 0.08 and dir_acc >= 52 and fb_adj >= 0.5 and intra_confirms >= 2 else "WAIT",
                }
            except Exception:
                return None

        # Intraday scans top movers only (5-min prediction is compute-intensive)
        intra_limit = min(total, 30)
        for i, t in enumerate(universe[:intra_limit]):
            if progress_bar is not None:
                progress_bar.progress(0.15 + (i + 1) / intra_limit * 0.80,
                    text=f"AI predicting {t} ({i+1}/{intra_limit})...")
            r = _scan_one_intra(t)
            if r is not None:
                results.append(r)

    if progress_bar is not None:
        progress_bar.progress(1.0, text="Scan complete!")

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_n]


def _check_win_rate_safe(closed_trades: list, min_trades: int = 5, min_wr: float = 50.0) -> tuple:
    """
    Check if recent win rate is above safety threshold.
    Also checks profit factor (total wins / total losses > 1.0).
    Returns (is_safe, win_rate, n_trades).
    If < min_trades, always safe (not enough data).
    """
    recent = closed_trades[-20:]  # last 20 trades
    n = len(recent)
    if n < min_trades:
        return True, 0.0, n
    wins = sum(1 for t in recent if t.get("result") == "WIN" or t.get("pnl", 0) > 0)
    wr = wins / n * 100
    # Also check profit factor: are total winnings > total losses?
    total_wins = sum(t.get("pnl", 0) for t in recent if t.get("pnl", 0) > 0)
    total_losses = abs(sum(t.get("pnl", 0) for t in recent if t.get("pnl", 0) < 0))
    profit_factor = total_wins / max(total_losses, 1.0)
    is_safe = wr >= min_wr and profit_factor >= 0.8
    return is_safe, wr, n


# ──────────────────────────────────────────────────────────────────────
#  AUTO-TRADE ENGINE — runs automatically via st.fragment(run_every=…)
# ──────────────────────────────────────────────────────────────────────

AUTO_SCAN_INTERVAL_SEC = 300  # 5 minutes between scans
AUTO_SCAN_INTERVAL_TD = timedelta(seconds=AUTO_SCAN_INTERVAL_SEC)  # for st.fragment

def _auto_log_entry(state: dict, action: str, detail: str) -> None:
    """Append an entry to the auto-trade activity log."""
    state.setdefault("auto_log", [])
    state["auto_log"].append({
        "ts": _now_ist().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "detail": detail,
    })
    # keep last 200 entries
    if len(state["auto_log"]) > 200:
        state["auto_log"] = state["auto_log"][-200:]


def _swing_check_trailing_stops(state: dict, trail_pct: float = 3.0) -> list:
    """
    Check all swing positions for trailing stop exit.
    Uses ATR-based trailing stop adaptive to each stock's volatility.
    Also checks: dynamic take-profit, hard stop -3%, max hold period.
    Returns list of messages.
    """
    msgs = []
    tickers_to_sell = []
    for ticker, pos in list(state["positions"].items()):
        q = load_live_quote(ticker)
        curr_price = q.get("price") or q.get("close") or pos["avg_price"]

        # Skip if quote failed (don't act on stale entry price)
        if curr_price == pos["avg_price"] and not q.get("price") and not q.get("close"):
            continue

        # Update peak
        peak = pos.get("peak_price", pos["avg_price"])
        if curr_price > peak:
            pos["peak_price"] = round(curr_price, 2)
            peak = curr_price

        # ATR-based trailing stop: use cached ATR from position, or compute once
        atr_pct = pos.get("daily_atr_pct")
        if atr_pct is None:
            try:
                import yfinance as yf
                hist = yf.Ticker(ticker).history(period="20d")
                if hist is not None and len(hist) >= 5:
                    h, l, c = hist["High"], hist["Low"], hist["Close"]
                    prev_c = c.shift(1)
                    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
                    atr = tr.rolling(14).mean().iloc[-1]
                    atr_pct = round((atr / curr_price) * 100, 4) if curr_price > 0 else 2.0
                else:
                    atr_pct = 2.0
            except Exception:
                atr_pct = 2.0
            # Cache in position dict so we don't re-fetch every 5 min
            pos["daily_atr_pct"] = atr_pct

        # Trail = 2.5× daily ATR%, minimum 3% (wider for multi-day holds)
        dynamic_trail = max(trail_pct, round(2.5 * atr_pct, 2))

        # Dynamic take-profit = 3× daily ATR × accuracy factor, minimum 5%
        fb_adj = _get_ticker_score_adjustment(ticker)
        tp_mult = max(0.8, min(1.3, fb_adj))
        dynamic_tp = max(5.0, round(3.0 * atr_pct * tp_mult, 2))

        # Store dynamic levels in position for UI display
        pos["dynamic_trail_pct"] = dynamic_trail
        pos["dynamic_tp_pct"] = dynamic_tp

        # Check conditions
        trail_drop = (peak - curr_price) / peak * 100 if peak > 0 else 0
        gross_pnl_pct = (curr_price - pos["avg_price"]) / pos["avg_price"] * 100

        # 1. Take profit — proactively lock in gains
        if gross_pnl_pct >= dynamic_tp:
            tickers_to_sell.append((ticker, curr_price,
                f"Auto-sold (hit AI take-profit {gross_pnl_pct:+.1f}% ≥ target {dynamic_tp:.1f}%)"))
        # 2. Trailing stop — protect profits
        elif trail_drop >= dynamic_trail and gross_pnl_pct > 0:
            tickers_to_sell.append((ticker, curr_price,
                f"Auto-sold (price dropped {trail_drop:.1f}% from peak ₹{peak:,.2f}, trail={dynamic_trail:.1f}%)"))
        # 3. Hard stop loss at 1.5× ATR (adaptive, not fixed %)
        elif gross_pnl_pct <= -max(3.0, round(1.5 * atr_pct, 2)):
            hard_stop_pct = max(3.0, round(1.5 * atr_pct, 2))
            tickers_to_sell.append((ticker, curr_price,
                f"Auto-sold (hit -{hard_stop_pct:.1f}% hard stop [1.5×ATR], P&L: {gross_pnl_pct:+.1f}%)"))
        # 4. Max hold period — don't tie up capital forever
        else:
            entry_date_str = pos.get("date", "")
            if entry_date_str:
                try:
                    entry_dt = datetime.strptime(entry_date_str.split(" ")[0], "%Y-%m-%d")
                    days_held = (_now_ist().replace(tzinfo=None) - entry_dt).days
                    if days_held >= MAX_SWING_HOLD_DAYS:
                        tickers_to_sell.append((ticker, curr_price,
                            f"Auto-sold (held {days_held} days ≥ max {MAX_SWING_HOLD_DAYS} days, P&L: {gross_pnl_pct:+.1f}%)"))
                except Exception:
                    pass

    for ticker, price, reason in tickers_to_sell:
        msg = _paper_execute_sell(state, ticker, price, reason)
        msgs.append(msg)
    return msgs


def _auto_swing_cycle(alloc_pct: float | None = None) -> list:
    """
    Run one full auto-trade cycle for swing trading.
    Uses cycle-level lock to prevent TOCTOU race with UI thread.
    """
    if not _SWING_CYCLE_LOCK.acquire(blocking=False):
        return []  # another cycle already running
    try:
        return _auto_swing_cycle_inner(alloc_pct)
    finally:
        _SWING_CYCLE_LOCK.release()


def _auto_swing_cycle_inner(alloc_pct: float | None = None) -> list:
    """
    Inner swing cycle (called under lock):
      1. Load state from disk
      2. Check market hours
      3. Check trailing stops on existing positions
      4. Scan watchlist for new signals
      5. Execute BUY/SELL
      6. Log everything
    Returns list of action messages.
    """
    is_open, _, _ = _is_market_open()
    if not is_open:
        return []

    state = _load_paper_state()
    if not state.get("auto_enabled"):
        return []

    import logging as _log
    _cyc = _log.getLogger("auto-trade-bg")
    n_pos = len(state.get("positions", {}))
    _cyc.info(f"Swing cycle: {n_pos} positions, cash=₹{state['cash']:,.0f}, "
              f"max={MAX_SWING_POSITIONS}, watchlist={len(state.get('watchlist',[]))}")

    # Use alloc from state (persisted from UI), fallback to param, then default 10%
    if alloc_pct is None:
        alloc_pct = state.get("alloc_pct", 0.10)

    # Win rate safety
    is_safe, wr, n = _check_win_rate_safe(state["closed_trades"])
    if not is_safe:
        _auto_log_entry(state, "PAUSED",
                        f"Win rate {wr:.0f}% or profit factor below safety threshold ({n} trades)")
        _save_paper_state(state)
        return [f"⛔ Auto-trade paused: win rate {wr:.0f}%"]

    # Pro-trader: portfolio drawdown check (high-water mark based)
    portfolio_value = state["cash"]
    for _, pos in state["positions"].items():
        try:
            q = load_live_quote(_)
            portfolio_value += pos["shares"] * (q.get("price") or pos["avg_price"])
        except Exception:
            portfolio_value += pos["shares"] * pos["avg_price"]
    # Track peak portfolio value (high-water mark) — survives across scans
    peak_val = state.get("peak_portfolio_value", state.get("capital", 1000000))
    if portfolio_value > peak_val:
        state["peak_portfolio_value"] = portfolio_value
        peak_val = portfolio_value
    drawdown_pct = (peak_val - portfolio_value) / peak_val * 100 if peak_val > 0 else 0
    if drawdown_pct >= MAX_DRAWDOWN_PCT:
        _auto_log_entry(state, "HALTED",
                        f"Portfolio drawdown {drawdown_pct:.1f}% exceeds {MAX_DRAWDOWN_PCT}% limit")
        _save_paper_state(state)
        return [f"🛑 Trading HALTED: portfolio drawdown {drawdown_pct:.1f}%"]

    msgs = []

    # ── Trailing stop check ──────────────────────────────────────
    trail_msgs = _swing_check_trailing_stops(state, trail_pct=3.0)
    for m in trail_msgs:
        _auto_log_entry(state, "SELL", m)
        msgs.append(m)

    # ── Scan watchlist (auto-discover if empty) ──────────────────
    watchlist = state.get("watchlist", [])
    if not watchlist:
        # Watchlist empty — trigger auto-discovery in background
        try:
            _background_auto_discover()
            state = _load_paper_state()  # reload after discovery
            watchlist = state.get("watchlist", [])
        except Exception:
            pass
    if not watchlist:
        return msgs

    try:
        scan_results = _run_paper_scan(watchlist, state)
    except Exception as e:
        _auto_log_entry(state, "ERROR", f"Scan failed: {e}")
        _save_paper_state(state)
        return msgs

    # Pro-trader: track sector concentration to avoid overexposure
    def _get_sector_counts() -> dict:
        """Count positions per sector for diversification."""
        counts = {}
        sector_map = _build_live_sector_map() or {}
        # Invert: ticker → sector
        ticker_to_sector = {}
        for sector, tickers in sector_map.items():
            for t in tickers:
                ticker_to_sector[t] = sector
        for t in state["positions"]:
            s = ticker_to_sector.get(t, "Unknown")
            counts[s] = counts.get(s, 0) + 1
        return counts, ticker_to_sector

    sector_counts, ticker_to_sector = _get_sector_counts()
    MAX_PER_SECTOR = 2

    for row in scan_results:
        ticker = row["ticker"]
        sig = row["signal"]
        px = row["price"]
        if sig == "BUY" and ticker not in state["positions"]:
            # Hard position limit check (redundant safety — _paper_execute_buy also checks)
            if len(state["positions"]) >= MAX_SWING_POSITIONS:
                _auto_log_entry(state, "SKIP",
                    f"Max {MAX_SWING_POSITIONS} positions — skipping {ticker}")
                break  # no point checking more
            # Sector diversification check
            ticker_sector = ticker_to_sector.get(ticker, "Unknown")
            if sector_counts.get(ticker_sector, 0) >= MAX_PER_SECTOR:
                _auto_log_entry(state, "SKIP",
                    f"Skipping {ticker} — already {MAX_PER_SECTOR} positions in {ticker_sector}")
                continue
            msg = _paper_execute_buy(state, ticker, px, alloc_pct)
            if msg.startswith("BOUGHT"):
                sector_counts[ticker_sector] = sector_counts.get(ticker_sector, 0) + 1
            _auto_log_entry(state, "BUY", msg)
            msgs.append(msg)
        elif sig == "SELL" and ticker in state["positions"]:
            msg = _paper_execute_sell(state, ticker, px, "SIGNAL")
            _auto_log_entry(state, "SELL", msg)
            msgs.append(msg)

    state["last_auto_scan"] = _now_ist().strftime("%Y-%m-%d %H:%M:%S")
    _save_paper_state(state)
    return msgs


def _auto_intraday_cycle(alloc_pct: float | None = None,
                          profit_target: float | None = None,
                          stop_loss: float | None = None) -> list:
    """
    Run one full auto-trade cycle for intraday trading.
    Uses cycle-level lock to prevent TOCTOU race with UI thread.
    """
    if not _INTRADAY_CYCLE_LOCK.acquire(blocking=False):
        return []  # another cycle already running
    try:
        return _auto_intraday_cycle_inner(alloc_pct, profit_target, stop_loss)
    finally:
        _INTRADAY_CYCLE_LOCK.release()


def _auto_intraday_cycle_inner(alloc_pct: float | None = None,
                                profit_target: float | None = None,
                                stop_loss: float | None = None) -> list:
    """
    Inner intraday cycle (called under lock):
      1. Load state from disk
      2. Check market hours + auto-square-off
      3. Check exits (TP/SL/trailing)
      4. Scan for new entries
      5. Execute BUY
      6. Log everything
    Returns list of action messages.
    """
    is_open, _, _ = _is_market_open()
    istate = _load_intraday_state()
    istate = _intraday_reset_day(istate)

    if not istate.get("auto_enabled"):
        return []

    # Use settings from state (persisted from UI), fallback to param, then defaults
    if alloc_pct is None:
        alloc_pct = istate.get("alloc_pct", 0.10)
    if profit_target is None:
        profit_target = istate.get("profit_target", 1.0)
    if stop_loss is None:
        stop_loss = istate.get("stop_loss", 0.5)

    # Even when market is closed, we still need to check for square-off
    msgs = []

    # ── Check exits (TP/SL/trailing/square-off) ─────────────────
    if istate["positions"]:
        exit_msgs = _intraday_check_exits(istate, profit_target, stop_loss)
        for m in exit_msgs:
            _intraday_log(istate, "AUTO-EXIT", "", m)
            msgs.append(m)
        istate = _load_intraday_state()  # reload after sells

    if not is_open:
        if msgs:
            _save_intraday_state(istate)
        return msgs

    # ── Scan for new entries ─────────────────────────────────────
    # Pro-trader: daily loss limit — halt new entries if day losses exceed limit
    ist_now = _now_ist()
    today = ist_now.strftime("%Y-%m-%d")
    today_trades = [t for t in istate.get("closed_trades", []) if t.get("date") == today]
    day_pnl = sum(t.get("pnl", 0) for t in today_trades)
    capital = istate.get("capital", 1000000)
    daily_limit = capital * (DAILY_LOSS_LIMIT_PCT / 100)
    if day_pnl < -daily_limit:
        _intraday_log(istate, "HALTED", "",
                      f"Daily loss limit hit: ₹{day_pnl:,.0f} (limit: -₹{daily_limit:,.0f})")
        _save_intraday_state(istate)
        return msgs + [f"🛑 Intraday HALTED: daily loss ₹{day_pnl:,.0f} exceeds -{DAILY_LOSS_LIMIT_PCT}% limit"]

    # Consecutive loss circuit breaker — cool off after INTRADAY_CONSEC_LOSS_LIMIT losses
    fb = _load_feedback()
    consec_losses = 0
    for tr in reversed(today_trades):
        if tr.get("result") == "LOSS":
            consec_losses += 1
        else:
            break
    cooldown_until = istate.get("cooldown_until")
    if consec_losses >= INTRADAY_CONSEC_LOSS_LIMIT and cooldown_until is None:
        # Start cooldown
        cooldown_end = (ist_now + __import__("datetime").timedelta(
            seconds=INTRADAY_COOLDOWN_CYCLES * AUTO_SCAN_INTERVAL_SEC)).strftime("%H:%M:%S")
        istate["cooldown_until"] = cooldown_end
        _intraday_log(istate, "COOLDOWN", "",
                      f"{consec_losses} consecutive losses — pausing entries until {cooldown_end}")
        _save_intraday_state(istate)
        return msgs + [f"⏸ Cooling off until {cooldown_end} after {consec_losses} consecutive losses"]
    if cooldown_until:
        if ist_now.strftime("%H:%M:%S") < cooldown_until:
            return msgs  # still cooling off
        else:
            istate.pop("cooldown_until", None)  # cooldown finished

    # Time-of-day filter: skip opening rush (noisy) and no entries after cutoff
    time_val = ist_now.hour * 60 + ist_now.minute
    minutes_since_open = time_val - (9 * 60 + 15)

    import logging as _ilog
    _icyc = _ilog.getLogger("auto-trade-bg")
    _icyc.info(f"Intraday cycle: IST={ist_now.strftime('%H:%M')}, "
               f"positions={len(istate.get('positions',{}))}, "
               f"cutoff={'%02d:%02d' % divmod(INTRADAY_NO_ENTRY_AFTER, 60)}, "
               f"cash=₹{istate['cash']:,.0f}")

    if minutes_since_open < INTRADAY_OPENING_SKIP_MIN:
        _icyc.info(f"Intraday: skipping — only {minutes_since_open}min since open (need {INTRADAY_OPENING_SKIP_MIN})")
        return msgs  # skip opening rush
    if time_val >= INTRADAY_NO_ENTRY_AFTER:
        _icyc.info(f"Intraday: no new entries — past cutoff {INTRADAY_NO_ENTRY_AFTER//60}:{INTRADAY_NO_ENTRY_AFTER%60:02d} IST")
        return msgs  # no new entries too close to market close

    from config import DEFAULT_UNIVERSE
    intra_wl = istate.get("watchlist")
    if not intra_wl:
        # Fetch today's top movers instead of hardcoded fallback
        try:
            movers = _get_cached_movers(top_n=15)
            top_tickers = [m["ticker"] for m in movers.get("top_gainers", [])[:8]]
            top_tickers += [m["ticker"] for m in movers.get("top_volume", [])[:7]
                           if m["ticker"] not in top_tickers]
            intra_wl = top_tickers if top_tickers else DEFAULT_UNIVERSE[:10]
        except Exception:
            intra_wl = DEFAULT_UNIVERSE[:10]

    try:
        scan = _intraday_scan(intra_wl)
    except Exception as e:
        _intraday_log(istate, "ERROR", "", f"Scan failed: {e}")
        _save_intraday_state(istate)
        return msgs

    # Build set of tickers already traded today (avoid re-entering same stock)
    _already_traded_today = {t.get("ticker") for t in istate.get("closed_trades", [])
                             if t.get("date") == today}

    for r in scan:
        if r["signal"] == "BUY" and r["ticker"] not in istate["positions"]:
            # Lesson: don't re-enter same ticker after losing on it today
            if r["ticker"] in _already_traded_today:
                _intraday_log(istate, "SKIP", r["ticker"],
                              f"Already traded today — avoiding re-entry")
                continue
            msg = _intraday_buy(istate, r["ticker"], r["price"], alloc_pct,
                               atr_pct=r.get("atr_pct", 0.3),
                               dir_acc=r.get("dir_accuracy", 50.0))
            _intraday_log(istate, "AUTO-BUY", r["ticker"], msg)
            msgs.append(msg)

    istate["last_auto_scan"] = _now_ist().strftime("%H:%M:%S")
    _save_intraday_state(istate)
    return msgs


# ──────────────────────────────────────────────────────────────────────
#  BACKGROUND AUTO-TRADE THREAD — runs regardless of which page is open
# ──────────────────────────────────────────────────────────────────────
_BG_THREAD_LOCK = threading.Lock()
_bg_thread_started = False   # module-level flag to prevent duplicate threads


_LAST_DISCOVERY_DATE = ""   # tracks last auto-discovery date

# ── Cached top-movers screener (avoid re-downloading every 30 s) ──
_MOVERS_CACHE: dict = {}
_MOVERS_CACHE_TS: float = 0.0
_MOVERS_CACHE_TTL: float = 300.0   # 5 minutes


def _get_cached_movers(top_n: int = 50) -> dict:
    """Return top movers from cache if fresh, else fetch via batch API."""
    global _MOVERS_CACHE, _MOVERS_CACHE_TS
    import time as _time
    if _MOVERS_CACHE and (_time.time() - _MOVERS_CACHE_TS) < _MOVERS_CACHE_TTL:
        return _MOVERS_CACHE
    try:
        from live_data import fetch_top_movers_fast
        data = fetch_top_movers_fast(NSE_ALL_STOCKS, top_n=top_n)
        if data.get("top_gainers"):
            _MOVERS_CACHE = data
            _MOVERS_CACHE_TS = _time.time()
        return data
    except Exception:
        return _MOVERS_CACHE or {}

def _background_auto_discover():
    """
    Automatically discover best stocks if watchlists are empty or
    if discovery hasn't run today.  Runs sector-first analysis live.
    Enables auto-pilot after populating watchlists.
    Skips if watchlists are already populated (don't block trading).
    """
    global _LAST_DISCOVERY_DATE
    today = _now_ist().strftime("%Y-%m-%d")

    state = _load_paper_state()
    istate = _load_intraday_state()
    swing_wl = state.get("watchlist", [])
    intra_wl = istate.get("watchlist", [])

    # Skip if already discovered today
    if _LAST_DISCOVERY_DATE == today:
        return

    # Skip if both watchlists already populated (don't block trading for re-discovery)
    if swing_wl and intra_wl:
        _LAST_DISCOVERY_DATE = today  # mark done so we don't re-check
        return

    # Also check disk cache
    try:
        cache = json.loads(DISCOVERY_FILE.read_text()) if DISCOVERY_FILE.exists() else {}
        cache_date = cache.get("timestamp", "")[:10]
        if cache_date == today:
            _LAST_DISCOVERY_DATE = today
            return
    except Exception:
        pass

    # Run discovery (no UI progress bar in background thread)
    try:
        summary = _auto_discover_and_populate(progress_bar=None)
        _LAST_DISCOVERY_DATE = today

        # Ensure auto-pilot is enabled on both
        state = _load_paper_state()
        if not state.get("auto_enabled"):
            state["auto_enabled"] = True
            _save_paper_state(state)
        istate = _load_intraday_state()
        if not istate.get("auto_enabled"):
            istate["auto_enabled"] = True
            _save_intraday_state(istate)
    except Exception:
        pass


def _background_auto_trade_loop():
    """
    Background daemon thread that:
      1. Auto-discovers best stocks (sector-first) if watchlists empty or daily
      2. Runs swing + intraday auto-trade cycles every 5 min
    Reads all settings from JSON state files — fully autonomous.
    """
    import logging
    _bg_logger = logging.getLogger("auto-trade-bg")

    # Suppress noisy "missing ScriptRunContext" warnings from Streamlit
    # Only suppress the log messages — do NOT monkey-patch the context function
    # as that would break the main Streamlit script runner thread.
    try:
        logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)
    except Exception:
        pass

    # Log timezone info so the user can verify IST conversion is correct
    ist_now = _now_ist()
    sys_now = datetime.now()
    _bg_logger.info(
        "Auto-trade thread started | TZ method: %s | System time: %s | IST time: %s",
        _IST_METHOD, sys_now.strftime("%Y-%m-%d %H:%M:%S"), ist_now.strftime("%Y-%m-%d %H:%M:%S"),
    )
    is_open, status_text, _ = _is_market_open()
    _bg_logger.info("Market status: %s (is_open=%s)", status_text, is_open)

    _consecutive_errors = 0

    # Run trading cycles FIRST — don't block on discovery
    # Discovery runs after the first trade cycle (and then once per cycle)
    _bg_logger.info("Starting trade loop (discovery deferred to after first cycle)")

    while True:
        try:
            _auto_swing_cycle()      # reads alloc_pct from state
            _consecutive_errors = 0
        except Exception as e:
            _consecutive_errors += 1
            _bg_logger.error(f"Swing cycle error ({_consecutive_errors}): {e}")

        try:
            _auto_intraday_cycle()   # reads alloc, TP, SL from state
            _consecutive_errors = 0
        except Exception as e:
            _consecutive_errors += 1
            _bg_logger.error(f"Intraday cycle error ({_consecutive_errors}): {e}")

        # If 10+ consecutive errors, sleep longer to avoid hammering APIs
        if _consecutive_errors >= 10:
            _bg_logger.critical(f"Too many consecutive errors ({_consecutive_errors}), sleeping 15 min")
            time.sleep(900)
            _consecutive_errors = 0

        # Re-discover daily (check once per cycle, function skips if already done today)
        try:
            _background_auto_discover()
        except Exception as e:
            _bg_logger.warning(f"Discovery error: {e}")

        time.sleep(AUTO_SCAN_INTERVAL_SEC)


def _start_background_auto_trade():
    """
    Start the background auto-trade daemon thread (once per process).
    Safe to call multiple times — only the first call spawns a thread.
    """
    global _bg_thread_started
    with _BG_THREAD_LOCK:
        if _bg_thread_started:
            return
        _bg_thread_started = True

    t = threading.Thread(target=_background_auto_trade_loop, daemon=True,
                         name="auto-trade-bg")
    t.start()


def _run_paper_scan(tickers: list, state: dict) -> list:
    """
    Run ML predictions on each ticker and return analysis rows.
    Each row: {ticker, price, probability, direction, signal, confidence, risk_reward}
    Auto-trains models on the fly if they don't exist.
    Skips tickers already held (only scan for new opportunities or SELL signals).
    """
    import logging as _slog
    _scanner = _slog.getLogger("auto-trade-bg")
    rows = []
    held_tickers = set(state.get("positions", {}).keys())

    for i, t in enumerate(tickers):
        _scanner.info(f"  Scanning [{i+1}/{len(tickers)}] {t}...")
        try:
            sig = load_pipeline_signal(t)
            if "error" in sig:
                # Skip auto-training during background scan to avoid blocking
                # Models will be trained during startup or discovery
                _scanner.info(f"  {t}: no model, skipping (will train later)")
                continue
            prob = sig.get("probability", 0.5)
            direction = sig.get("direction", "HOLD")
            confidence = sig.get("confidence", "low")
            # Get live price
            q = load_live_quote(t)
            price = q.get("price") or q.get("close") or 0
            change_pct = q.get("change_pct", 0) or 0
            if price <= 0:
                continue

            # Volume filter — skip illiquid stocks
            volume = q.get("volume") or q.get("avg_volume") or 0
            if volume > 0 and volume < 100000:
                continue  # skip stocks with < 1 lakh daily volume

            # Risk-reward: realistic probability-based odds
            risk_reward = round(prob / max(1 - prob, 0.01), 2)

            # Feedback adjustment — learn from past trades
            fb_adj = _get_ticker_score_adjustment(t)

            # Breakeven fee check: expected move must cover round-trip costs
            # Round-trip ≈ ₹20 brokerage × 2 + STT delivery (0.1% on sell) + stamp + GST
            position_size = state.get("capital", 1000000) / MAX_SWING_POSITIONS
            roundtrip_fee_pct = ((2 * BROKERAGE_PER_ORDER) / position_size * 100
                                 + STT_DELIVERY_RATE * 100  # STT on sell
                                 + STAMP_DUTY_RATE * 100    # stamp on buy
                                 + 2 * EXCHANGE_TXN_RATE * 100
                                 + 2 * BROKERAGE_PER_ORDER * GST_RATE / position_size * 100)
            # Expected value = prob * avg_move - (1-prob) * avg_move - fees
            avg_daily_move = abs(change_pct) if abs(change_pct) > 0.1 else 0.5
            expected_value = (prob * avg_daily_move - (1 - prob) * avg_daily_move - roundtrip_fee_pct)

            # ── GaizAlgo V2 Alpha confluence overlay ──────────────────
            gaiz = gaizalgo.quick_signal(t, lookback_days=200)
            gaiz_score = gaiz.confluence_score if gaiz else 0
            gaiz_signal = gaiz.signal if gaiz else "NEUTRAL"
            gaiz_quality = gaiz.quality if gaiz else 0.0
            gaiz_sl = gaiz.sl_price if gaiz else 0.0
            gaiz_target = gaiz.target_price if gaiz else 0.0
            gaiz_factors = gaiz.factors if gaiz else {}

            # Pro-trader signal logic — ML probability + GaizAlgo confluence
            # With isotonic calibration, model outputs are better aligned
            # GaizAlgo confluence boost: if TA agrees, lower the threshold
            gaiz_bullish = gaiz_score >= 3
            gaiz_bearish = gaiz_score <= -3
            gaiz_strong_bull = gaiz_score >= 5

            buy_threshold = 0.56 if fb_adj >= 0.9 else 0.60
            # Confluence bonus: lower ML threshold when GaizAlgo strongly agrees
            if gaiz_strong_bull and fb_adj >= 0.7:
                buy_threshold = max(0.52, buy_threshold - 0.04)
            elif gaiz_bullish and fb_adj >= 0.8:
                buy_threshold = max(0.54, buy_threshold - 0.02)

            if prob >= buy_threshold and direction == "UP" and fb_adj >= 0.5 and expected_value > 0:
                signal = "BUY"
            elif gaiz_strong_bull and prob >= 0.52 and direction == "UP" and expected_value > 0:
                signal = "BUY"   # GaizAlgo override: strong TA confluence compensates
            elif prob >= 0.54 and direction == "UP":
                signal = "WEAK BUY"   # Signal but not strong enough for auto-trade
            elif gaiz_bullish and prob >= 0.50 and direction == "UP":
                signal = "WEAK BUY"   # TA supportive, ML neutral
            elif prob <= 0.42 and direction == "DOWN":
                signal = "SELL"
            elif gaiz_bearish and prob <= 0.48 and direction == "DOWN":
                signal = "SELL"   # GaizAlgo override: strong bearish TA confluence
            else:
                signal = "HOLD"

            # Veto: if GaizAlgo is strongly opposite to ML, downgrade to HOLD
            if signal == "BUY" and gaiz_score <= -5:
                signal = "HOLD"  # GaizAlgo strongly disagrees
                _scanner.info(f"  {t}: BUY vetoed by GaizAlgo (score={gaiz_score})")
            elif signal == "SELL" and gaiz_score >= 5:
                signal = "HOLD"  # GaizAlgo strongly disagrees
                _scanner.info(f"  {t}: SELL vetoed by GaizAlgo (score={gaiz_score})")

            rows.append({
                "ticker": t,
                "price": price,
                "change_pct": change_pct,
                "probability": prob,
                "direction": direction,
                "signal": signal,
                "confidence": confidence,
                "risk_reward": risk_reward,
                "fb_adjustment": fb_adj,
                "gaiz_signal": gaiz_signal,
                "gaiz_score": gaiz_score,
                "gaiz_quality": gaiz_quality,
                "gaiz_sl": gaiz_sl,
                "gaiz_target": gaiz_target,
                "gaiz_factors": gaiz_factors,
            })
        except Exception:
            continue
    return rows


def _paper_execute_buy(state: dict, ticker: str, price: float,
                       allocation_pct: float = 0.10) -> str:
    """Execute a paper BUY with realistic fees + slippage. Returns status message."""
    if ticker in state["positions"]:
        return f"Already holding {ticker}"
    # Pro-trader: max positions limit
    if len(state["positions"]) >= MAX_SWING_POSITIONS:
        return f"Max {MAX_SWING_POSITIONS} swing positions reached — skipping {ticker}"
    # Pro-trader: portfolio drawdown check
    portfolio_value = state["cash"]
    for _, pos in state["positions"].items():
        portfolio_value += pos["shares"] * pos.get("avg_price", 0)
    if portfolio_value < state.get("capital", 1000000) * (1 - MAX_DRAWDOWN_PCT / 100):
        return "Portfolio drawdown limit hit — trading halted"
    # Fixed-fraction of capital (not declining cash) — equal-weight positions
    capital = state.get("capital", 1000000)
    max_spend = min(state["cash"], capital / MAX_SWING_POSITIONS)
    max_spend = max_spend * min(allocation_pct * MAX_SWING_POSITIONS, 1.0)
    # Apply slippage to buy price
    exec_price = round(price * (1 + SLIPPAGE_BPS / 10000), 2)
    if max_spend < exec_price:
        return "Insufficient cash"
    shares = int(max_spend // exec_price)
    if shares <= 0:
        return "Insufficient cash for 1 share"
    cost = shares * exec_price
    fees = _calc_fees(exec_price, shares, "BUY")
    total_cost = cost + fees
    if total_cost > state["cash"]:
        shares -= 1
        if shares <= 0:
            return "Insufficient cash (after fees)"
        cost = shares * exec_price
        fees = _calc_fees(exec_price, shares, "BUY")
        total_cost = cost + fees
    if total_cost > state["cash"]:
        return "Insufficient cash (after fees)"
    state["cash"] -= total_cost
    # Safety: never go negative (race condition guard)
    if state["cash"] < 0:
        state["cash"] += total_cost
        return "Insufficient cash (race condition guard)"
    state["positions"][ticker] = {
        "shares": shares,
        "avg_price": round(exec_price, 2),
        "date": _now_ist().strftime("%Y-%m-%d %H:%M"),
        "cost": round(cost, 2),
        "buy_fees": fees,
        "peak_price": round(exec_price, 2),   # for trailing stop loss
    }
    state["trade_counter"] += 1
    _save_paper_state(state)
    return f"BOUGHT {shares} × {ticker} @ ₹{exec_price:,.2f} = ₹{cost:,.2f} (fees: ₹{fees:,.2f})"


def _paper_execute_sell(state: dict, ticker: str, price: float,
                        reason: str = "MANUAL") -> str:
    """Execute a paper SELL with realistic fees + slippage. Returns status message."""
    if ticker not in state["positions"]:
        return f"No position in {ticker}"
    pos = state["positions"][ticker]
    shares = pos["shares"]
    entry_price = pos["avg_price"]
    # Apply slippage to sell price
    exec_price = round(price * (1 - SLIPPAGE_BPS / 10000), 2)
    proceeds = shares * exec_price
    sell_fees = _calc_fees(exec_price, shares, "SELL")
    buy_fees = pos.get("buy_fees", 0)
    total_fees = buy_fees + sell_fees
    net_proceeds = proceeds - sell_fees
    gross_pnl = proceeds - pos["cost"]
    net_pnl = gross_pnl - total_fees
    # Accurate pnl_pct: include buy_fees in cost basis
    cost_basis = pos["cost"] + buy_fees
    pnl_pct = (net_pnl / cost_basis) * 100 if cost_basis else 0

    state["cash"] += net_proceeds
    state["closed_trades"].append({
        "id": state["trade_counter"] + 1,
        "ticker": ticker,
        "direction": "LONG",
        "shares": shares,
        "entry_price": entry_price,
        "entry_date": pos["date"],
        "exit_price": round(price, 2),
        "exit_date": _now_ist().strftime("%Y-%m-%d %H:%M"),
        "cost": pos["cost"],
        "proceeds": round(net_proceeds, 2),
        "gross_pnl": round(gross_pnl, 2),
        "fees": round(total_fees, 2),
        "pnl": round(net_pnl, 2),
        "pnl_pct": round(pnl_pct, 2),
        "result": "WIN" if net_pnl > 0 else "LOSS",
        "exit_reason": reason,
    })
    state["trade_counter"] += 1
    # Record trade outcome into AI feedback learning system
    _record_trade_feedback(state["closed_trades"][-1], mode="swing")
    del state["positions"][ticker]
    _save_paper_state(state)
    pnl_sign = "+" if net_pnl >= 0 else ""
    return (f"SOLD {shares} × {ticker} @ ₹{price:,.2f}  |  "
            f"P&L: {pnl_sign}₹{net_pnl:,.2f} ({pnl_pct:+.2f}%) "
            f"[fees: ₹{total_fees:,.2f}]")


def _is_market_open() -> tuple:
    """
    Check if Indian NSE market is currently open.
    Returns (is_open: bool, status_text: str, market_state: str).
    NSE hours: Mon-Fri 09:15 – 15:30 IST.
    Always uses IST regardless of system timezone.
    """
    now = _now_ist()

    weekday = now.weekday()  # 0=Mon, 6=Sun
    hour, minute = now.hour, now.minute
    time_val = hour * 60 + minute  # minutes since midnight

    market_open = 9 * 60 + 15   # 09:15
    market_close = 15 * 60 + 30  # 15:30

    # ── NSE holiday check (prevents guaranteed-loss trades) ──────
    today_str = now.strftime("%Y-%m-%d")
    if today_str in NSE_HOLIDAYS:
        return False, f"Market Closed (NSE Holiday) — {now.strftime('%A, %d %b %Y %H:%M IST')}", "HOLIDAY"

    if weekday >= 5:  # Saturday / Sunday
        return False, f"Market Closed (Weekend) — {now.strftime('%A, %d %b %Y %H:%M IST')}", "WEEKEND"
    elif time_val < market_open:
        return False, f"Market Closed (Pre-market) — Opens at 09:15 IST — {now.strftime('%H:%M IST')}", "PRE_MARKET"
    elif time_val > market_close:
        return False, f"Market Closed (After hours) — Closed at 15:30 IST — {now.strftime('%H:%M IST')}", "POST_MARKET"
    else:
        return True, f"Market Open — {now.strftime('%H:%M IST')}", "OPEN"


def _render_eod_report(state: dict):
    """
    Render a comprehensive End-of-Day / Market-Closed report
    showing all positions, closed trades, and full P&L using closing prices.
    """
    positions = state["positions"]
    closed = state["closed_trades"]
    has_positions = bool(positions)
    has_closed = bool(closed)

    if not has_positions and not has_closed:
        st.markdown(
            f"<div style='background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.1); "
            f"border-radius:12px; padding:24px; margin-bottom:16px;'>"
            f"<h3 style='margin:0 0 12px 0'>\U0001f4cb End-of-Day Report</h3>"
            f"<div style='display:grid; grid-template-columns:repeat(3,1fr); gap:16px;'>"
            f"  <div style='text-align:center;'>"
            f"    <div style='font-size:0.85em; color:#aaa;'>Capital</div>"
            f"    <div style='font-size:1.3em; font-weight:bold;'>₹{state['capital']:,.0f}</div>"
            f"  </div>"
            f"  <div style='text-align:center;'>"
            f"    <div style='font-size:0.85em; color:#aaa;'>Cash Available</div>"
            f"    <div style='font-size:1.3em; font-weight:bold;'>₹{state['cash']:,.0f}</div>"
            f"  </div>"
            f"  <div style='text-align:center;'>"
            f"    <div style='font-size:0.85em; color:#aaa;'>Positions</div>"
            f"    <div style='font-size:1.3em; font-weight:bold;'>0</div>"
            f"  </div>"
            f"</div>"
            f"<div style='text-align:center; color:#888; margin-top:16px; font-size:0.9em;'>"
            f"No trades yet. The bot will scan and trade your watchlist stocks "
            f"when the market opens. Use <b>Run AI Scan + Auto-Trade</b> below to start.</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        return

    # ── Fetch last closing prices for all open positions ─────────────
    close_prices = {}
    if has_positions:
        for t in positions:
            q = load_live_quote(t)
            close_prices[t] = q.get("price") or q.get("prev_close") or q.get("close") or positions[t]["avg_price"]

    # ── Portfolio valuation ──────────────────────────────────────────
    invested = sum(p["cost"] for p in positions.values())
    market_value = sum(
        positions[t]["shares"] * close_prices.get(t, positions[t]["avg_price"])
        for t in positions
    )
    unrealised_pnl = market_value - invested
    realised_pnl = sum(t["pnl"] for t in closed)
    total_pnl = realised_pnl + unrealised_pnl
    total_value = state["cash"] + market_value
    total_return_pct = ((total_value - state["capital"]) / state["capital"] * 100) if state["capital"] else 0

    # ═════════════════════════════════════════════════════════════════
    #  REPORT HEADER
    # ═════════════════════════════════════════════════════════════════
    pnl_clr = GREEN if total_pnl >= 0 else RED
    st.markdown(
        f"<div style='background:linear-gradient(135deg, rgba(41,121,255,0.12), rgba(0,0,0,0)); "
        f"border:1px solid rgba(41,121,255,0.25); border-radius:12px; padding:24px; margin-bottom:20px;'>"
        f"<h3 style='margin:0 0 16px 0'>\U0001f4cb End-of-Day Trading Report</h3>"
        f"<div style='display:grid; grid-template-columns:repeat(4,1fr); gap:16px;'>"
        f"  <div style='text-align:center;'>"
        f"    <div style='font-size:0.85em; color:#aaa;'>Capital</div>"
        f"    <div style='font-size:1.4em; font-weight:bold;'>₹{state['capital']:,.0f}</div>"
        f"  </div>"
        f"  <div style='text-align:center;'>"
        f"    <div style='font-size:0.85em; color:#aaa;'>Total Value</div>"
        f"    <div style='font-size:1.4em; font-weight:bold;'>₹{total_value:,.0f}</div>"
        f"  </div>"
        f"  <div style='text-align:center;'>"
        f"    <div style='font-size:0.85em; color:#aaa;'>Total P&L</div>"
        f"    <div style='font-size:1.4em; font-weight:bold; color:{pnl_clr};'>"
        f"      {'+' if total_pnl >= 0 else ''}₹{total_pnl:,.2f}"
        f"    </div>"
        f"  </div>"
        f"  <div style='text-align:center;'>"
        f"    <div style='font-size:0.85em; color:#aaa;'>Return</div>"
        f"    <div style='font-size:1.4em; font-weight:bold; color:{pnl_clr};'>"
        f"      {total_return_pct:+.2f}%"
        f"    </div>"
        f"  </div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ═════════════════════════════════════════════════════════════════
    #  ACCOUNT SUMMARY
    # ═════════════════════════════════════════════════════════════════
    st.markdown("##### Account Summary")
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Starting Capital", f"₹{state['capital']:,.0f}")
    s2.metric("Available Cash", f"₹{state['cash']:,.0f}")
    s3.metric("Invested", f"₹{invested:,.0f}")
    s4.metric("Market Value", f"₹{market_value:,.0f}")
    s5.metric("Paper Gain/Loss", f"₹{unrealised_pnl:,.0f}",
              delta=f"{(unrealised_pnl/invested*100):+.2f}%" if invested > 0 else "0%",
              delta_color="normal" if unrealised_pnl >= 0 else "inverse",
              help="Profit or loss on stocks you still hold (not yet sold)")
    s6.metric("Locked-in Profit/Loss", f"₹{realised_pnl:,.0f}",
              delta_color="normal" if realised_pnl >= 0 else "inverse",
              help="Profit or loss from stocks you already sold")

    # ═════════════════════════════════════════════════════════════════
    #  OPEN POSITIONS (with closing prices)
    # ═════════════════════════════════════════════════════════════════
    if has_positions:
        st.markdown("##### Stocks You Currently Own (at Closing Price)")
        pos_rows = []
        for ticker, p in positions.items():
            cp = close_prices.get(ticker, p["avg_price"])
            mkt_val = p["shares"] * cp
            pnl = mkt_val - p["cost"]
            pnl_pct = (cp - p["avg_price"]) / p["avg_price"] * 100
            weight = (mkt_val / market_value * 100) if market_value > 0 else 0
            pos_rows.append({
                "Stock": ticker.replace(".NS", ""),
                "Ticker": ticker,
                "Qty": p["shares"],
                "Buy Price (₹)": p["avg_price"],
                "Close Price (₹)": round(cp, 2),
                "Cost (₹)": round(p["cost"], 2),
                "Value (₹)": round(mkt_val, 2),
                "P&L (₹)": round(pnl, 2),
                "P&L (%)": round(pnl_pct, 2),
                "Weight (%)": round(weight, 1),
                "Buy Date": p["date"],
            })
        pos_df = pd.DataFrame(pos_rows)

        # Colour-coded position cards
        card_cols = st.columns(min(len(pos_rows), 4))
        for i, r in enumerate(pos_rows):
            c = card_cols[i % len(card_cols)]
            clr = GREEN if r["P&L (₹)"] >= 0 else RED
            arrow = "▲" if r["P&L (₹)"] >= 0 else "▼"
            c.markdown(
                f"<div style='border:1px solid {clr}; border-radius:10px; padding:14px; "
                f"margin-bottom:8px; background:rgba(255,255,255,0.02);'>"
                f"<div style='font-weight:bold; font-size:1.1em;'>{r['Stock']}</div>"
                f"<div style='color:#aaa; font-size:0.85em;'>{r['Qty']} shares @ ₹{r['Buy Price (₹)']:,.2f}</div>"
                f"<div style='margin-top:8px;'>"
                f"  <span style='font-size:1.15em;'>₹{r['Close Price (₹)']:,.2f}</span>"
                f"</div>"
                f"<div style='color:{clr}; font-size:1.1em; font-weight:bold; margin-top:4px;'>"
                f"  {arrow} ₹{r['P&L (₹)']:,.2f} ({r['P&L (%)']:+.2f}%)"
                f"</div>"
                f"<div style='color:#888; font-size:0.8em; margin-top:4px;'>Weight: {r['Weight (%)']:.1f}%</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Holdings table
        st.dataframe(
            pos_df[["Stock", "Qty", "Buy Price (₹)", "Close Price (₹)",
                     "Cost (₹)", "Value (₹)", "P&L (₹)", "P&L (%)", "Weight (%)", "Buy Date"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Buy Price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Close Price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Cost (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Value (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "P&L (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "P&L (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Weight (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

        # Portfolio allocation pie chart
        allo1, allo2 = st.columns(2)
        with allo1:
            fig_alloc = go.Figure()
            fig_alloc.add_trace(go.Pie(
                labels=[r["Stock"] for r in pos_rows],
                values=[r["Value (₹)"] for r in pos_rows],
                hole=0.45,
                textinfo="label+percent",
                textfont_size=13,
                marker_colors=[BLUE, GREEN, GOLD, RED, PURPLE, "#00BCD4", "#FF9800", "#8BC34A"][:len(pos_rows)],
            ))
            cash_pct = state["cash"] / total_value * 100 if total_value > 0 else 0
            fig_alloc.update_layout(
                title=f"Portfolio Allocation (Cash: {cash_pct:.1f}%)",
                template="plotly_dark",
                height=350,
                margin=dict(t=40, b=10),
            )
            st.plotly_chart(fig_alloc, use_container_width=True)

        with allo2:
            fig_pnl_bar = go.Figure()
            fig_pnl_bar.add_trace(go.Bar(
                x=[r["Stock"] for r in pos_rows],
                y=[r["P&L (₹)"] for r in pos_rows],
                marker_color=[GREEN if r["P&L (₹)"] >= 0 else RED for r in pos_rows],
                text=[f"₹{r['P&L (₹)']:,.0f}<br>({r['P&L (%)']:+.1f}%)" for r in pos_rows],
                textposition="outside",
            ))
            fig_pnl_bar.add_hline(y=0, line_dash="dash", line_color=GREY, opacity=0.5)
            fig_pnl_bar.update_layout(
                title="Paper Gain/Loss by Stock",
                yaxis_title="Gain/Loss (₹)",
                template="plotly_dark",
                height=350,
                margin=dict(t=40, b=30),
            )
            st.plotly_chart(fig_pnl_bar, use_container_width=True)

    # ═════════════════════════════════════════════════════════════════
    #  CLOSED TRADES SUMMARY
    # ═════════════════════════════════════════════════════════════════
    if has_closed:
        st.markdown("##### Completed Trades")
        ct_df = pd.DataFrame(closed)
        n_trades = len(ct_df)
        wins = int((ct_df["pnl"] > 0).sum())
        losses = int((ct_df["pnl"] <= 0).sum())
        win_rate = wins / n_trades * 100 if n_trades else 0
        total_closed_pnl = ct_df["pnl"].sum()
        avg_return = ct_df["pnl_pct"].mean()
        best_t = ct_df["pnl_pct"].max()
        worst_t = ct_df["pnl_pct"].min()
        gross_w = ct_df.loc[ct_df["pnl"] > 0, "pnl"].sum()
        gross_l = abs(ct_df.loc[ct_df["pnl"] <= 0, "pnl"].sum())
        pf = (gross_w / gross_l) if gross_l > 0 else float("inf")

        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Trades", n_trades, delta=f"{wins}W / {losses}L", delta_color="off")
        p2.metric("Win Rate", f"{win_rate:.1f}%")
        p3.metric("Total Profit/Loss", f"₹{total_closed_pnl:,.0f}",
                  delta_color="normal" if total_closed_pnl >= 0 else "inverse")
        p4.metric("Avg Return", f"{avg_return:+.2f}%")
        p5.metric("Profit/Loss Ratio", f"{pf:.2f}",
                  help="How much you earned vs how much you lost. Above 1.0 = good")

        # Trade log table
        st.markdown("##### Trade History")
        display = ["ticker", "shares", "entry_price", "entry_date",
                    "exit_price", "exit_date", "pnl", "pnl_pct", "result"]
        display = [c for c in display if c in ct_df.columns]
        st.dataframe(
            ct_df[display].iloc[::-1],
            use_container_width=True,
            hide_index=True,
            column_config={
                "ticker": "Stock",
                "shares": "Qty",
                "entry_price": st.column_config.NumberColumn("Buy ₹", format="₹%.2f"),
                "exit_price": st.column_config.NumberColumn("Sell ₹", format="₹%.2f"),
                "pnl": st.column_config.NumberColumn("Profit/Loss (₹)", format="₹%.2f"),
                "pnl_pct": st.column_config.NumberColumn("Profit/Loss (%)", format="%.2f%%"),
                "result": "Result",
            },
        )

        # By-ticker breakdown
        if n_trades > 1:
            ticker_grp = ct_df.groupby("ticker").agg(
                trades=("pnl", "size"),
                total_pnl=("pnl", "sum"),
                avg_return=("pnl_pct", "mean"),
                wins=("result", lambda x: (x == "WIN").sum()),
            ).reset_index()
            ticker_grp["win_rate"] = (ticker_grp["wins"] / ticker_grp["trades"] * 100).round(1)
            ticker_grp = ticker_grp.sort_values("total_pnl", ascending=False)

            st.markdown("##### P&L by Stock")
            st.dataframe(
                ticker_grp[["ticker", "trades", "total_pnl", "avg_return", "win_rate"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "ticker": "Stock",
                    "trades": "Trades",
                    "total_pnl": st.column_config.NumberColumn("Total P&L", format="₹%.2f"),
                    "avg_return": st.column_config.NumberColumn("Avg Return %", format="%.2f%%"),
                    "win_rate": st.column_config.NumberColumn("Win Rate %", format="%.1f%%"),
                },
            )

    # ═════════════════════════════════════════════════════════════════
    #  DOWNLOAD REPORT
    # ═════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("##### Download Report")
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("  PRACTICE TRADING — DAILY REPORT")
    report_lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    report_lines.append("=" * 60)
    report_lines.append("")
    report_lines.append(f"  Capital:        ₹{state['capital']:>12,.2f}")
    report_lines.append(f"  Cash:           ₹{state['cash']:>12,.2f}")
    report_lines.append(f"  Invested:       ₹{invested:>12,.2f}")
    report_lines.append(f"  Market Value:   ₹{market_value:>12,.2f}")
    report_lines.append(f"  Total Value:    ₹{total_value:>12,.2f}")
    report_lines.append(f"  Total Profit/Loss:  ₹{total_pnl:>12,.2f}  ({total_return_pct:+.2f}%)")
    report_lines.append(f"  Paper Gain/Loss:     ₹{unrealised_pnl:>12,.2f}")
    report_lines.append(f"  Locked-in Profit:    ₹{realised_pnl:>12,.2f}")
    report_lines.append("")

    if has_positions:
        report_lines.append("-" * 60)
        report_lines.append("  CURRENT HOLDINGS")
        report_lines.append("-" * 60)
        report_lines.append(f"  {'Stock':<16} {'Qty':>5} {'Buy':>10} {'Close':>10} {'P&L':>12} {'P&L%':>8}")
        for r in pos_rows:
            report_lines.append(
                f"  {r['Stock']:<16} {r['Qty']:>5} "
                f"₹{r['Buy Price (₹)']:>9,.2f} ₹{r['Close Price (₹)']:>9,.2f} "
                f"₹{r['P&L (₹)']:>11,.2f} {r['P&L (%)']:>+7.2f}%"
            )
        report_lines.append("")

    if has_closed:
        report_lines.append("-" * 60)
        report_lines.append("  COMPLETED TRADES")
        report_lines.append("-" * 60)
        report_lines.append(f"  {'Stock':<16} {'Qty':>5} {'Buy':>10} {'Sell':>10} {'P&L':>12} {'P&L%':>8} {'Result':>6}")
        for t in closed:
            report_lines.append(
                f"  {t['ticker']:<16} {t['shares']:>5} "
                f"₹{t['entry_price']:>9,.2f} ₹{t['exit_price']:>9,.2f} "
                f"₹{t['pnl']:>11,.2f} {t['pnl_pct']:>+7.2f}% {t['result']:>6}"
            )
        report_lines.append("")

    report_lines.append("=" * 60)
    report_text = "\n".join(report_lines)

    st.download_button(
        label="\U0001f4e5 Download Report (.txt)",
        data=report_text,
        file_name=f"paper_trading_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
        mime="text/plain",
        use_container_width=True,
    )


# ──────────────────────────────────────────────────────────────────────
#  INTRADAY PAPER TRADING ENGINE
# ──────────────────────────────────────────────────────────────────────

def _load_intraday_state() -> dict:
    """Load persisted intraday paper-trading state from disk (thread-safe)."""
    with _FILE_IO_LOCK:
        if INTRADAY_TRADES_FILE.exists():
            try:
                s = json.loads(INTRADAY_TRADES_FILE.read_text())
                s.setdefault("today_log", [])
                s.setdefault("positions", {})
                s.setdefault("closed_trades", [])
                s.setdefault("today_date", _now_ist().strftime("%Y-%m-%d"))
                s.setdefault("auto_enabled", False)
                s.setdefault("last_auto_scan", None)
                s.setdefault("watchlist", [])
                return s
            except Exception:
                pass
    return {
        "capital": 100000.0,
        "cash": 100000.0,
        "positions": {},          # ticker → {shares, entry_price, entry_time, cost}
        "closed_trades": [],      # all historical intraday trades
        "today_log": [],          # activity log for today
        "today_date": _now_ist().strftime("%Y-%m-%d"),
        "trade_counter": 0,
        "auto_enabled": False,
        "last_auto_scan": None,
        "watchlist": [],
    }


def _save_intraday_state(state: dict) -> None:
    """Persist intraday state to disk (thread-safe, atomic write)."""
    with _FILE_IO_LOCK:
        TRADES_DIR.mkdir(parents=True, exist_ok=True)
        _atomic_json_write(INTRADAY_TRADES_FILE, state)


def _intraday_reset_day(state: dict) -> dict:
    """Reset daily positions if it's a new trading day.
    If leftover positions exist (browser closed before 3:15 square-off),
    sell them at last entry price and return cash to avoid capital loss."""
    today = _now_ist().strftime("%Y-%m-%d")
    if state.get("today_date") != today:
        # Square off any leftover positions so capital isn't lost
        leftover = state.get("positions", {})
        if leftover:
            for ticker, pos in list(leftover.items()):
                # Try to get actual closing price; fall back to entry price
                try:
                    q = load_live_quote(ticker)
                    sell_price = q.get("prev_close") or q.get("price") or pos["entry_price"]
                except Exception:
                    sell_price = pos["entry_price"]
                shares = pos["shares"]
                proceeds = shares * sell_price
                sell_fees = _calc_fees(sell_price, shares, "SELL", is_intraday=True)
                net_proceeds = proceeds - sell_fees
                buy_cost = pos.get("cost", shares * pos["entry_price"])
                pnl = net_proceeds - buy_cost
                pnl_pct = (sell_price - pos["entry_price"]) / pos["entry_price"] * 100
                state["cash"] += net_proceeds
                state.setdefault("closed_trades", []).append({
                    "ticker": ticker,
                    "shares": shares,
                    "entry_price": pos["entry_price"],
                    "entry_time": pos.get("entry_time", ""),
                    "exit_price": sell_price,
                    "exit_time": "Next-day auto-sell",
                    "pnl": round(pnl, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "fees": round(sell_fees + pos.get("buy_fees", 0), 2),
                    "result": "WIN" if pnl > 0 else "LOSS",
                    "reason": "Auto-sold (carried overnight)",
                    "date": state.get("today_date", today),
                })
        state["positions"] = {}
        state["today_log"] = []
        state["today_date"] = today
        # ── Refresh intraday watchlist daily with today's top movers ──
        # Stale watchlists from yesterday cause the system to keep scanning
        # the same old losers instead of finding fresh opportunities.
        try:
            movers = _get_cached_movers(top_n=15)
            fresh_wl = [m["ticker"] for m in movers.get("top_gainers", [])[:8]]
            fresh_wl += [m["ticker"] for m in movers.get("top_volume", [])[:7]
                         if m["ticker"] not in fresh_wl]
            if fresh_wl:
                state["watchlist"] = fresh_wl
        except Exception:
            state.pop("watchlist", None)  # clear stale; fallback will kick in
        state.pop("cooldown_until", None)  # reset cooldown for new day
        _save_intraday_state(state)
    return state


def _intraday_log(state: dict, action: str, ticker: str, detail: str):
    """Add an entry to today's activity log."""
    state.setdefault("today_log", [])
    state["today_log"].append({
        "time": _now_ist().strftime("%H:%M:%S"),
        "action": action,
        "ticker": ticker,
        "detail": detail,
    })


def _get_intraday_atr_pct(ticker: str, price: float) -> float:
    """
    Compute the 5-min ATR as a percentage of current price.
    This is used to set dynamic per-trade TP/SL levels.
    Returns ATR% (e.g., 0.3 means 0.3% typical 5-min range).
    """
    try:
        import yfinance as yf
        hist = yf.Ticker(ticker).history(period="5d", interval="5m")
        if hist is not None and len(hist) >= 20:
            h, l, c = hist["High"], hist["Low"], hist["Close"]
            prev_c = c.shift(1)
            tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
            atr = tr.rolling(14).mean().iloc[-1]
            return round((atr / price) * 100, 4) if price > 0 else 0.3
    except Exception:
        pass
    return 0.3  # default: 0.3% (typical for large-cap NSE stocks)


def _intraday_scan(tickers: list) -> list:
    """
    Run 5-min prediction on each ticker for intraday signals.
    Returns list of {ticker, price, predicted_price, change_pct, direction,
                     signal, dir_accuracy, price_accuracy, atr_pct}.
    Now includes per-stock ATR% for dynamic TP/SL calculation.
    """
    rows = []
    for t in tickers:
        try:
            pred = load_5min_prediction(t)
            if "error" in pred:
                continue
            price = pred.get("current_price", 0)
            pred_price = pred.get("predicted_price", 0)
            change_pct = pred.get("change_pct", 0)
            direction = pred.get("direction", "FLAT")
            dir_acc = pred.get("direction_accuracy_pct", 0)
            price_acc = pred.get("price_accuracy_pct", 0)
            is_choppy = pred.get("is_choppy_market", False)
            dir_prob = pred.get("direction_probability", 0.5)
            if price <= 0:
                continue
            # Compute per-stock ATR% for dynamic TP/SL
            atr_pct = _get_intraday_atr_pct(t, price)
            # Pro-trader: skip choppy/sideways markets (no edge)
            if is_choppy:
                rows.append({"ticker": t, "price": price, "predicted_price": pred_price,
                    "change_pct": change_pct, "direction": direction, "signal": "WAIT",
                    "dir_accuracy": dir_acc, "price_accuracy": price_acc,
                    "fb_adjustment": 1.0, "is_choppy": True, "atr_pct": atr_pct})
                continue

            # ── Multi-signal confirmation for intraday ────────────────
            fb_adj = _get_ticker_score_adjustment(t)

            # Confirmation criteria:
            # 1. Direction probability from classifier ensemble (primary)
            # 2. Walk-forward directional accuracy (model quality filter)
            # 3. Predicted price change magnitude (covers fees)
            # 4. Feedback adjustment (learning from past trades)
            intra_confirm = 0
            if dir_prob > 0.55: intra_confirm += 1   # Strong directional signal
            if dir_acc >= 53: intra_confirm += 1      # Model beats random
            if abs(change_pct) > 0.10: intra_confirm += 1  # Meaningful move
            if fb_adj >= 0.8: intra_confirm += 1      # Not a known loser

            # Signal logic — requires 2+ confirmation signals
            min_chg = 0.08 if fb_adj >= 0.9 else 0.12  # lowered from 0.10/0.15
            min_acc = 52 if fb_adj >= 0.9 else 55       # lowered from 55/58
            if direction == "UP" and change_pct > min_chg and dir_acc >= min_acc \
               and fb_adj >= 0.5 and intra_confirm >= 2:
                signal = "BUY"
            else:
                signal = "WAIT"
            rows.append({
                "ticker": t,
                "price": price,
                "predicted_price": pred_price,
                "change_pct": change_pct,
                "direction": direction,
                "signal": signal,
                "dir_accuracy": dir_acc,
                "price_accuracy": price_acc,
                "fb_adjustment": fb_adj,
                "atr_pct": atr_pct,
                "dir_probability": dir_prob,
                "confirmations": intra_confirm,
            })
        except Exception:
            continue
    return rows


def _intraday_buy(state: dict, ticker: str, price: float,
                  alloc_pct: float = 0.10,
                  atr_pct: float = 0.3,
                  dir_acc: float = 50.0) -> str:
    """
    Execute an intraday paper BUY with fees.
    Computes dynamic per-trade TP/SL based on the stock's ATR and
    signal confidence. Stores them in the position for exit logic.
    """
    if ticker in state["positions"]:
        return f"Already in {ticker}"
    # Pro-trader: max intraday positions limit
    if len(state["positions"]) >= MAX_INTRADAY_POSITIONS:
        return f"Max {MAX_INTRADAY_POSITIONS} intraday positions reached — skipping {ticker}"

    # ── Dynamic TP/SL based on stock's ATR ───────────────────────
    # Profit target = 2× ATR (need 2:1 reward-risk minimum)
    # Stop loss = 1× ATR (one volatility unit — natural noise boundary)
    # Scale by signal accuracy: higher accuracy → wider TP (let winners run)
    acc_multiplier = max(0.8, min(1.5, dir_acc / 55.0))  # scale around 55% baseline
    dynamic_tp = round(max(0.3, atr_pct * 2.0 * acc_multiplier), 3)  # min 0.3%
    dynamic_sl = round(max(0.2, atr_pct * 1.0), 3)                   # min 0.2%
    dynamic_trail = round(max(0.25, atr_pct * 1.5), 3)               # 1.5× ATR trailing (wider to avoid whipsaw)

    # Breakeven fee check: skip if predicted move can't cover fees
    BASE_ATR = 0.3  # target risk pct for vol-normalised sizing
    max_spend = state["cash"] * alloc_pct
    min_breakeven_pct = ((2 * BROKERAGE_PER_ORDER) / max(max_spend, 1) * 100
                         + STT_INTRADAY_RATE * 100 + STAMP_DUTY_RATE * 100
                         + 2 * EXCHANGE_TXN_RATE * 100)
    if dynamic_tp < min_breakeven_pct * 1.5:
        return f"Skipping {ticker} — predicted gain ({dynamic_tp:.2f}%) too small vs fees ({min_breakeven_pct:.2f}%)"

    # Vol-normalised sizing: less capital for high-volatility stocks
    vol_adj = min(2.0, max(0.3, BASE_ATR / max(atr_pct, 0.01)))
    adj_spend = max_spend * vol_adj
    # Apply slippage to buy price
    exec_price = round(price * (1 + SLIPPAGE_BPS / 10000), 2)
    shares = int(adj_spend // exec_price)
    if shares <= 0:
        return "Insufficient cash"
    cost = shares * exec_price
    fees = _calc_fees(exec_price, shares, "BUY", is_intraday=True)
    total = cost + fees
    if total > state["cash"]:
        shares -= 1
        if shares <= 0:
            return "Insufficient cash (after fees)"
        cost = shares * exec_price
        fees = _calc_fees(exec_price, shares, "BUY", is_intraday=True)
        total = cost + fees
    if total > state["cash"]:
        return "Insufficient cash (after fees)"

    state["cash"] -= total
    # Safety: never go negative (race condition guard)
    if state["cash"] < 0:
        state["cash"] += total
        return "Insufficient cash (race condition guard)"
    state["positions"][ticker] = {
        "shares": shares,
        "entry_price": round(exec_price, 2),
        "entry_time": _now_ist().strftime("%H:%M:%S"),
        "cost": round(cost, 2),
        "buy_fees": fees,
        "peak_price": round(exec_price, 2),
        # Dynamic per-trade levels (AI-computed from ATR + signal strength)
        "atr_pct": round(atr_pct, 4),
        "dynamic_tp": dynamic_tp,
        "dynamic_sl": dynamic_sl,
        "dynamic_trail": dynamic_trail,
    }
    state["trade_counter"] += 1
    _intraday_log(state, "BUY", ticker,
                  f"{shares} shares @ ₹{exec_price:,.2f} = ₹{cost:,.2f} "
                  f"(fees: ₹{fees:,.2f}) [TP:{dynamic_tp:.2f}% SL:{dynamic_sl:.2f}% Trail:{dynamic_trail:.2f}%]")
    _save_intraday_state(state)
    return (f"BOUGHT {shares} × {ticker} @ ₹{price:,.2f} (fees: ₹{fees:,.2f}) "
            f"| AI Levels → TP:{dynamic_tp:.2f}% SL:{dynamic_sl:.2f}%")


def _intraday_sell(state: dict, ticker: str, price: float,
                   reason: str = "MANUAL") -> str:
    """Execute an intraday paper SELL with fees + slippage."""
    if ticker not in state["positions"]:
        return f"No position in {ticker}"
    pos = state["positions"][ticker]
    shares = pos["shares"]
    entry = pos["entry_price"]
    # Apply slippage to sell price
    exec_price = round(price * (1 - SLIPPAGE_BPS / 10000), 2)
    proceeds = shares * exec_price
    sell_fees = _calc_fees(exec_price, shares, "SELL", is_intraday=True)
    buy_fees = pos.get("buy_fees", 0)
    total_fees = buy_fees + sell_fees
    net_proceeds = proceeds - sell_fees
    gross_pnl = proceeds - pos["cost"]
    net_pnl = gross_pnl - total_fees
    # Accurate pnl_pct: include buy_fees in cost basis
    cost_basis = pos["cost"] + buy_fees
    pnl_pct = (net_pnl / cost_basis) * 100 if cost_basis else 0

    # IST timezone for consistent date tracking
    ist_now = _now_ist()

    state["cash"] += net_proceeds
    state["closed_trades"].append({
        "id": state["trade_counter"] + 1,
        "ticker": ticker,
        "type": "INTRADAY",
        "shares": shares,
        "entry_price": entry,
        "entry_time": pos["entry_time"],
        "exit_price": round(exec_price, 2),
        "exit_time": ist_now.strftime("%H:%M:%S"),
        "date": ist_now.strftime("%Y-%m-%d"),
        "cost": pos["cost"],
        "proceeds": round(net_proceeds, 2),
        "gross_pnl": round(gross_pnl, 2),
        "fees": round(total_fees, 2),
        "pnl": round(net_pnl, 2),
        "pnl_pct": round(pnl_pct, 2),
        "result": "WIN" if net_pnl > 0 else "LOSS",
        "exit_reason": reason,
    })
    state["trade_counter"] += 1
    # Record trade outcome into AI feedback learning system
    _record_trade_feedback(state["closed_trades"][-1], mode="intraday")
    _intraday_log(state, f"SELL ({reason})", ticker,
                  f"{shares} shares @ ₹{price:,.2f} | Net P&L: ₹{net_pnl:,.2f} ({pnl_pct:+.2f}%) [fees: ₹{total_fees:,.2f}]")
    del state["positions"][ticker]
    _save_intraday_state(state)
    return f"SOLD {shares} × {ticker} @ ₹{price:,.2f} | Net P&L: ₹{net_pnl:,.2f} ({pnl_pct:+.2f}%) [fees: ₹{total_fees:,.2f}]"


def _intraday_check_exits(state: dict, profit_target: float, stop_loss: float) -> list:
    """
    Check all open intraday positions against dynamic per-trade TP/SL.
    Uses AI-computed levels stored in each position (from ATR + signal strength).
    Falls back to the global TP/SL settings if position has no dynamic levels
    (backward-compatible with positions opened before this upgrade).
    Also auto-square-off at 15:15 IST.
    Returns list of messages.
    """
    msgs = []
    now = _now_ist()

    time_val = now.hour * 60 + now.minute
    auto_squareoff = time_val >= (15 * 60 + 15)  # 15:15 IST

    tickers_to_sell = []
    for ticker, pos in list(state["positions"].items()):
        q = load_live_quote(ticker)
        curr_price = q.get("price") or q.get("close")
        # Skip if quote failed — don't act on stale entry_price (except square-off)
        if not curr_price:
            if auto_squareoff:
                curr_price = pos["entry_price"]  # forced exit at close
            else:
                continue  # skip this ticker until we get a real price
        pnl_pct = (curr_price - pos["entry_price"]) / pos["entry_price"] * 100

        # Use dynamic per-trade levels (AI-computed), fallback to global settings
        pos_tp = pos.get("dynamic_tp", profit_target)
        pos_sl = pos.get("dynamic_sl", stop_loss)
        pos_trail = pos.get("dynamic_trail", stop_loss * 0.6)

        # Update trailing stop (track peak price)
        peak = pos.get("peak_price", pos["entry_price"])
        if curr_price > peak:
            pos["peak_price"] = round(curr_price, 2)
            peak = curr_price
            _save_intraday_state(state)

        # Trailing stop: if price dropped X% from peak
        trail_drop = (peak - curr_price) / peak * 100 if peak > 0 else 0

        if auto_squareoff:
            tickers_to_sell.append((ticker, curr_price, "Auto-sold (market closing 3:15 PM)"))
        elif pnl_pct >= pos_tp:
            tickers_to_sell.append((ticker, curr_price,
                f"Auto-sold (hit {pnl_pct:+.2f}% ≥ AI target {pos_tp:.2f}%)"))
        elif trail_drop >= pos_trail and pnl_pct > 0:
            tickers_to_sell.append((ticker, curr_price,
                f"Auto-sold (dropped {trail_drop:.2f}% from peak ₹{peak:,.2f}, AI trail={pos_trail:.2f}%)"))
        elif pnl_pct <= -pos_sl:
            tickers_to_sell.append((ticker, curr_price,
                f"Auto-sold (hit {pnl_pct:+.2f}% ≤ AI stop -{pos_sl:.2f}%)"))

    for ticker, price, reason in tickers_to_sell:
        msg = _intraday_sell(state, ticker, price, reason)
        msgs.append(msg)

    return msgs


# ──────────────────────────────────────────────────────────────────────
#  TRADE FEEDBACK LEARNING SYSTEM
#  Saves every trade's prediction vs actual outcome so the scanner
#  can learn which stocks/patterns are profitable and avoid losers.
# ──────────────────────────────────────────────────────────────────────

FEEDBACK_FILE = TRADES_DIR / "trade_feedback.json"
_FEEDBACK_REPAIRED = False   # one-time flag per session


def _repair_feedback_stats(fb: dict) -> dict:
    """Recalculate ticker_stats from raw trades to fix corrupted avg_pnl_pct."""
    global _FEEDBACK_REPAIRED
    if _FEEDBACK_REPAIRED:
        return fb
    _FEEDBACK_REPAIRED = True
    trades = fb.get("trades", [])
    if not trades:
        return fb
    new_stats: dict = {}
    for t in trades:
        tk = t.get("ticker", "")
        if not tk:
            continue
        s = new_stats.setdefault(tk, {
            "total_trades": 0, "wins": 0, "losses": 0,
            "total_pnl": 0, "total_pnl_pct": 0,
            "avg_pnl_pct": 0, "win_rate": 0, "last_result": "",
            "consecutive_losses": 0, "best_pnl_pct": -999, "worst_pnl_pct": 999,
        })
        s["total_trades"] += 1
        pnl = t.get("pnl", 0)
        pnl_pct = t.get("pnl_pct", 0)
        result = t.get("result", "LOSS")
        if result == "WIN":
            s["wins"] += 1
            s["consecutive_losses"] = 0
        else:
            s["losses"] += 1
            s["consecutive_losses"] += 1
        s["total_pnl"] = round(s["total_pnl"] + pnl, 2)
        s["total_pnl_pct"] = round(s["total_pnl_pct"] + pnl_pct, 4)
        s["win_rate"] = round(s["wins"] / s["total_trades"] * 100, 1)
        s["avg_pnl_pct"] = round(s["total_pnl_pct"] / s["total_trades"], 4)
        s["last_result"] = result
        s["best_pnl_pct"] = max(s["best_pnl_pct"], pnl_pct)
        s["worst_pnl_pct"] = min(s["worst_pnl_pct"], pnl_pct)
    fb["ticker_stats"] = new_stats
    try:
        _save_feedback(fb)
    except Exception:
        pass
    return fb


def _load_feedback() -> dict:
    """Load the accumulated trade feedback data (thread-safe)."""
    with _FILE_IO_LOCK:
        if FEEDBACK_FILE.exists():
            try:
                fb = json.loads(FEEDBACK_FILE.read_text())
                return _repair_feedback_stats(fb)
            except Exception:
                pass
    return {"trades": [], "ticker_stats": {}, "last_updated": None}


def _save_feedback(fb: dict) -> None:
    """Save feedback atomically (thread-safe)."""
    with _FILE_IO_LOCK:
        TRADES_DIR.mkdir(parents=True, exist_ok=True)
        fb["last_updated"] = _now_ist().strftime("%Y-%m-%d %H:%M:%S")
        _atomic_json_write(FEEDBACK_FILE, fb)


def _record_trade_feedback(trade: dict, mode: str = "intraday") -> None:
    """
    Record a completed trade's outcome into the feedback system.
    This builds per-ticker win/loss stats that the scanner uses to
    boost or penalise future signals.
    """
    fb = _load_feedback()
    ticker = trade.get("ticker", "")
    pnl = trade.get("pnl", 0)
    pnl_pct = trade.get("pnl_pct", 0)
    result = trade.get("result", "LOSS")
    reason = trade.get("exit_reason", "")

    # Record individual trade
    fb["trades"].append({
        "date": trade.get("date", _now_ist().strftime("%Y-%m-%d")),
        "ticker": ticker,
        "mode": mode,
        "entry_price": trade.get("entry_price", 0),
        "exit_price": trade.get("exit_price", 0),
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "result": result,
        "exit_reason": reason,
        "fees": trade.get("fees", 0),
    })
    # Keep last 500 trades
    if len(fb["trades"]) > 500:
        fb["trades"] = fb["trades"][-500:]

    # Update per-ticker stats
    stats = fb["ticker_stats"].setdefault(ticker, {
        "total_trades": 0, "wins": 0, "losses": 0,
        "total_pnl": 0, "avg_pnl_pct": 0,
        "win_rate": 0, "last_result": "",
        "consecutive_losses": 0, "best_pnl_pct": -999, "worst_pnl_pct": 999,
    })
    stats["total_trades"] += 1
    if result == "WIN":
        stats["wins"] += 1
        stats["consecutive_losses"] = 0
    else:
        stats["losses"] += 1
        stats["consecutive_losses"] = stats.get("consecutive_losses", 0) + 1
    stats["total_pnl"] = round(stats["total_pnl"] + pnl, 2)
    stats["win_rate"] = round(stats["wins"] / stats["total_trades"] * 100, 1)
    # Track cumulative pnl_pct for accurate average
    stats["total_pnl_pct"] = round(stats.get("total_pnl_pct", 0) + pnl_pct, 4)
    stats["avg_pnl_pct"] = round(stats["total_pnl_pct"] / stats["total_trades"], 2) if stats["total_trades"] else 0
    stats["last_result"] = result
    stats["best_pnl_pct"] = max(stats.get("best_pnl_pct", -999), pnl_pct)
    stats["worst_pnl_pct"] = min(stats.get("worst_pnl_pct", 999), pnl_pct)

    _save_feedback(fb)


def _get_ticker_score_adjustment(ticker: str) -> float:
    """
    Return a multiplier (0.0 to 2.0) for the discovery/scan score
    based on the ticker's RECENT trade feedback (last 30 days weighted heavier).
    > 1.0 = boost (historically profitable)
    < 1.0 = penalise (historically losing)
    = 1.0 = neutral (no data)
    """
    fb = _load_feedback()
    stats = fb.get("ticker_stats", {}).get(ticker)
    if not stats or stats["total_trades"] < 5:
        # Early penalty: if first 3 trades all lose, penalise early
        if stats and stats["total_trades"] >= 3 and stats.get("wins", 0) == 0:
            return 0.5  # all-loss penalty before statistical threshold
        return 1.0  # not enough data for statistical significance

    # Time-decay: weight recent trades (last 30 days) more heavily
    recent_trades = [t for t in fb.get("trades", [])
                     if t.get("ticker") == ticker]
    if recent_trades:
        from datetime import timedelta as _td
        cutoff = (_now_ist() - _td(days=30)).strftime("%Y-%m-%d")
        recent_30d = [t for t in recent_trades if t.get("date", "") >= cutoff]
        if len(recent_30d) >= 3:
            # Use recent stats instead of all-time
            recent_wins = sum(1 for t in recent_30d if t.get("result") == "WIN")
            wr = recent_wins / len(recent_30d) * 100
            avg_pnl = sum(t.get("pnl_pct", 0) for t in recent_30d) / len(recent_30d)
        else:
            wr = stats["win_rate"]
            avg_pnl = stats.get("avg_pnl_pct", 0)
    else:
        wr = stats["win_rate"]
        avg_pnl = stats.get("avg_pnl_pct", 0)

    consec_loss = stats.get("consecutive_losses", 0)

    # Base adjustment from win rate
    if wr >= 70:
        adj = 1.5
    elif wr >= 55:
        adj = 1.2
    elif wr >= 45:
        adj = 1.0
    elif wr >= 30:
        adj = 0.7
    else:
        adj = 0.4

    # Penalty for losing streak
    if consec_loss >= 3:
        adj *= 0.5  # harsh penalty for 3+ losses in a row
    elif consec_loss >= 2:
        adj *= 0.7

    # Bonus/penalty from avg P&L
    if avg_pnl > 0.5:
        adj *= 1.1
    elif avg_pnl < -0.5:
        adj *= 0.8

    return round(max(0.1, min(2.0, adj)), 2)


def _generate_intraday_eod_report(istate: dict) -> str:
    """
    Generate a comprehensive intraday end-of-day report text.
    Also records all today's trades into feedback for learning.
    Returns the report as a string.
    """
    today = _now_ist().strftime("%Y-%m-%d")
    closed = istate.get("closed_trades", [])
    today_trades = [t for t in closed if t.get("date") == today]
    all_trades = closed

    # NOTE: Feedback is already recorded at sell time in _intraday_sell().
    # Do NOT re-record here to avoid double-counting.

    # Build report
    lines = []
    lines.append("=" * 65)
    lines.append("  QUICK TRADES — DAILY REPORT")
    lines.append(f"  Date: {today}")
    lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 65)
    lines.append("")

    # Account summary
    lines.append(f"  Capital:          ₹{istate['capital']:>12,.2f}")
    lines.append(f"  Cash Available:   ₹{istate['cash']:>12,.2f}")
    total_pnl_today = sum(t["pnl"] for t in today_trades) if today_trades else 0
    total_fees_today = sum(t.get("fees", 0) for t in today_trades)
    total_pnl_all = sum(t["pnl"] for t in all_trades)
    lines.append(f"  Today's P&L:      ₹{total_pnl_today:>12,.2f}")
    lines.append(f"  Today's Fees:     ₹{total_fees_today:>12,.2f}")
    lines.append(f"  All-time P&L:     ₹{total_pnl_all:>12,.2f}")
    lines.append("")

    # Today's trades
    if today_trades:
        n = len(today_trades)
        wins = sum(1 for t in today_trades if t["result"] == "WIN")
        losses = n - wins
        wr = wins / n * 100 if n else 0
        avg_ret = sum(t["pnl_pct"] for t in today_trades) / n if n else 0
        best = max(t["pnl_pct"] for t in today_trades)
        worst = min(t["pnl_pct"] for t in today_trades)

        lines.append("-" * 65)
        lines.append(f"  TODAY'S TRADES: {n}  (W: {wins} | L: {losses} | WR: {wr:.0f}%)")
        lines.append(f"  Avg Return: {avg_ret:+.2f}%  |  Best: {best:+.2f}%  |  Worst: {worst:+.2f}%")
        lines.append("-" * 65)
        lines.append(f"  {'Stock':<14} {'Entry':>8} {'Exit':>8} {'P&L':>10} {'%':>7} {'Fees':>7} {'Reason':<20}")
        for t in today_trades:
            lines.append(
                f"  {t['ticker']:<14} "
                f"₹{t['entry_price']:>7,.2f} ₹{t['exit_price']:>7,.2f} "
                f"₹{t['pnl']:>9,.2f} {t['pnl_pct']:>+6.2f}% "
                f"₹{t.get('fees', 0):>6,.2f} {t.get('exit_reason', 'N/A'):<20}"
            )
        lines.append("")

        # By-stock breakdown
        lines.append("-" * 65)
        lines.append("  STOCK-WISE BREAKDOWN")
        lines.append("-" * 65)
        from collections import defaultdict
        by_stock = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0})
        for t in today_trades:
            s = by_stock[t["ticker"]]
            s["trades"] += 1
            s["wins"] += 1 if t["result"] == "WIN" else 0
            s["pnl"] += t["pnl"]
        for tk, s in sorted(by_stock.items(), key=lambda x: x[1]["pnl"], reverse=True):
            wr_s = s["wins"] / s["trades"] * 100 if s["trades"] else 0
            lines.append(
                f"  {tk:<14} Trades: {s['trades']:>3}  "
                f"WR: {wr_s:>5.0f}%  P&L: ₹{s['pnl']:>9,.2f}"
            )
        lines.append("")
    else:
        lines.append("  No quick trades executed today.")
        lines.append("")

    # Feedback learning summary
    fb = _load_feedback()
    ticker_stats = fb.get("ticker_stats", {})
    if ticker_stats:
        lines.append("-" * 65)
        lines.append("  AI LEARNING — TICKER PERFORMANCE (from feedback)")
        lines.append("-" * 65)
        lines.append(f"  {'Stock':<14} {'Trades':>6} {'WR':>6} {'P&L':>10} {'Score Adj':>10} {'Status':<12}")
        for tk, st_data in sorted(ticker_stats.items(), key=lambda x: x[1]["total_pnl"], reverse=True):
            adj = _get_ticker_score_adjustment(tk)
            status = "BOOSTED" if adj > 1.1 else ("PENALISED" if adj < 0.9 else "NEUTRAL")
            lines.append(
                f"  {tk:<14} {st_data['total_trades']:>6} "
                f"{st_data['win_rate']:>5.0f}% ₹{st_data['total_pnl']:>9,.2f} "
                f"{adj:>9.2f}x  {status:<12}"
            )
        lines.append("")

    # Recommendations
    lines.append("-" * 65)
    lines.append("  AI RECOMMENDATIONS FOR TOMORROW")
    lines.append("-" * 65)
    # Find best and worst stocks
    if ticker_stats:
        sorted_tickers = sorted(ticker_stats.items(), key=lambda x: x[1]["win_rate"], reverse=True)
        good = [tk for tk, s in sorted_tickers if s["win_rate"] >= 55 and s["total_trades"] >= 2]
        bad = [tk for tk, s in sorted_tickers if s["win_rate"] < 40 and s["total_trades"] >= 2]
        if good:
            lines.append(f"  KEEP trading: {', '.join(good[:5])}")
        if bad:
            lines.append(f"  AVOID stocks: {', '.join(bad[:5])}")
        if not good and not bad:
            lines.append("  Not enough data yet. Keep trading to build feedback.")
    else:
        lines.append("  No historical data. Start trading to build AI recommendations.")
    lines.append("")
    lines.append("=" * 65)

    return "\n".join(lines)


def _render_intraday_eod_report(istate: dict):
    """Render the interactive intraday EOD report in the UI."""
    today = _now_ist().strftime("%Y-%m-%d")
    closed = istate.get("closed_trades", [])
    today_trades = [t for t in closed if t.get("date") == today]
    all_trades = closed

    total_pnl_today = sum(t["pnl"] for t in today_trades) if today_trades else 0
    total_fees_today = sum(t.get("fees", 0) for t in today_trades)
    total_pnl_all = sum(t["pnl"] for t in all_trades)
    n_today = len(today_trades)
    wins_today = sum(1 for t in today_trades if t["result"] == "WIN") if today_trades else 0
    losses_today = n_today - wins_today
    wr_today = wins_today / n_today * 100 if n_today else 0

    pnl_clr = GREEN if total_pnl_today >= 0 else RED

    # ── Header ───────────────────────────────────────────────────
    st.markdown(
        f"<div style='background:linear-gradient(135deg, rgba(255,165,0,0.12), rgba(0,0,0,0)); "
        f"border:1px solid rgba(255,165,0,0.3); border-radius:12px; padding:24px; margin-bottom:20px;'>"
        f"<h3 style='margin:0 0 16px 0'>\U0001f4cb Quick Trades Daily Report — {today}</h3>"
        f"<div style='display:grid; grid-template-columns:repeat(5,1fr); gap:14px;'>"
        f"  <div style='text-align:center;'>"
        f"    <div style='font-size:0.85em;color:#aaa'>Today's Trades</div>"
        f"    <div style='font-size:1.4em;font-weight:bold'>{n_today}</div>"
        f"  </div>"
        f"  <div style='text-align:center;'>"
        f"    <div style='font-size:0.85em;color:#aaa'>Win Rate</div>"
        f"    <div style='font-size:1.4em;font-weight:bold;color:{GREEN if wr_today>=50 else RED}'>{wr_today:.0f}%</div>"
        f"  </div>"
        f"  <div style='text-align:center;'>"
        f"    <div style='font-size:0.85em;color:#aaa'>Today's P&L</div>"
        f"    <div style='font-size:1.4em;font-weight:bold;color:{pnl_clr}'>"
        f"      {'+' if total_pnl_today>=0 else ''}₹{total_pnl_today:,.2f}</div>"
        f"  </div>"
        f"  <div style='text-align:center;'>"
        f"    <div style='font-size:0.85em;color:#aaa'>Fees Paid</div>"
        f"    <div style='font-size:1.4em;font-weight:bold'>₹{total_fees_today:,.2f}</div>"
        f"  </div>"
        f"  <div style='text-align:center;'>"
        f"    <div style='font-size:0.85em;color:#aaa'>All-time P&L</div>"
        f"    <div style='font-size:1.4em;font-weight:bold;color:{GREEN if total_pnl_all>=0 else RED}'>"
        f"      ₹{total_pnl_all:,.2f}</div>"
        f"  </div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    if not today_trades and not all_trades:
        st.info("No quick trades today. The bot will trade during the next market session.")
        return

    # ── Today's trades P&L chart ─────────────────────────────────
    if today_trades:
        st.markdown("##### Today's Trade Performance")
        t1, t2 = st.columns(2)
        with t1:
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                x=[t["ticker"] for t in today_trades],
                y=[t["pnl"] for t in today_trades],
                marker_color=[GREEN if t["pnl"] > 0 else RED for t in today_trades],
                text=[f"₹{t['pnl']:,.0f}" for t in today_trades],
                textposition="outside",
            ))
            fig_bar.add_hline(y=0, line_dash="dash", line_color=GREY, opacity=0.5)
            fig_bar.update_layout(
                title="Profit/Loss per Trade",
                yaxis_title="Profit/Loss (₹)",
                template="plotly_dark",
                height=350,
                margin=dict(t=40, b=30),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with t2:
            fig_pie = go.Figure()
            fig_pie.add_trace(go.Pie(
                labels=["Wins", "Losses"],
                values=[wins_today, losses_today],
                marker_colors=[GREEN, RED],
                hole=0.5,
                textinfo="label+value+percent",
            ))
            fig_pie.update_layout(
                title=f"Today's Win/Loss ({n_today} trades)",
                template="plotly_dark",
                height=350,
                margin=dict(t=40, b=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    # ── AI Learning / Feedback Section ───────────────────────────
    fb = _load_feedback()
    ticker_stats = fb.get("ticker_stats", {})
    if ticker_stats:
        st.markdown("##### \U0001f9e0 AI Learning — Stock Performance Feedback")
        st.caption(
            "The AI tracks every trade outcome. Stocks with high win rates get "
            "boosted in future scans, while losing stocks get penalised automatically."
        )

        fb_rows = []
        for tk, s in sorted(ticker_stats.items(), key=lambda x: x[1]["total_pnl"], reverse=True):
            adj = _get_ticker_score_adjustment(tk)
            status = "BOOSTED" if adj > 1.1 else ("PENALISED" if adj < 0.9 else "NEUTRAL")
            s_clr = GREEN if adj > 1.1 else (RED if adj < 0.9 else GREY)
            fb_rows.append({
                "Stock": tk,
                "Trades": s["total_trades"],
                "Win Rate": f"{s['win_rate']:.0f}%",
                "Total P&L": round(s["total_pnl"], 2),
                "Avg P&L %": round(s.get("avg_pnl_pct", 0), 2),
                "Consec Losses": s.get("consecutive_losses", 0),
                "Score Adj": f"{adj:.2f}x",
                "Status": status,
            })
        if fb_rows:
            fb_df = pd.DataFrame(fb_rows)
            st.dataframe(
                fb_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Total P&L": st.column_config.NumberColumn("Total P&L (₹)", format="₹%.2f"),
                    "Avg P&L %": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )

        # Recommendations
        good_stocks = [tk for tk, s in ticker_stats.items()
                       if s["win_rate"] >= 55 and s["total_trades"] >= 2]
        bad_stocks = [tk for tk, s in ticker_stats.items()
                      if s["win_rate"] < 40 and s["total_trades"] >= 2]

        rec1, rec2 = st.columns(2)
        with rec1:
            if good_stocks:
                st.markdown(
                    f"<div style='background:rgba(0,200,83,0.08);border:1px solid {GREEN};"
                    f"border-radius:8px;padding:12px;'>"
                    f"\u2705 <b>Keep Trading (High Win Rate):</b><br>"
                    f"{'  '.join(good_stocks[:8])}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("Not enough data for recommendations yet.")
        with rec2:
            if bad_stocks:
                st.markdown(
                    f"<div style='background:rgba(255,82,82,0.08);border:1px solid {RED};"
                    f"border-radius:8px;padding:12px;'>"
                    f"\u26d4 <b>Avoid (Low Win Rate):</b><br>"
                    f"{'  '.join(bad_stocks[:8])}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption("No stocks to avoid yet.")

    # ── Downloadable Report ──────────────────────────────────────
    st.markdown("---")
    report_text = _generate_intraday_eod_report(istate)
    st.download_button(
        label="\U0001f4e5 Download Quick Trades Report (.txt)",
        data=report_text,
        file_name=f"intraday_report_{today.replace('-','')}.txt",
        mime="text/plain",
        use_container_width=True,
    )

    # Show report preview
    with st.expander("\U0001f4c4 Report Preview", expanded=False):
        st.code(report_text, language="text")


def page_intraday_trading():
    """Render the Intraday Paper Trading sub-page."""

    st.markdown(
        "<div style='background:linear-gradient(135deg, rgba(255,165,0,0.1), rgba(0,0,0,0)); "
        "border:1px solid rgba(255,165,0,0.3); border-radius:10px; padding:14px 20px; margin-bottom:16px;'>"
        "<b>\u26a1 Quick Trading Mode</b> — Buy and sell stocks within the same day. "
        "All stocks are automatically sold at <b>3:15 PM IST</b> before market closes. "
        "Uses 5-minute price predictions to find buying opportunities.</div>",
        unsafe_allow_html=True,
    )

    # ── Load intraday state ──────────────────────────────────────────
    istate = _load_intraday_state()
    istate = _intraday_reset_day(istate)

    # ── Market check ─────────────────────────────────────────────────
    is_open, status_text, market_state = _is_market_open()

    # ── Show EOD report when market is closed ────────────────────────
    if not is_open:
        _render_intraday_eod_report(istate)
        st.markdown("---")

    # ── Controls row ─────────────────────────────────────────────────
    ic1, ic2, ic3, ic4 = st.columns(4)
    with ic1:
        intra_capital = st.number_input(
            "Intraday Capital (₹)", min_value=10000, max_value=10_000_000,
            value=int(istate["capital"]), step=10000, key="intra_capital",
        )
        if intra_capital != istate["capital"] and not istate["positions"]:
            istate["capital"] = float(intra_capital)
            istate["cash"] = float(intra_capital)
            _save_intraday_state(istate)
    with ic2:
        intra_alloc = st.slider("% of capital per stock", 5, 30,
                                  value=int(istate.get("alloc_pct", 0.10) * 100), step=5,
                                  key="intra_alloc",
                                  help="How much of your virtual money to invest in each stock.") / 100
        if intra_alloc != istate.get("alloc_pct", 0.10):
            istate["alloc_pct"] = intra_alloc
            _save_intraday_state(istate)
    with ic3:
        profit_target = st.number_input(
            "Fallback profit % (AI overrides)", min_value=0.1, max_value=10.0,
            value=float(istate.get("profit_target", 1.0)), step=0.1, key="intra_tp",
            help="Default TP% — AI sets a smarter per-stock target based on each stock's volatility (ATR) and signal strength.",
        )
        if profit_target != istate.get("profit_target", 1.0):
            istate["profit_target"] = profit_target
            _save_intraday_state(istate)
    with ic4:
        stop_loss = st.number_input(
            "Fallback stop-loss % (AI overrides)", min_value=0.1, max_value=10.0,
            value=float(istate.get("stop_loss", 0.5)), step=0.1, key="intra_sl",
            help="Default SL% — AI sets a smarter per-stock stop based on each stock's volatility (ATR).",
        )
        if stop_loss != istate.get("stop_loss", 0.5):
            istate["stop_loss"] = stop_loss
            _save_intraday_state(istate)

    reset_col, _, _ = st.columns([1, 2, 1])
    with reset_col:
        if st.button("\U0001f5d1 Reset Intraday", key="intra_reset", use_container_width=True):
            istate = {
                "capital": float(intra_capital),
                "cash": float(intra_capital),
                "positions": {},
                "closed_trades": [],
                "today_log": [],
                "today_date": _now_ist().strftime("%Y-%m-%d"),
                "trade_counter": 0,
            }
            _save_intraday_state(istate)
            st.rerun()

    st.markdown("---")

    # ═════════════════════════════════════════════════════════════════
    #  INTRADAY AUTO-PILOT
    # ═════════════════════════════════════════════════════════════════
    st.subheader("\U0001f916 Intraday Auto-Pilot")

    iap1, iap2 = st.columns([2, 3])
    with iap1:
        intra_auto_on = st.toggle(
            "\u26a1 Enable Intraday Auto-Trade",
            value=istate.get("auto_enabled", False),
            key="intra_auto_toggle",
            help="When ON, scans every 5 min during market hours, buys signals, "
                 "checks TP/SL/trailing stops, and auto-squares-off at 3:15 PM.",
        )
        if intra_auto_on != istate.get("auto_enabled", False):
            istate["auto_enabled"] = intra_auto_on
            _save_intraday_state(istate)
    with iap2:
        last_iscan = istate.get("last_auto_scan", None)
        if intra_auto_on:
            st.markdown(
                f"<div style='background:rgba(255,165,0,0.08); border:1px solid orange; "
                f"border-radius:10px; padding:12px 16px;'>"
                f"\U0001f7e2 <b>Quick Trades Auto-Pilot ACTIVE</b><br>"
                f"<span style='font-size:0.85em;color:#aaa;'>"
                f"Scans every 5 min &bull; AI sets TP/SL per stock (fallback: {profit_target}%/{stop_loss}%)<br>"
                f"All stocks sold by 3:15 PM &bull; Last: {last_iscan or 'Not yet'}</span></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div style='background:rgba(255,255,255,0.03); border:1px solid {GREY}; "
                f"border-radius:10px; padding:12px 16px;'>"
                f"\U0001f534 <b>Quick Trades Auto-Pilot OFF</b><br>"
                f"<span style='font-size:0.85em;color:#aaa;'>"
                f"Turn on to start automatic quick trading.</span></div>",
                unsafe_allow_html=True,
            )

    # Save intraday watchlist for auto-engine to use
    from config import DEFAULT_UNIVERSE
    saved_intra_wl = istate.get("watchlist", DEFAULT_UNIVERSE[:5]) or DEFAULT_UNIVERSE[:5]
    intra_display_options = _build_options(NSE_ALL_STOCKS, extra=saved_intra_wl)
    intra_default_displays = [d for d in _tickers_to_displays(saved_intra_wl) if d in intra_display_options]
    intra_selected_displays = st.multiselect(
        "\U0001f50d Quick Trades Watchlist — search by name or ticker",
        intra_display_options,
        default=intra_default_displays,
        key="intra_watchlist",
        help="Type company name (Reliance, SBI) or ticker to search & add stocks",
    )
    intra_wl = _displays_to_tickers(intra_selected_displays)
    if sorted(intra_wl) != sorted(istate.get("watchlist", [])):
        istate["watchlist"] = intra_wl
        _save_intraday_state(istate)

    # ── Intraday auto-pilot status (actual trading runs in background thread) ──
    if intra_auto_on:
        @st.fragment(run_every=AUTO_SCAN_INTERVAL_TD)
        def _intraday_auto_status():
            _is = _load_intraday_state()
            last = _is.get("last_auto_scan", "Not yet")
            recent = _is.get("today_log", [])[-3:]  # last 3 log entries
            if recent:
                msgs_html = "<br>".join(
                    f"&bull; <span style='color:#888'>{e.get('ts','')}</span> "
                    f"<b>[{e.get('action','')}]</b> {e.get('detail','')}"
                    for e in reversed(recent)
                )
                st.markdown(
                    f"<div style='background:rgba(255,165,0,0.06); border-left:4px solid orange; "
                    f"padding:10px 14px; border-radius:6px; margin:6px 0;'>"
                    f"\U0001f916 <b>Quick Trades Latest</b> "
                    f"(last scan: {last})<br>{msgs_html}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div style='font-size:0.8em; color:#666; margin:4px 0;'>"
                    f"\U0001f916 Quick trades auto-pilot running in background — last scan: {last}</div>",
                    unsafe_allow_html=True,
                )

        _intraday_auto_status()

    st.markdown("---")

    # ═════════════════════════════════════════════════════════════════
    #  MANUAL INTRADAY SCAN & TRADE
    # ═════════════════════════════════════════════════════════════════
    st.subheader("\u26a1 Quick Trade Scanner")

    b1, b2, b3 = st.columns(3)
    run_intra_scan = b1.button("\U0001f680 Scan + Auto-Trade", type="primary",
                               key="intra_scan_trade", use_container_width=True)
    run_intra_only = b2.button("\U0001f50e Scan Only", key="intra_scan_only", use_container_width=True)
    run_check_exits = b3.button("\U0001f534 Check if stocks should be sold", key="intra_check_exits",
                                use_container_width=True)

    # ── Check exits (profit target / stop loss / square-off) ─────────
    if run_check_exits or run_intra_scan:
        if istate["positions"]:
            with st.spinner("Checking positions for exits..."):
                exit_msgs = _intraday_check_exits(istate, profit_target, stop_loss)
            if exit_msgs:
                st.markdown("##### Auto-Sells Triggered")
                for msg in exit_msgs:
                    st.warning(f"\U0001f534 {msg}")
                istate = _load_intraday_state()  # reload after sells
            elif run_check_exits:
                st.info("All stocks look fine — no need to sell yet.")

    # ── Scan ─────────────────────────────────────────────────────────
    if run_intra_scan or run_intra_only:
        if not intra_wl:
            st.error("Select at least one stock!")
        elif not is_open:
            st.warning("Market is closed. Intraday predictions need live market data.")
        else:
            with st.spinner(f"Running 5-min predictions on {len(intra_wl)} stocks..."):
                scan = _intraday_scan(intra_wl)

            if not scan:
                st.warning("No valid predictions. Check your internet connection and try again.")
            else:
                st.markdown("##### 5-Min Prediction Results")
                for r in scan:
                    sig = r["signal"]
                    clr = GREEN if sig == "BUY" else (RED if sig == "SHORT" else GREY)
                    chg = r["change_pct"]
                    chg_clr = GREEN if chg >= 0 else RED
                    arrow = "▲" if chg >= 0 else "▼"
                    in_pos = r["ticker"] in istate["positions"]
                    badge = (
                        f"<span style='background:{BLUE};color:#fff;padding:2px 8px;"
                        f"border-radius:4px;font-size:0.8em'>HOLDING</span>"
                        if in_pos else ""
                    )
                    # Show AI-computed dynamic levels
                    atr_val = r.get("atr_pct", 0.3)
                    is_choppy = r.get("is_choppy", False)
                    choppy_badge = ("<span style='background:#FF6600;color:#fff;padding:2px 6px;"
                                    "border-radius:4px;font-size:0.75em'>CHOPPY</span> " if is_choppy else "")
                    # Preview what TP/SL would be
                    dir_a = r.get("dir_accuracy", 50)
                    acc_mult = max(0.8, min(1.5, dir_a / 55.0))
                    preview_tp = max(0.3, atr_val * 2.0 * acc_mult)
                    preview_sl = max(0.2, atr_val * 1.0)
                    st.markdown(
                        f"<div style='display:flex; align-items:center; justify-content:space-between; "
                        f"padding:10px 16px; margin:4px 0; background:rgba(255,255,255,0.03); "
                        f"border-radius:8px; border-left:4px solid {clr};'>"
                        f"<div><b>{r['ticker']}</b> {badge} {choppy_badge}</div>"
                        f"<div>₹{r['price']:,.2f}</div>"
                        f"<div>Pred: ₹{r['predicted_price']:,.2f} "
                        f"<span style='color:{chg_clr}'>{arrow} {chg:+.3f}%</span></div>"
                        f"<div>Dir Acc: {r['dir_accuracy']:.0f}%</div>"
                        f"<div style='font-size:0.8em;color:#aaa'>ATR:{atr_val:.2f}% "
                        f"TP:{preview_tp:.2f}% SL:{preview_sl:.2f}%</div>"
                        f"<div><span style='background:{clr};color:#fff;padding:3px 14px;"
                        f"border-radius:4px;font-weight:bold'>{sig}</span></div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                # Auto-trade
                if run_intra_scan and not run_intra_only:
                    msgs = []
                    for r in scan:
                        if r["signal"] == "BUY" and r["ticker"] not in istate["positions"]:
                            msg = _intraday_buy(istate, r["ticker"], r["price"], intra_alloc,
                                               atr_pct=r.get("atr_pct", 0.3),
                                               dir_acc=r.get("dir_accuracy", 50.0))
                            msgs.append(("\U0001f7e2", msg))
                    if msgs:
                        st.markdown("##### Trades Executed")
                        for icon, msg in msgs:
                            st.success(f"{icon} {msg}")
                    else:
                        st.info("No BUY signals or already positioned.")

    st.markdown("---")

    # ═════════════════════════════════════════════════════════════════
    #  INTRADAY PORTFOLIO
    # ═════════════════════════════════════════════════════════════════
    positions = istate["positions"]
    closed = istate["closed_trades"]

    # ── KPI Row ──────────────────────────────────────────────────────
    st.subheader("\U0001f4bc Intraday Portfolio")

    today_trades = [t for t in closed if t.get("date") == _now_ist().strftime("%Y-%m-%d")]
    today_pnl = sum(t["pnl"] for t in today_trades)
    total_pnl = sum(t["pnl"] for t in closed)

    # live valuation
    invested = sum(p["cost"] for p in positions.values())
    mkt_val = 0
    live_px = {}
    for t in positions:
        q = load_live_quote(t)
        px = q.get("price") or q.get("close") or positions[t]["entry_price"]
        live_px[t] = px
        mkt_val += positions[t]["shares"] * px
    unrealised = mkt_val - invested
    total_value = istate["cash"] + mkt_val

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Capital", f"₹{istate['capital']:,.0f}")
    k2.metric("Cash", f"₹{istate['cash']:,.0f}")
    k3.metric("Paper Gain/Loss", f"₹{unrealised:,.0f}",
              delta=f"₹{unrealised:+,.0f}",
              delta_color="normal" if unrealised >= 0 else "inverse",
              help="Profit or loss on stocks you still hold")
    k4.metric("Today's Profit/Loss", f"₹{today_pnl:,.0f}",
              delta=f"{len(today_trades)} trades", delta_color="off")
    k5.metric("Locked-in Profit/Loss", f"₹{total_pnl:,.0f}",
              delta=f"₹{total_pnl:+,.0f}",
              delta_color="normal" if total_pnl >= 0 else "inverse",
              help="Profit from stocks you already sold")
    k6.metric("Stocks Held", len(positions))

    # ── Stocks You Own ───────────────────────────────────────────────
    if positions:
        st.markdown("##### Stocks You Own Right Now")
        pos_rows = []
        for ticker, p in positions.items():
            cp = live_px.get(ticker, p["entry_price"])
            mv = p["shares"] * cp
            pnl = mv - p["cost"]
            pnl_pct = (cp - p["entry_price"]) / p["entry_price"] * 100
            # Dynamic TP/SL per position (AI-computed at buy time)
            dyn_tp = p.get("dynamic_tp")
            dyn_sl = p.get("dynamic_sl")
            dyn_trail = p.get("dynamic_trail")
            row = {
                "Ticker": ticker,
                "Qty": p["shares"],
                "Entry ₹": p["entry_price"],
                "Entry Time": p["entry_time"],
                "Current ₹": round(cp, 2),
                "P&L (₹)": round(pnl, 2),
                "P&L (%)": round(pnl_pct, 2),
            }
            if dyn_tp is not None:
                row["TP%"] = round(dyn_tp, 2)
                row["SL%"] = round(dyn_sl, 2)
                row["Trail%"] = round(dyn_trail, 2)
            else:
                row["TP%"] = "global"
                row["SL%"] = "global"
                row["Trail%"] = "global"
            pos_rows.append(row)
        df_pos = pd.DataFrame(pos_rows)
        col_cfg = {
            "Entry ₹": st.column_config.NumberColumn(format="₹%.2f"),
            "Current ₹": st.column_config.NumberColumn(format="₹%.2f"),
            "P&L (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "P&L (%)": st.column_config.NumberColumn(format="%.2f%%"),
        }
        # Only add numeric format if all values are numeric (not "global")
        if dyn_tp is not None:
            col_cfg["TP%"] = st.column_config.NumberColumn(format="%.2f%%")
            col_cfg["SL%"] = st.column_config.NumberColumn(format="%.2f%%")
            col_cfg["Trail%"] = st.column_config.NumberColumn(format="%.2f%%")
        st.dataframe(
            df_pos,
            use_container_width=True,
            hide_index=True,
            column_config=col_cfg,
        )

        # Manual sell
        sell_cols = st.columns(min(len(positions), 4))
        for i, (ticker, p) in enumerate(positions.items()):
            cp = live_px.get(ticker, p["entry_price"])
            pnl = p["shares"] * cp - p["cost"]
            clr = GREEN if pnl >= 0 else RED
            with sell_cols[i % len(sell_cols)]:
                # Show dynamic TP/SL if available
                tp_info = ""
                dtp = p.get("dynamic_tp")
                dsl = p.get("dynamic_sl")
                if dtp is not None:
                    tp_price = p["entry_price"] * (1 + dtp / 100)
                    sl_price = p["entry_price"] * (1 - dsl / 100)
                    tp_info = (f"<br><span style='font-size:0.75em;color:#aaa'>"
                               f"TP ₹{tp_price:,.1f} | SL ₹{sl_price:,.1f}</span>")
                st.markdown(
                    f"<div style='text-align:center;padding:6px;border:1px solid {clr};"
                    f"border-radius:8px;margin-bottom:4px'>"
                    f"<b>{ticker}</b><br>"
                    f"<span style='color:{clr}'>{'+' if pnl>=0 else ''}₹{pnl:,.0f}</span>"
                    f"{tp_info}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button(f"Exit {ticker}", key=f"intra_sell_{ticker}", use_container_width=True):
                    msg = _intraday_sell(istate, ticker, cp, "MANUAL")
                    st.success(msg)
                    st.rerun()

    st.markdown("---")

    # ── Today's Activity Log ─────────────────────────────────────────
    today_log = istate.get("today_log", [])
    if today_log:
        st.markdown("##### Today's Activity Log")
        for entry in reversed(today_log):
            act = entry["action"]
            clr = GREEN if "BUY" in act else (RED if "SELL" in act else GREY)
            st.markdown(
                f"<div style='padding:4px 12px; margin:2px 0; border-left:3px solid {clr}; "
                f"font-size:0.9em;'>"
                f"<span style='color:#888'>{entry['time']}</span> "
                f"<b style='color:{clr}'>{act}</b> "
                f"{entry['ticker']} — {entry['detail']}"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Closed Intraday Trades ───────────────────────────────────────
    st.subheader("\U0001f4c8 Intraday Trade History")

    if closed:
        ct_df = pd.DataFrame(closed)
        n = len(ct_df)
        wins = int((ct_df["pnl"] > 0).sum())
        losses = n - wins
        wr = wins / n * 100 if n else 0
        total_closed = ct_df["pnl"].sum()
        avg_ret = ct_df["pnl_pct"].mean()
        best = ct_df["pnl_pct"].max()
        worst = ct_df["pnl_pct"].min()

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Trades", n, delta=f"{wins}W / {losses}L", delta_color="off")
        m2.metric("Win Rate", f"{wr:.1f}%")
        m3.metric("Total P&L", f"₹{total_closed:,.0f}",
                  delta_color="normal" if total_closed >= 0 else "inverse")
        m4.metric("Best Trade", f"{best:+.2f}%")
        m5.metric("Worst Trade", f"{worst:+.2f}%")

        # P&L by exit reason
        if "exit_reason" in ct_df.columns:
            reason_grp = ct_df.groupby("exit_reason").agg(
                count=("pnl", "size"),
                total_pnl=("pnl", "sum"),
            ).reset_index()
            rc1, rc2 = st.columns(2)
            with rc1:
                fig_reason = go.Figure()
                fig_reason.add_trace(go.Bar(
                    x=reason_grp["exit_reason"],
                    y=reason_grp["total_pnl"],
                    marker_color=[GREEN if v > 0 else RED for v in reason_grp["total_pnl"]],
                    text=[f"₹{v:,.0f}" for v in reason_grp["total_pnl"]],
                    textposition="auto",
                ))
                fig_reason.update_layout(
                    title="Profit/Loss by Sell Reason",
                    yaxis_title="Profit/Loss (₹)",
                    template="plotly_dark",
                    height=300,
                    margin=dict(t=40, b=30),
                )
                st.plotly_chart(fig_reason, use_container_width=True)
            with rc2:
                fig_pie = go.Figure()
                fig_pie.add_trace(go.Pie(
                    labels=["Wins", "Losses"],
                    values=[wins, losses],
                    marker_colors=[GREEN, RED],
                    hole=0.5,
                    textinfo="label+value+percent",
                ))
                fig_pie.update_layout(
                    title="Win/Loss",
                    template="plotly_dark",
                    height=300,
                    margin=dict(t=40, b=10),
                )
                st.plotly_chart(fig_pie, use_container_width=True)

        # Trade table
        display = ["date", "ticker", "shares", "entry_price", "entry_time",
                    "exit_price", "exit_time", "pnl", "pnl_pct", "exit_reason", "result"]
        display = [c for c in display if c in ct_df.columns]
        st.dataframe(
            ct_df[display].iloc[::-1],
            use_container_width=True,
            hide_index=True,
            column_config={
                "ticker": "Stock",
                "shares": "Qty",
                "entry_price": st.column_config.NumberColumn("Buy ₹", format="₹%.2f"),
                "exit_price": st.column_config.NumberColumn("Sell ₹", format="₹%.2f"),
                "pnl": st.column_config.NumberColumn("Profit/Loss (₹)", format="₹%.2f"),
                "pnl_pct": st.column_config.NumberColumn("Profit/Loss (%)", format="%.2f%%"),
                "exit_reason": "Sell Reason",
                "result": "Result",
            },
        )
    else:
        st.info("No quick trades yet. Scan stocks during market hours to start.")


# ──────────────────────────────────────────────────────────────────────
#  AI STOCK DISCOVERY — find the best stocks to trade automatically
# ──────────────────────────────────────────────────────────────────────

def _render_stock_discovery(state: dict):
    """Render the AI Stock Discovery tab — scans stocks and
    presents the top picks for Swing & Intraday with one-click add."""

    st.markdown(
        "<div style='background:linear-gradient(135deg, rgba(41,121,255,0.12), rgba(0,200,83,0.08)); "
        "border:1px solid rgba(41,121,255,0.3); border-radius:12px; padding:16px 22px; margin-bottom:18px;'>"
        "<b style='font-size:1.15em'>\U0001f50d AI Stock Discovery</b><br>"
        "<span style='color:#bbb;'>Not sure which stocks to trade? The AI scans stocks "
        "and ranks the best opportunities. Click <b>Full Auto</b> to discover, add to "
        "watchlists, and start auto-trading — all in one click!</span></div>",
        unsafe_allow_html=True,
    )

    # ═════════════════════════════════════════════════════════════
    #  FULL AUTO — one click does everything
    # ═════════════════════════════════════════════════════════════
    st.markdown("### \U0001f916 Full Auto Mode")
    st.markdown(
        "<span style='color:#aaa;font-size:0.9em;'>"
        "One click: Check which sectors are hottest today → Pick stocks from those sectors → "
        "Find best AI signals → Add to Buy &amp; Hold and Quick Trades watchlists → Enable auto-trading.</span>",
        unsafe_allow_html=True,
    )

    fa1, fa2 = st.columns([1, 2])
    with fa1:
        run_full_auto = st.button(
            "\U0001f680 Full Auto — Discover & Start Trading",
            type="primary",
            use_container_width=True,
            key="run_full_auto",
        )

    # Show last discovery results
    cache = _load_discovery_cache()
    with fa2:
        if cache:
            ts = cache.get("timestamp", "Never")
            sw_added = cache.get("swing_added", [])
            in_added = cache.get("intra_added", [])
            strategy = cache.get("strategy", "")
            top_secs = cache.get("top_sectors", [])
            sector_badge = (
                f"<br>\U0001f3af Sectors: <b>{', '.join(top_secs)}</b>"
                if top_secs else ""
            )
            st.markdown(
                f"<div style='font-size:0.85em; color:#aaa; padding:8px;'>"
                f"Last discovery: <b>{ts}</b>{sector_badge}<br>"
                f"Strategy: {strategy}<br>"
                f"Buy & Hold: {len(sw_added)} stocks added &bull; "
                f"Quick Trades: {len(in_added)} stocks added</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("No previous discovery. Click Full Auto to start.")

    if run_full_auto:
        st.markdown("---")
        pbar = st.progress(0, text="Starting AI discovery...")
        summary = _auto_discover_and_populate(progress_bar=pbar)
        pbar.empty()

        # Reload state after auto-populate
        state = _load_paper_state()
        st.session_state.paper_state = state

        # ── Show results ─────────────────────────────────────────
        sw_added = summary.get("swing_added", [])
        in_added = summary.get("intra_added", [])
        errors = summary.get("errors", [])
        top_secs = summary.get("top_sectors", [])
        strategy = summary.get("strategy", "")

        # Sector info banner
        sector_html = ""
        if top_secs:
            sector_html = (
                f"\U0001f3af <b>Top sectors today:</b> {', '.join(top_secs)}<br>"
                f"<span style='font-size:0.85em;color:#888;'>Focused on stocks from these sectors first.</span><br><br>"
            )
        else:
            sector_html = (
                f"\U0001f50d <b>Scanned all top stocks</b> (sector data unavailable)<br><br>"
            )

        # Success banner
        st.markdown(
            f"<div style='background:rgba(0,200,83,0.1); border:2px solid {GREEN}; "
            f"border-radius:12px; padding:16px 22px; margin:10px 0;'>"
            f"<b style='font-size:1.15em'>\u2705 Auto-Discovery Complete!</b><br><br>"
            + sector_html
            + f"\U0001f4c8 <b>Buy & Hold Watchlist:</b> {len(sw_added)} stocks added "
            + (f"({', '.join(sw_added[:5])}{'...' if len(sw_added) > 5 else ''})" if sw_added else "(no BUY signals found)")
            + f"<br>\u26a1 <b>Quick Trades Watchlist:</b> {len(in_added)} stocks added "
            + (f"({', '.join(in_added[:5])}{'...' if len(in_added) > 5 else ''})" if in_added else
               "(market closed or no BUY signals)")
            + f"<br><br>\U0001f916 <b>Auto-trading enabled</b> on both Buy & Hold and Quick Trades tabs!"
            + f"<br><span style='font-size:0.85em;color:#888;'>Just keep this browser tab open — "
            + f"the bot will scan & trade every 5 minutes automatically.</span>"
            + f"</div>",
            unsafe_allow_html=True,
        )

        if errors:
            for err in errors:
                st.error(f"Error: {err}")

        # Show discovered picks
        swing_picks = summary.get("swing_picks", [])
        intra_picks = summary.get("intra_picks", [])

        if swing_picks:
            st.markdown(f"#### \U0001f4c8 Top Swing Picks")
            _render_discovery_table(swing_picks, "swing", state)

        if intra_picks:
            st.markdown(f"#### \u26a1 Top Intraday Picks")
            _render_discovery_table(intra_picks, "intraday", state)

    st.markdown("---")

    # ═════════════════════════════════════════════════════════════
    #  MANUAL DISCOVERY (optional, for advanced users)
    # ═════════════════════════════════════════════════════════════
    with st.expander("\U0001f527 Find More Stocks (Advanced)", expanded=False):
        dc1, dc2, dc3, dc4 = st.columns([2, 1, 1, 1])
        with dc1:
            discover_mode = st.radio(
                "What to look for",
                ["Buy & Hold (Multi-day)", "Quick Trades (Same-day)", "Both"],
                horizontal=True,
                key="discover_mode",
            )
        with dc2:
            scan_scope = st.radio(
                "How many stocks to scan",
                ["Quick (30 stocks)", "Full (170+ stocks)"],
                key="discover_scope",
            )
        with dc3:
            top_n = st.number_input("Show top", min_value=5, max_value=30,
                                    value=10, step=5, key="discover_topn")
        with dc4:
            st.markdown("<br>", unsafe_allow_html=True)
            run_discover = st.button(
                "\U0001f680 Find Stocks",
                use_container_width=True,
                key="run_discover",
            )

        scan_universe = QUICK_SCAN_STOCKS if "Quick" in scan_scope else NSE_ALL_STOCKS

        if run_discover:
            if discover_mode in ("Buy & Hold (Multi-day)", "Both"):
                pbar = st.progress(0, text="Scanning stocks for buy & hold...")
                swing_picks = _discover_top_stocks(scan_universe, top_n, "swing",
                                                   progress_bar=pbar)
                pbar.empty()
                if swing_picks:
                    st.markdown(f"### \U0001f4c8 Top {len(swing_picks)} Buy & Hold Picks")
                    _render_discovery_table(swing_picks, "swing", state)
                else:
                    st.warning("No buy & hold opportunities found.")

            if discover_mode in ("Quick Trades (Same-day)", "Both"):
                is_open, _, _ = _is_market_open()
                if not is_open:
                    st.warning("Market is closed — quick trades need live price data.")
                else:
                    pbar2 = st.progress(0, text="Scanning for quick trade stocks...")
                    intra_picks = _discover_top_stocks(scan_universe, top_n, "intraday",
                                                        progress_bar=pbar2)
                    pbar2.empty()
                    if intra_picks:
                        st.markdown(f"### \u26a1 Top {len(intra_picks)} Quick Trade Picks")
                        _render_discovery_table(intra_picks, "intraday", state)
                    else:
                        st.warning("No quick trade opportunities found.")

    st.markdown("---")

    # ── Current watchlists display ───────────────────────────────
    st.markdown("### \U0001f4cb Current Watchlists")
    qs1, qs2 = st.columns(2)
    swing_wl = state.get("watchlist", [])
    istate = _load_intraday_state()
    intra_wl = istate.get("watchlist", [])

    with qs1:
        st.markdown(
            f"**Buy & Hold Watchlist** ({len(swing_wl)} stocks)<br>"
            + (" ".join(
                f"<span style='display:inline-block;background:{BLUE};color:#fff;"
                f"padding:2px 10px;border-radius:12px;margin:2px;font-size:0.85em'>{t}</span>"
                for t in swing_wl
            ) if swing_wl else "<span style='color:#888'>Empty — discover stocks above</span>"),
            unsafe_allow_html=True,
        )
    with qs2:
        st.markdown(
            f"**Quick Trades Watchlist** ({len(intra_wl)} stocks)<br>"
            + (" ".join(
                f"<span style='display:inline-block;background:orange;color:#000;"
                f"padding:2px 10px;border-radius:12px;margin:2px;font-size:0.85em'>{t}</span>"
                for t in intra_wl
            ) if intra_wl else "<span style='color:#888'>Empty — discover stocks above</span>"),
            unsafe_allow_html=True,
        )


def _render_discovery_table(picks: list, mode: str, state: dict):
    """Render a discovery results table with one-click add-to-watchlist."""

    # Pre-load watchlists once (avoid repeated file reads inside loop)
    _cached_swing_wl = state.get("watchlist", [])
    _cached_istate = _load_intraday_state()
    _cached_intra_wl = _cached_istate.get("watchlist", [])

    # Build display cards
    for i, pick in enumerate(picks):
        ticker = pick["ticker"]
        price = pick["price"]
        score = pick["score"]
        signal = pick.get("signal", "HOLD")
        sig_clr = GREEN if signal == "BUY" else (GOLD if signal in ("WEAK BUY",) else GREY)

        # Mode-specific details
        if mode == "swing":
            prob = pick.get("probability", 0)
            rr = pick.get("risk_reward", 0)
            conf = pick.get("confidence", "low")
            chg = pick.get("change_pct", 0)
            chg_clr = GREEN if chg >= 0 else RED
            rr_clr = GREEN if rr >= 2 else (GOLD if rr >= 1.5 else RED)
            detail_html = (
                f"<span>Chance of Rise: <b>{prob:.1%}</b></span>"
                f"<span style='margin-left:16px'>Reward/Risk <span style='color:{rr_clr}'>"
                f"<b>{rr:.1f}x</b></span></span>"
                f"<span style='margin-left:16px'>Confidence: <b>{conf.upper()}</b></span>"
                f"<span style='margin-left:16px;color:{chg_clr}'>"
                f"{'▲' if chg>=0 else '▼'} {chg:+.2f}%</span>"
            )
        else:
            pred_px = pick.get("predicted_price", 0)
            chg = pick.get("change_pct", 0)
            dir_acc = pick.get("dir_accuracy", 0)
            chg_clr = GREEN if chg >= 0 else RED
            detail_html = (
                f"<span>Predicted Price: ₹{pred_px:,.2f}</span>"
                f"<span style='margin-left:16px;color:{chg_clr}'>"
                f"{'▲' if chg>=0 else '▼'} {chg:+.3f}%</span>"
                f"<span style='margin-left:16px'>Prediction Accuracy: <b>{dir_acc:.0f}%</b></span>"
            )

        # Rank badge colour
        if i < 3:
            rank_bg = GREEN
        elif i < 6:
            rank_bg = BLUE
        else:
            rank_bg = GREY

        # Check if already in watchlist (uses pre-loaded data)
        in_swing = ticker in _cached_swing_wl
        in_intra = ticker in _cached_intra_wl

        # Card
        st.markdown(
            f"<div style='display:flex; align-items:center; justify-content:space-between; "
            f"padding:12px 18px; margin:5px 0; background:rgba(255,255,255,0.03); "
            f"border-radius:10px; border-left:4px solid {sig_clr};'>"
            f"<div style='display:flex;align-items:center;gap:12px;'>"
            f"<span style='background:{rank_bg};color:#fff;padding:4px 10px;border-radius:50%;"
            f"font-weight:bold;font-size:0.9em;min-width:28px;text-align:center'>#{i+1}</span>"
            f"<div>"
            f"<b style='font-size:1.1em'>{ticker}</b>"
            f"<span style='margin-left:10px;font-size:1.05em'>₹{price:,.2f}</span>"
            f"<span style='margin-left:12px;background:{sig_clr};color:#fff;padding:2px 10px;"
            f"border-radius:4px;font-size:0.85em;font-weight:bold'>{signal}</span>"
            + (f"<span style='margin-left:8px;background:{BLUE};color:#fff;padding:2px 6px;"
               f"border-radius:4px;font-size:0.75em'>IN WATCHLIST</span>" if in_swing else "")
            + (f"<span style='margin-left:8px;background:orange;color:#000;padding:2px 6px;"
               f"border-radius:4px;font-size:0.75em'>IN QUICK TRADES</span>" if in_intra else "")
            + f"</div></div>"
            f"<div style='font-size:0.9em'>{detail_html}</div>"
            f"<div style='font-size:0.85em;color:#888'>AI Score: <b>{score:.2f}</b></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("")

    # ── Bulk add buttons ─────────────────────────────────────────
    buy_tickers = [p["ticker"] for p in picks if p.get("signal") in ("BUY", "WEAK BUY")]
    all_tickers = [p["ticker"] for p in picks]

    ba1, ba2, ba3, ba4 = st.columns(4)

    prefix = "sw" if mode == "swing" else "id"

    with ba1:
        if st.button(
            f"\U0001f4c8 Add BUY signals to Buy & Hold ({len(buy_tickers)})",
            key=f"disc_{prefix}_add_buys_swing",
            use_container_width=True,
            disabled=len(buy_tickers) == 0,
        ):
            _add_to_swing_watchlist(state, buy_tickers)
            st.success(f"Added {len(buy_tickers)} stocks to Buy & Hold watchlist!")
            st.rerun()

    with ba2:
        if st.button(
            f"\u26a1 Add BUY signals to Quick Trades ({len(buy_tickers)})",
            key=f"disc_{prefix}_add_buys_intra",
            use_container_width=True,
            disabled=len(buy_tickers) == 0,
        ):
            _add_to_intraday_watchlist(buy_tickers)
            st.success(f"Added {len(buy_tickers)} stocks to Quick Trades watchlist!")
            st.rerun()

    with ba3:
        if st.button(
            f"\U0001f4c8 Add ALL top {len(all_tickers)} to Buy & Hold",
            key=f"disc_{prefix}_add_all_swing",
            use_container_width=True,
        ):
            _add_to_swing_watchlist(state, all_tickers)
            st.success(f"Added {len(all_tickers)} stocks to Buy & Hold watchlist!")
            st.rerun()

    with ba4:
        if st.button(
            f"\u26a1 Add ALL top {len(all_tickers)} to Quick Trades",
            key=f"disc_{prefix}_add_all_intra",
            use_container_width=True,
        ):
            _add_to_intraday_watchlist(all_tickers)
            st.success(f"Added {len(all_tickers)} stocks to Quick Trades watchlist!")
            st.rerun()


def _add_to_swing_watchlist(state: dict, tickers: list):
    """Replace swing watchlist with fresh tickers (stale ones are removed daily)."""
    # Replace instead of merge — prevents unbounded growth of stale tickers
    state["watchlist"] = list(dict.fromkeys(tickers))  # dedup, preserve order
    _save_paper_state(state)


def _add_to_intraday_watchlist(tickers: list):
    """Add tickers to the intraday watchlist (persisted)."""
    istate = _load_intraday_state()
    current = istate.get("watchlist", [])
    merged = list(dict.fromkeys(current + tickers))
    istate["watchlist"] = merged
    _save_intraday_state(istate)


def page_bot_trading():
    st.title("\U0001f916 Practice Trading Bot")
    st.markdown(
        "**Virtual money trading simulator** — the AI scans stocks, picks the best ones, "
        "and tracks every trade with full profit/loss reporting. **No real money is used.**"
    )
    st.info("\U0001f4a1 This is like a practice game — you start with ₹1,00,000 of virtual money. "
            "The AI buys and sells stocks for you. Watch it grow (or learn from losses)!")

    # ── Initialise paper state in session ────────────────────────────
    # Always reload from disk to stay in sync (file is the source of truth)
    st.session_state.paper_state = _load_paper_state()
    state = st.session_state.paper_state

    # ── Market status banner ─────────────────────────────────────────
    is_open, status_text, market_state = _is_market_open()
    if is_open:
        st.success(f"\U0001f7e2 {status_text}")
    else:
        st.warning(f"\U0001f534 {status_text}")

    # ── Trading Mode Tabs ────────────────────────────────────────────
    discover_tab, swing_tab, intra_tab = st.tabs([
        "\U0001f50d AI Stock Discovery",
        "\U0001f4c8 Buy & Hold for Days",
        "\u26a1 Quick Trades (Same Day)",
    ])

    with discover_tab:
        _render_stock_discovery(state)

    with swing_tab:
        _render_swing_trading(state, is_open)

    with intra_tab:
        page_intraday_trading()


def _render_swing_trading(state: dict, is_open: bool):
    """Render the Swing Trading sub-page content."""
    # Show EOD report inside swing tab when market closed
    if not is_open:
        _render_eod_report(state)
        st.markdown("---")

    # ── Sidebar-style controls ───────────────────────────────────────
    ctrl1, ctrl2 = st.columns([3, 1])
    with ctrl1:
        new_capital = st.number_input(
            "Virtual Capital (₹)", min_value=10000, max_value=10_000_000,
            value=int(state["capital"]), step=10000,
        )
        if new_capital != state["capital"] and not state["positions"] and not state["closed_trades"]:
            state["capital"] = float(new_capital)
            state["cash"] = float(new_capital)
            _save_paper_state(state)
    with ctrl2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("\U0001f5d1 Reset Paper Portfolio", type="secondary", use_container_width=True):
            state = {
                "capital": float(new_capital),
                "cash": float(new_capital),
                "positions": {},
                "closed_trades": [],
                "trade_counter": 0,
            }
            st.session_state.paper_state = state
            _save_paper_state(state)
            st.rerun()

    st.markdown("---")

    # ═══════════════════════════════════════════════════════════════════
    #  SECTION 0 — WATCHLIST  (user picks which stocks the bot trades)
    # ═══════════════════════════════════════════════════════════════════
    st.subheader("\U0001f4cb My Watchlist")
    st.caption(
        "Add the stocks you want the bot to scan and trade. "
        "Type a **company name** (e.g. Reliance, Swiggy, SBI) or ticker symbol to search."
    )

    from config import DEFAULT_UNIVERSE

    # ── Build smart display options (Company Name — TICKER.NS) ───────
    saved_wl = state.get("watchlist", [])
    all_display_options = _build_options(NSE_ALL_STOCKS, extra=saved_wl)

    # Convert saved raw tickers to display format for defaults
    default_tickers = saved_wl if saved_wl else DEFAULT_UNIVERSE[:5]
    default_displays = _tickers_to_displays(default_tickers)
    # Filter defaults to only those present in the options list
    default_displays = [d for d in default_displays if d in all_display_options]

    wl_col1, wl_col2 = st.columns([3, 1])
    with wl_col1:
        selected_displays = st.multiselect(
            "\U0001f50d Search stocks by name or ticker (type to filter)",
            all_display_options,
            default=default_displays,
            key="wl_multiselect",
            help="Type company name (Reliance, TCS, Swiggy) or ticker (SBIN, ITC) — auto-suggest will show matches",
        )
    with wl_col2:
        st.caption("Can't find a stock?")
        custom_ticker = st.text_input(
            "Add manually",
            placeholder="e.g. NEWSTOCK",
            key="wl_custom_input",
        )
        if st.button("\u2795 Add", key="wl_add_btn", use_container_width=True):
            t = custom_ticker.strip().upper()
            if t:
                if not t.endswith(".NS") and not t.endswith(".BO"):
                    t = t + ".NS"
                disp = _ticker_display(t)
                if disp not in selected_displays:
                    selected_displays.append(disp)

    # Convert display selections back to raw tickers
    final_watchlist = list(dict.fromkeys(
        _displays_to_tickers(selected_displays)
    ))

    # Persist if changed
    if sorted(final_watchlist) != sorted(saved_wl):
        state["watchlist"] = final_watchlist
        _save_paper_state(state)

    # Show current watchlist as tags
    if final_watchlist:
        tags_html = " ".join(
            f"<span style='display:inline-block; background:{BLUE}; color:#fff; "
            f"padding:4px 12px; border-radius:16px; margin:3px 4px; "
            f"font-size:0.9em;'>{_TICKER_TO_NAME.get(t, t.replace('.NS',''))} ({t})</span>"
            for t in final_watchlist
        )
        st.markdown(
            f"<div style='padding:8px 0;'><b>Bot Watchlist ({len(final_watchlist)} stocks):</b><br>"
            f"{tags_html}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("Add at least one stock to your watchlist to start scanning.")

    st.markdown("---")

    # ═══════════════════════════════════════════════════════════════════
    #  AUTO-PILOT — automatic scanning & trading every 5 minutes
    # ═══════════════════════════════════════════════════════════════════
    st.subheader("\U0001f916 Auto-Pilot Mode")

    ap_col1, ap_col2, ap_col3 = st.columns([2, 2, 3])
    with ap_col1:
        swing_auto_on = st.toggle(
            "\u26a1 Enable Swing Auto-Trade",
            value=state.get("auto_enabled", False),
            key="swing_auto_toggle",
            help="When ON, the bot scans your watchlist every 5 min during market hours "
                 "and automatically buys/sells based on AI signals + trailing stops.",
        )
        if swing_auto_on != state.get("auto_enabled", False):
            state["auto_enabled"] = swing_auto_on
            _save_paper_state(state)
    with ap_col2:
        st.caption("How much to invest per stock")
        alloc_pct = st.slider("% of your capital per stock", 5, 50,
                               value=int(state.get("alloc_pct", 0.10) * 100), step=5,
                               key="swing_alloc_pct",
                               help="How much of your virtual money to put into each stock. 10% = ₹10,000 per stock if you have ₹1,00,000.") / 100
        if alloc_pct != state.get("alloc_pct", 0.10):
            state["alloc_pct"] = alloc_pct
            _save_paper_state(state)
    with ap_col3:
        last_scan = state.get("last_auto_scan", None)
        n_auto_logs = len(state.get("auto_log", []))
        if swing_auto_on:
            st.markdown(
                f"<div style='background:rgba(0,200,83,0.08); border:1px solid {GREEN}; "
                f"border-radius:10px; padding:12px 16px;'>"
                f"\U0001f7e2 <b>Auto-Pilot ACTIVE</b><br>"
                f"<span style='font-size:0.85em;color:#aaa;'>"
                f"Scans every 5 min &bull; Last scan: {last_scan or 'Not yet'}<br>"
                f"Actions logged: {n_auto_logs}</span></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div style='background:rgba(255,255,255,0.03); border:1px solid {GREY}; "
                f"border-radius:10px; padding:12px 16px;'>"
                f"\U0001f534 <b>Auto-Pilot OFF</b><br>"
                f"<span style='font-size:0.85em;color:#aaa;'>"
                f"Turn on to start automatic scanning & trading.</span></div>",
                unsafe_allow_html=True,
            )

    # ── Auto-pilot status display (actual trading runs in background thread) ──
    if swing_auto_on and final_watchlist:
        @st.fragment(run_every=AUTO_SCAN_INTERVAL_TD)
        def _swing_auto_status():
            # Reload state from disk to show latest background-thread actions
            _st = _load_paper_state()
            last = _st.get("last_auto_scan", "Not yet")
            recent = _st.get("auto_log", [])[-3:]  # last 3 actions
            if recent:
                msgs_html = "<br>".join(
                    f"&bull; <span style='color:#888'>{e.get('ts','')}</span> "
                    f"<b>[{e.get('action','')}]</b> {e.get('detail','')}"
                    for e in reversed(recent)
                )
                st.markdown(
                    f"<div style='background:rgba(0,200,83,0.06); border-left:4px solid {GREEN}; "
                    f"padding:10px 14px; border-radius:6px; margin:6px 0;'>"
                    f"\U0001f916 <b>Auto-Pilot Latest</b> "
                    f"(last scan: {last})<br>{msgs_html}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div style='font-size:0.8em; color:#666; margin:4px 0;'>"
                    f"\U0001f916 Auto-pilot running in background — last scan: {last}</div>",
                    unsafe_allow_html=True,
                )

        _swing_auto_status()

    # ── Auto-pilot activity log ──────────────────────────────────────
    auto_log = state.get("auto_log", [])
    if auto_log:
        with st.expander(f"\U0001f4dc Auto-Pilot Activity Log ({len(auto_log)} entries)", expanded=False):
            for entry in reversed(auto_log[-50:]):
                ts = entry.get("ts", "")
                action = entry.get("action", "")
                detail = entry.get("detail", "")
                a_clr = GREEN if action == "BUY" else (RED if action in ("SELL",) else GOLD)
                st.markdown(
                    f"<div style='font-size:0.85em; padding:3px 0; border-bottom:1px solid rgba(255,255,255,0.05);'>"
                    f"<span style='color:#888'>{ts}</span> "
                    f"<span style='color:{a_clr};font-weight:bold'>[{action}]</span> "
                    f"{detail}</div>",
                    unsafe_allow_html=True,
                )

    st.markdown("---")

    # ═══════════════════════════════════════════════════════════════════
    #  SECTION 1 — SCAN & TRADE  (manual run AI predictions + auto-buy/sell)
    # ═══════════════════════════════════════════════════════════════════
    st.subheader("\U0001f50d Run AI Analysis")

    scan_col1, scan_col2 = st.columns(2)
    run_scan = scan_col1.button("\U0001f680 Scan & Auto-Trade", type="primary", use_container_width=True)
    run_scan_only = scan_col2.button("\U0001f50e Scan Only (don't buy/sell)", use_container_width=True)

    if run_scan or run_scan_only:
        if not final_watchlist:
            st.error("Add stocks to your watchlist first!")
        else:
            with st.spinner(f"Running ML predictions on {len(final_watchlist)} stocks (first run may take a few minutes to train AI models)..."):
                scan_results = _run_paper_scan(final_watchlist, state)

            if not scan_results:
                st.warning("No valid predictions. This can happen if stock data could not be downloaded. "
                           "Check your internet connection and try again.")
            else:
                # Show scan results table
                scan_df = pd.DataFrame(scan_results)
                st.markdown("##### AI Scan Results")

                # Display with colour-coded signals
                for _, row in scan_df.iterrows():
                    sig = row["signal"]
                    clr = GREEN if sig == "BUY" else (RED if sig == "SELL" else (GOLD if sig == "WEAK BUY" else GREY))
                    ticker = row["ticker"]
                    prob = row["probability"]
                    px = row["price"]
                    chg = row["change_pct"]
                    conf = row["confidence"]
                    rr = row.get("risk_reward", 0)
                    chg_clr = GREEN if chg >= 0 else RED
                    chg_arrow = "▲" if chg >= 0 else "▼"

                    in_portfolio = ticker in state["positions"]
                    status_badge = (
                        f"<span style='background:{BLUE};color:#fff;padding:2px 8px;"
                        f"border-radius:4px;font-size:0.8em'>HOLDING</span>"
                        if in_portfolio else ""
                    )

                    rr_clr = GREEN if rr >= 2 else (GOLD if rr >= 1.5 else RED)

                    # GaizAlgo confluence badge
                    g_score = row.get("gaiz_score", 0)
                    g_sig = row.get("gaiz_signal", "NEUTRAL")
                    g_sl = row.get("gaiz_sl", 0)
                    g_tgt = row.get("gaiz_target", 0)
                    if g_score >= 5:
                        g_clr, g_icon = GREEN, "🟢"
                    elif g_score >= 3:
                        g_clr, g_icon = GOLD, "🟡"
                    elif g_score <= -5:
                        g_clr, g_icon = RED, "🔴"
                    elif g_score <= -3:
                        g_clr, g_icon = "#ff9800", "🟠"
                    else:
                        g_clr, g_icon = GREY, "⚪"
                    gaiz_badge = (
                        f"<span style='color:{g_clr};font-size:0.85em;margin-left:6px' "
                        f"title='GaizAlgo: {g_sig} (score {g_score:+d})'>"
                        f"{g_icon} <b>{g_sig}</b> ({g_score:+d})</span>"
                    )
                    # SL / Target from Supertrend
                    sl_tgt_html = ""
                    if g_sl > 0 or g_tgt > 0:
                        parts = []
                        if g_sl > 0:
                            parts.append(f"SL: ₹{g_sl:,.1f}")
                        if g_tgt > 0:
                            parts.append(f"T: ₹{g_tgt:,.1f}")
                        sl_tgt_html = (
                            f"<div style='font-size:0.78em;color:#888;margin-top:2px'>"
                            f"{'  |  '.join(parts)}</div>"
                        )

                    st.markdown(
                        f"<div style='display:flex; align-items:center; justify-content:space-between; "
                        f"padding:10px 16px; margin:4px 0; background:rgba(255,255,255,0.03); "
                        f"border-radius:8px; border-left:4px solid {clr};'>"
                        f"<div><b style='font-size:1.1em'>{ticker}</b> {status_badge} "
                        f"<span style='color:{chg_clr};margin-left:8px'>{chg_arrow} {chg:+.2f}%</span>"
                        f"{gaiz_badge}</div>"
                        f"<div>₹{px:,.2f}{sl_tgt_html}</div>"
                        f"<div>Chance of Rise: <b>{prob:.1%}</b></div>"
                        f"<div>Reward/Risk <span style='color:{rr_clr}'><b>{rr:.1f}x</b></span></div>"
                        f"<div>Confidence: <b>{conf.upper()}</b></div>"
                        f"<div><span style='background:{clr};color:#fff;padding:3px 14px;"
                        f"border-radius:4px;font-weight:bold;font-size:1.05em'>{sig}</span></div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                # ── Auto-execute trades ──────────────────────────────────
                if run_scan and not run_scan_only:
                    # Win rate safety check
                    is_safe, recent_wr, n_recent = _check_win_rate_safe(state["closed_trades"])
                    if not is_safe:
                        st.error(
                            f"\u26d4 **Trading paused** — Recent win rate is {recent_wr:.0f}% "
                            f"(last {n_recent} trades). Bot needs ≥40% win rate to trade. "
                            f"Review your strategy before continuing."
                        )
                    else:
                        if n_recent >= 5:
                            wr_clr = GREEN if recent_wr >= 55 else (GOLD if recent_wr >= 45 else RED)
                            st.markdown(
                                f"<div style='font-size:0.85em;color:#888;margin-bottom:8px'>"
                                f"Win rate: <span style='color:{wr_clr}'><b>{recent_wr:.0f}%</b></span> "
                                f"(last {n_recent} trades) — Trading active</div>",
                                unsafe_allow_html=True,
                            )
                        msgs = []
                        # Acquire cycle lock to prevent race with background thread
                        _SWING_CYCLE_LOCK.acquire(timeout=5)
                        try:
                            state = _load_paper_state()  # reload fresh under lock
                            for row in scan_results:
                                ticker = row["ticker"]
                                sig = row["signal"]
                                px = row["price"]
                                if sig == "BUY" and ticker not in state["positions"]:
                                    if len(state["positions"]) >= MAX_SWING_POSITIONS:
                                        break  # hard limit
                                    msg = _paper_execute_buy(state, ticker, px, alloc_pct)
                                    msgs.append(("\U0001f7e2", msg))
                                elif sig == "SELL" and ticker in state["positions"]:
                                    msg = _paper_execute_sell(state, ticker, px, "SIGNAL")
                                    msgs.append(("\U0001f534", msg))
                        finally:
                            try:
                                _SWING_CYCLE_LOCK.release()
                            except RuntimeError:
                                pass

                        if msgs:
                            st.markdown("##### Trades Executed")
                            for icon, msg in msgs:
                                st.success(f"{icon} {msg}")
                            _save_paper_state(state)
                        else:
                            st.info("No actionable signals this cycle (all HOLD or already positioned).")

    st.markdown("---")

    # ═══════════════════════════════════════════════════════════════════
    #  SECTION 2 — PORTFOLIO SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    st.subheader("\U0001f4bc Portfolio Summary")

    positions = state["positions"]
    closed = state["closed_trades"]

    # Fetch live prices for open positions
    live_prices = {}
    if positions:
        for t in positions:
            q = load_live_quote(t)
            live_prices[t] = q.get("price") or q.get("close") or positions[t]["avg_price"]

    invested = sum(p["cost"] for p in positions.values())
    market_value = sum(
        positions[t]["shares"] * live_prices.get(t, positions[t]["avg_price"])
        for t in positions
    )
    unrealised_pnl = market_value - invested
    realised_pnl = sum(t["pnl"] for t in closed)
    total_pnl = realised_pnl + unrealised_pnl
    total_value = state["cash"] + market_value
    total_return_pct = ((total_value - state["capital"]) / state["capital"] * 100) if state["capital"] else 0

    # KPI row
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Capital", f"₹{state['capital']:,.0f}")
    k2.metric("Cash", f"₹{state['cash']:,.0f}")
    k3.metric("Market Value", f"₹{market_value:,.0f}")
    k4.metric("Total Value", f"₹{total_value:,.0f}",
              delta=f"{total_return_pct:+.2f}%",
              delta_color="normal" if total_return_pct >= 0 else "inverse")
    k5.metric("Paper Gain/Loss", f"₹{unrealised_pnl:,.0f}",
              delta_color="normal" if unrealised_pnl >= 0 else "inverse",
              help="Profit or loss on stocks you still hold (not yet sold)")
    k6.metric("Locked-in Profit/Loss", f"₹{realised_pnl:,.0f}",
              delta_color="normal" if realised_pnl >= 0 else "inverse",
              help="Profit or loss from stocks you already sold")

    st.markdown("---")

    # ═══════════════════════════════════════════════════════════════════
    #  SECTION 3 — OPEN POSITIONS  (current holdings)
    # ═══════════════════════════════════════════════════════════════════
    st.subheader("\U0001f4c2 Current Holdings")

    if positions:
        pos_rows = []
        for ticker, p in positions.items():
            curr_price = live_prices.get(ticker, p["avg_price"])
            mkt_val = p["shares"] * curr_price
            pnl = mkt_val - p["cost"]
            buy_fees = p.get("buy_fees", 0)
            est_sell_fees = _calc_fees(curr_price, p["shares"], "SELL")
            est_net_pnl = pnl - buy_fees - est_sell_fees
            pnl_pct = (est_net_pnl / p["cost"]) * 100 if p["cost"] else 0
            # Update peak for trailing stop
            peak = p.get("peak_price", p["avg_price"])
            if curr_price > peak:
                p["peak_price"] = round(curr_price, 2)
                peak = curr_price
                _save_paper_state(state)
            trail_pct = (peak - curr_price) / peak * 100 if peak > 0 else 0
            pos_rows.append({
                "Ticker": ticker,
                "Shares": p["shares"],
                "Buy Price": p["avg_price"],
                "Current Price": round(curr_price, 2),
                "Peak Price": round(peak, 2),
                "Cost": p["cost"],
                "Market Value": round(mkt_val, 2),
                "Est Fees": round(buy_fees + est_sell_fees, 2),
                "Net P&L (₹)": round(est_net_pnl, 2),
                "Net P&L (%)": round(pnl_pct, 2),
                "Drop from Peak (%)": round(trail_pct, 2),
                "Buy Date": p["date"],
            })
        pos_df = pd.DataFrame(pos_rows)

        # Colour the P&L column
        st.dataframe(
            pos_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Buy Price": st.column_config.NumberColumn(format="₹%.2f"),
                "Current Price": st.column_config.NumberColumn(format="₹%.2f"),
                "Peak Price": st.column_config.NumberColumn(format="₹%.2f"),
                "Cost": st.column_config.NumberColumn(format="₹%.2f"),
                "Market Value": st.column_config.NumberColumn(format="₹%.2f"),
                "Est Fees": st.column_config.NumberColumn(format="₹%.2f"),
                "Net P&L (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Net P&L (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Drop from Peak (%)": st.column_config.NumberColumn("Drop from Peak %", format="%.2f%%"),
            },
        )

        # ── P&L bar chart for open positions ─────────────────────────
        fig_pos = go.Figure()
        fig_pos.add_trace(go.Bar(
            x=[r["Ticker"] for r in pos_rows],
            y=[r["Net P&L (₹)"] for r in pos_rows],
            marker_color=[GREEN if r["Net P&L (₹)"] >= 0 else RED for r in pos_rows],
            text=[f"₹{r['Net P&L (₹)']:,.0f}<br>{r['Net P&L (%)']:+.1f}%" for r in pos_rows],
            textposition="outside",
        ))
        fig_pos.update_layout(
            title="Paper Gain/Loss by Stock",
            yaxis_title="Gain/Loss (₹)",
            template="plotly_dark",
            height=350,
            margin=dict(t=40, b=30),
        )
        st.plotly_chart(fig_pos, use_container_width=True)

        # ── Manual sell buttons ──────────────────────────────────────
        st.markdown("##### Sell a Stock")
        sell_cols = st.columns(min(len(positions), 4))
        for i, (ticker, p) in enumerate(positions.items()):
            col_idx = i % len(sell_cols)
            curr_price = live_prices.get(ticker, p["avg_price"])
            gross_pnl = p["shares"] * curr_price - p["cost"]
            est_sell_fees = _calc_fees(curr_price, p["shares"], "SELL")
            est_total_fees = p.get("buy_fees", 0) + est_sell_fees
            net_pnl = gross_pnl - est_total_fees
            pnl_clr = GREEN if net_pnl >= 0 else RED
            with sell_cols[col_idx]:
                st.markdown(
                    f"<div style='text-align:center;padding:6px;border:1px solid {pnl_clr};"
                    f"border-radius:8px;margin-bottom:4px'>"
                    f"<b>{ticker}</b><br>"
                    f"<span style='color:{pnl_clr}'>{'+' if net_pnl>=0 else ''}₹{net_pnl:,.0f}</span>"
                    f"<br><span style='font-size:0.75em;color:{GREY}'>fees: ₹{est_total_fees:,.0f}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button(f"Sell {ticker}", key=f"sell_{ticker}", use_container_width=True):
                    msg = _paper_execute_sell(state, ticker, curr_price, "MANUAL")
                    st.success(msg)
                    st.rerun()

    else:
        st.info("You don't own any stocks yet. Run a scan with Auto-Trade to start buying.")

    st.markdown("---")

    # ═══════════════════════════════════════════════════════════════════
    #  SECTION 4 — CLOSED TRADES  (trade history & performance)
    # ═══════════════════════════════════════════════════════════════════
    st.subheader("\U0001f4c8 Completed Trades & Results")

    if closed:
        ct_df = pd.DataFrame(closed)

        # ── Performance KPIs ─────────────────────────────────────────
        n_trades = len(ct_df)
        wins = (ct_df["pnl"] > 0).sum()
        losses = (ct_df["pnl"] <= 0).sum()
        win_rate = wins / n_trades * 100 if n_trades else 0
        total_closed_pnl = ct_df["pnl"].sum()
        avg_pnl_pct = ct_df["pnl_pct"].mean()
        best_trade = ct_df["pnl_pct"].max()
        worst_trade = ct_df["pnl_pct"].min()
        gross_wins = ct_df.loc[ct_df["pnl"] > 0, "pnl"].sum()
        gross_losses = abs(ct_df.loc[ct_df["pnl"] <= 0, "pnl"].sum())
        profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else float("inf")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Closed Trades", n_trades)
        m2.metric("Win Rate", f"{win_rate:.1f}%",
                  delta=f"{wins}W / {losses}L", delta_color="off")
        m3.metric("Total Profit/Loss", f"₹{total_closed_pnl:,.0f}",
                  delta_color="normal" if total_closed_pnl >= 0 else "inverse")
        m4.metric("Profit/Loss Ratio", f"{profit_factor:.2f}",
                  help="How much you earned vs how much you lost. Above 1.0 = good")
        m5.metric("Best Trade", f"{best_trade:+.2f}%")
        m6.metric("Worst Trade", f"{worst_trade:+.2f}%")

        st.markdown("")

        # ── Cumulative P&L chart ─────────────────────────────────────
        ct_df["cum_pnl"] = ct_df["pnl"].cumsum()
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=list(range(1, n_trades + 1)),
            y=ct_df["cum_pnl"],
            mode="lines+markers",
            name="Running Total Profit/Loss",
            line=dict(color=BLUE, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(41, 121, 255, 0.1)",
            marker=dict(
                size=8,
                color=[GREEN if v > 0 else RED for v in ct_df["pnl"]],
            ),
        ))
        fig_cum.add_hline(y=0, line_dash="dash", line_color=GREY, opacity=0.5)
        fig_cum.update_layout(
            title="Running Total Profit/Loss (Completed Trades)",
            xaxis_title="Trade #",
            yaxis_title="Profit/Loss (₹)",
            template="plotly_dark",
            height=400,
            margin=dict(t=40, b=30),
            hovermode="x unified",
        )
        st.plotly_chart(fig_cum, use_container_width=True)

        # ── Win/Loss Charts ──────────────────────────────────────────
        ch1, ch2 = st.columns(2)
        with ch1:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=ct_df["pnl_pct"],
                nbinsx=20,
                marker_color=BLUE,
                opacity=0.8,
            ))
            fig_hist.add_vline(x=0, line_dash="dash", line_color=GREY)
            fig_hist.update_layout(
            title="Profit/Loss Distribution (%)",
                xaxis_title="Gain/Loss %",
                yaxis_title="Count",
                template="plotly_dark",
                height=300,
                margin=dict(t=40),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with ch2:
            fig_pie = go.Figure()
            fig_pie.add_trace(go.Pie(
                labels=["Wins", "Losses"],
                values=[wins, losses],
                marker_colors=[GREEN, RED],
                hole=0.5,
                textinfo="label+value+percent",
                textfont_size=14,
            ))
            fig_pie.update_layout(
                title="Win / Loss Ratio",
                template="plotly_dark",
                height=300,
                margin=dict(t=40, b=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # ── P&L by Ticker ────────────────────────────────────────────
        ticker_pnl = ct_df.groupby("ticker").agg(
            trades=("pnl", "size"),
            total_pnl=("pnl", "sum"),
            avg_pnl_pct=("pnl_pct", "mean"),
            win_rate=("result", lambda x: (x == "WIN").mean() * 100),
        ).reset_index().sort_values("total_pnl", ascending=True)

        fig_ticker = go.Figure()
        fig_ticker.add_trace(go.Bar(
            y=ticker_pnl["ticker"],
            x=ticker_pnl["total_pnl"],
            orientation="h",
            marker_color=[GREEN if v > 0 else RED for v in ticker_pnl["total_pnl"]],
            text=[f"₹{v:,.0f}" for v in ticker_pnl["total_pnl"]],
            textposition="auto",
        ))
        fig_ticker.update_layout(
            title="Profit/Loss by Stock",
            xaxis_title="Total Profit/Loss (₹)",
            template="plotly_dark",
            height=max(250, len(ticker_pnl) * 40),
            margin=dict(t=40, l=120, b=30),
        )
        st.plotly_chart(fig_ticker, use_container_width=True)

        # ── Full trade log table ─────────────────────────────────────
        st.markdown("##### Complete Trade History")
        display_cols = ["ticker", "shares", "entry_price", "entry_date",
                        "exit_price", "exit_date", "cost", "proceeds",
                        "fees", "pnl", "pnl_pct", "result", "exit_reason"]
        # Ensure columns exist for older trades without fee data
        for _dc in display_cols:
            if _dc not in ct_df.columns:
                ct_df[_dc] = 0 if _dc in ("fees",) else ""
        st.dataframe(
            ct_df[display_cols].iloc[::-1],  # newest first
            use_container_width=True,
            hide_index=True,
            column_config={
                "ticker": "Stock",
                "shares": "Qty",
                "entry_price": st.column_config.NumberColumn("Buy Price", format="₹%.2f"),
                "exit_price": st.column_config.NumberColumn("Sell Price", format="₹%.2f"),
                "cost": st.column_config.NumberColumn("Cost", format="₹%.2f"),
                "proceeds": st.column_config.NumberColumn("Net Proceeds", format="₹%.2f"),
                "fees": st.column_config.NumberColumn("Fees (₹)", format="₹%.2f"),
                "pnl": st.column_config.NumberColumn("Net P&L (₹)", format="₹%.2f"),
                "pnl_pct": st.column_config.NumberColumn("Net P&L (%)", format="%.2f%%"),
                "result": "Result",
                "exit_reason": "Exit Reason",
            },
        )

    else:
        st.info(
            "No closed trades yet. Buy stocks via the scanner above, "
            "then sell them to see performance here."
        )


# ──────────────────────────────────────────────────────────────────────
#  LIVE TICKER BAR (shown on every page) — auto-refreshes via fragment
# ──────────────────────────────────────────────────────────────────────
@st.fragment(run_every=REFRESH_INTERVAL)
def render_live_ticker_bar():
    """Show a real-time index ticker strip at the top of every page.
    Wrapped in @st.fragment so only this section re-renders every 15 s."""
    indices = load_market_overview()
    if not indices:
        return
    parts = []
    for idx in indices:
        p = idx.get("price", 0) or 0
        chg = idx.get("change_pct", 0) or 0
        arrow = "▲" if chg >= 0 else "▼"
        colour = GREEN if chg >= 0 else RED
        parts.append(
            f"<span style='margin-right:24px;'>"
            f"<b>{idx['name']}</b> "
            f"<span style='font-size:1.05em'>{p:,.2f}</span> "
            f"<span style='color:{colour}'>{arrow} {chg:+.2f}%</span>"
            f"</span>"
        )
    ticker_html = (
        "<div style='padding:8px 12px; background:rgba(255,255,255,0.04); "
        "border-radius:8px; overflow-x:auto; white-space:nowrap; "
        "border:1px solid rgba(255,255,255,0.08); margin-bottom:12px; "
        "font-size:0.92em;'>"
        + "".join(parts)
        + "</div>"
    )
    st.markdown(ticker_html, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
#  AUTO-TRAIN ON STARTUP — ensures models exist without manual commands
# ──────────────────────────────────────────────────────────────────────
MODEL_DIR = ROOT / "saved_models_v3"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RETRAIN_INTERVAL_DAYS = 7  # retrain if model is older than this


def _get_stocks_needing_training() -> list:
    """
    Check which stocks need models trained (missing or stale).
    Returns list of tickers needing training.
    """
    from config import DEFAULT_UNIVERSE

    # Also include watchlist stocks
    watchlist = []
    if PAPER_TRADES_FILE.exists():
        try:
            s = json.loads(PAPER_TRADES_FILE.read_text())
            watchlist = s.get("watchlist", [])
        except Exception:
            pass

    all_tickers = sorted(set(DEFAULT_UNIVERSE + watchlist))
    need_training = []

    for ticker in all_tickers:
        tag = ticker.replace(".", "_")
        pipeline_path = MODEL_DIR / f"pipeline_{tag}.pkl"
        ensemble_path = MODEL_DIR / f"ensemble_{tag}.pkl"

        # Check if models exist
        if not pipeline_path.exists() or not ensemble_path.exists():
            need_training.append(ticker)
            continue

        # Check if models are stale (older than RETRAIN_INTERVAL_DAYS)
        try:
            age_days = (_now_ist().replace(tzinfo=None) - datetime.fromtimestamp(pipeline_path.stat().st_mtime)).days
            if age_days >= RETRAIN_INTERVAL_DAYS:
                need_training.append(ticker)
        except Exception:
            pass

    return need_training


def _auto_train_stock(ticker: str) -> bool:
    """Train both pipeline + ensemble models for a single stock. Returns True on success."""
    try:
        from pipeline.data_ingestion import DataIngestion
        from pipeline.feature_engineering import FeatureEngine
        from pipeline.model_training import ModelTrainer

        ing = DataIngestion(ticker=ticker, lookback_days=2500)
        df, _ = ing.run(horizon=3, dead_zone=0.005)
        if df is None or len(df) < 200:
            return False

        engine = FeatureEngine()
        df = engine.build_features(df)
        feat_cols = engine.get_feature_columns(df)

        # Train pipeline model
        trainer = ModelTrainer(use_mlp=False)
        trainer.train(df, feat_cols, target_col="Target")
        trainer.save(ticker)

        # Train ensemble model
        ens = EnsembleTrainer(n_splits=3, min_train_years=2)
        ens.train(df, feat_cols)
        ens.save(ticker)

        return True
    except Exception:
        return False


def _run_startup_training():
    """Check and auto-train missing/stale models on dashboard startup."""
    # Persisted flag: skip if already trained this calendar day
    app_cfg = _load_app_settings()
    today = _now_ist().strftime("%Y-%m-%d")
    if app_cfg.get("last_training_check") == today:
        return  # already checked today — no need to re-scan
    # Also honour session flag (avoid double-run within one session)
    if st.session_state.get("_startup_training_done"):
        return

    st.session_state["_startup_training_done"] = True
    need = _get_stocks_needing_training()

    # Persist the flag immediately (even if nothing to train)
    _save_app_settings({"last_training_check": today})

    if not need:
        return

    # Show a visible training banner
    banner = st.empty()
    banner.info(f"🧠 First-time setup: Training AI models for {len(need)} stocks. "
                f"This runs once and takes ~2-5 min per stock. Dashboard is usable while training.")

    progress = st.progress(0, text="Preparing AI models...")

    trained = 0
    failed = 0
    for i, ticker in enumerate(need):
        progress.progress(
            (i) / len(need),
            text=f"Training {ticker} ({i+1}/{len(need)})..."
        )
        ok = _auto_train_stock(ticker)
        if ok:
            trained += 1
        else:
            failed += 1

    progress.progress(1.0, text="All models ready!")

    if failed == 0:
        banner.success(f"✅ AI models trained for {trained} stocks. Dashboard is fully ready!")
    else:
        banner.warning(f"Trained {trained} stocks. {failed} stocks skipped (not enough data).")

    # Clear prediction caches so fresh models are used
    try:
        load_pipeline_signal.clear()
        load_ensemble_signal.clear()
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────
#  MAIN ROUTER
# ──────────────────────────────────────────────────────────────────────
def _run_startup_discovery():
    """Auto-discover stocks on startup if watchlists are empty. Runs once per day max."""
    # Persisted flag: skip if already discovered today
    app_cfg = _load_app_settings()
    today = _now_ist().strftime("%Y-%m-%d")
    if app_cfg.get("last_discovery_date") == today:
        return  # already ran discovery today
    if st.session_state.get("_startup_discovery_done"):
        return
    st.session_state["_startup_discovery_done"] = True

    state = _load_paper_state()
    istate = _load_intraday_state()
    swing_wl = state.get("watchlist", [])
    intra_wl = istate.get("watchlist", [])

    # Check if discovery already ran today and watchlists are populated
    try:
        cache = json.loads(DISCOVERY_FILE.read_text()) if DISCOVERY_FILE.exists() else {}
        cache_date = cache.get("timestamp", "")[:10]
        today = _now_ist().strftime("%Y-%m-%d")
        if cache_date == today and swing_wl and intra_wl:
            return  # Already discovered today, respect existing auto-pilot settings
    except Exception:
        pass

    # Only run discovery if watchlists are empty (fresh install / first time)
    if swing_wl and intra_wl:
        return  # User already has stocks, don't override their selections

    # Run auto-discovery with UI feedback
    banner = st.empty()
    banner.info("\U0001f50d Auto-discovering best stocks by sector performance... This takes 1-3 minutes.")
    pbar = st.progress(0, text="Analysing sectors...")

    summary = _auto_discover_and_populate(progress_bar=pbar)
    pbar.empty()

    top_secs = summary.get("top_sectors", [])
    sw = summary.get("swing_added", [])
    ina = summary.get("intra_added", [])

    if sw or ina:
        sector_str = f" (top sectors: {', '.join(top_secs)})" if top_secs else ""
        banner.success(
            f"\u2705 Auto-discovered {len(sw)} swing + {len(ina)} intraday stocks{sector_str}. "
            f"Auto-pilot enabled — trading starts automatically!"
        )
        # Enable auto-pilot only on first-time discovery (user hasn't set preferences yet)
        state = _load_paper_state()
        state["auto_enabled"] = True
        _save_paper_state(state)
        istate = _load_intraday_state()
        istate["auto_enabled"] = True
        _save_intraday_state(istate)
        # Persist discovery flag so refresh doesn't re-trigger
        _save_app_settings({"last_discovery_date": _now_ist().strftime("%Y-%m-%d")})
    else:
        banner.warning("Auto-discovery found no strong signals right now. Will retry next cycle.")


def main():
    # Page config must be the first Streamlit command
    _set_page_config()

    # Auto-train models on first load (skipped if already trained today — persisted to disk)
    _run_startup_training()

    # Auto-discover best stocks if watchlists empty (skipped if ran today — persisted to disk)
    _run_startup_discovery()

    # Start background auto-trade thread (runs once per process, survives page refreshes)
    _start_background_auto_trade()

    page = render_sidebar()

    # ── Live ticker bar at top of every page (auto-refreshes independently) ──
    render_live_ticker_bar()

    if page == "🏠 Overview":
        page_overview()
    elif page == "🔴 Live Market":
        page_live_market()
    elif page == "📊 Stock Detail":
        page_stock_detail()
    elif page == "📈 Stock Health Check":
        page_technical()
    elif page == "💰 Past Performance":
        page_backtest()
    elif page == "🤖 Practice Trading":
        page_bot_trading()


if __name__ == "__main__":
    main()
