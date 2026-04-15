"""
Financial news sentiment analysis using FinBERT.
Fetches headlines (yfinance / Google News RSS), scores them with a HuggingFace
FinBERT pipeline, and aggregates to daily sentiment features including
sentiment momentum and dispersion.
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, pipeline)
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False
    logger.warning("transformers not installed – sentiment unavailable")

try:
    import feedparser
    _HAS_FEEDPARSER = True
except ImportError:
    _HAS_FEEDPARSER = False

try:
    import yfinance as yf
    _HAS_YFINANCE = True
except ImportError:
    _HAS_YFINANCE = False


class NewsSentimentAnalyzer:
    """End-to-end: fetch headlines → FinBERT scoring → daily aggregation."""

    MODEL_NAME = "ProsusAI/finbert"
    CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache")

    def __init__(self, device: int = -1):
        os.makedirs(self.CACHE_DIR, exist_ok=True)
        self.device = device
        self._pipeline = None

    # ------------------------------------------------------------------ #
    #  Lazy-load FinBERT
    # ------------------------------------------------------------------ #
    @property
    def nlp(self):
        if self._pipeline is None:
            if not _HAS_TRANSFORMERS:
                raise RuntimeError("Install transformers + torch for sentiment")
            logger.info("Loading FinBERT (%s) …", self.MODEL_NAME)
            tok = AutoTokenizer.from_pretrained(self.MODEL_NAME)
            mdl = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
            self._pipeline = pipeline(
                "sentiment-analysis", model=mdl, tokenizer=tok,
                device=self.device, top_k=None, truncation=True, max_length=512,
            )
            logger.info("FinBERT ready")
        return self._pipeline

    # ------------------------------------------------------------------ #
    #  News Fetching
    # ------------------------------------------------------------------ #
    def fetch_news_yfinance(self, ticker: str) -> List[Dict]:
        if not _HAS_YFINANCE:
            return []
        logger.info("Fetching news for %s via yfinance …", ticker)
        stock = yf.Ticker(ticker)
        items: List[Dict] = []
        try:
            news = stock.news or []
        except Exception as exc:
            logger.error("yfinance news error: %s", exc)
            news = []
        for item in news:
            content = item.get("content", item) if isinstance(item, dict) else item
            title = content.get("title") or content.get("headline") or ""
            published = content.get("pubDate") or content.get("providerPublishTime", "")
            if isinstance(published, (int, float)):
                published = datetime.utcfromtimestamp(published).strftime("%Y-%m-%d")
            elif isinstance(published, str) and published:
                try:
                    published = pd.to_datetime(published).strftime("%Y-%m-%d")
                except Exception:
                    published = datetime.today().strftime("%Y-%m-%d")
            else:
                published = datetime.today().strftime("%Y-%m-%d")
            if title:
                items.append({"title": title, "published": published,
                              "link": content.get("link", content.get("url", ""))})
        logger.info("yfinance: %d items for %s", len(items), ticker)
        return items

    def fetch_news_rss(self, ticker: str) -> List[Dict]:
        if not _HAS_FEEDPARSER:
            return []
        url = (f"https://news.google.com/rss/search?q={ticker}+stock"
               f"&hl=en-US&gl=US&ceid=US:en")
        logger.info("RSS fetch for %s …", ticker)
        feed = feedparser.parse(url)
        items: List[Dict] = []
        for entry in feed.entries[:50]:
            pub = entry.get("published", "")
            try:
                pub = pd.to_datetime(pub).strftime("%Y-%m-%d")
            except Exception:
                pub = datetime.today().strftime("%Y-%m-%d")
            items.append({"title": entry.get("title", ""), "published": pub,
                          "link": entry.get("link", "")})
        logger.info("RSS: %d items for %s", len(items), ticker)
        return items

    def fetch_news(self, ticker: str) -> List[Dict]:
        items = self.fetch_news_yfinance(ticker)
        if not items:
            items = self.fetch_news_rss(ticker)
        return items

    # ------------------------------------------------------------------ #
    #  Scoring
    # ------------------------------------------------------------------ #
    def score_headlines(self, headlines: List[str]) -> List[Dict]:
        if not headlines:
            return []
        results: List[Dict] = []
        for i in range(0, len(headlines), 16):
            batch = headlines[i : i + 16]
            outputs = self.nlp(batch)
            for output in outputs:
                sm = {item["label"].lower(): item["score"] for item in output}
                pos, neg, neu = sm.get("positive", 0.), sm.get("negative", 0.), sm.get("neutral", 0.)
                results.append({"positive": pos, "negative": neg, "neutral": neu,
                                "compound": pos - neg,
                                "label": max(sm, key=sm.get)})
        return results

    # ------------------------------------------------------------------ #
    #  Daily Aggregation
    # ------------------------------------------------------------------ #
    def build_daily_sentiment(self, ticker: str) -> pd.DataFrame:
        """Fetch → score → aggregate to daily sentiment DataFrame."""
        news_items = self.fetch_news(ticker)
        if not news_items:
            logger.warning("No news for %s – empty sentiment", ticker)
            return pd.DataFrame()

        scores = self.score_headlines([n["title"] for n in news_items])
        records = [{**{"Date": it["published"]}, **sc}
                   for it, sc in zip(news_items, scores)]
        hdf = pd.DataFrame(records)
        hdf["Date"] = pd.to_datetime(hdf["Date"])

        daily = hdf.groupby("Date").agg(
            Sentiment_Positive=("positive", "mean"),
            Sentiment_Negative=("negative", "mean"),
            Sentiment_Neutral=("neutral", "mean"),
            Sentiment_Score=("compound", "mean"),
            Sentiment_Std=("compound", "std"),
            News_Count=("compound", "count"),
        )
        daily["Sentiment_Std"] = daily["Sentiment_Std"].fillna(0)
        daily.index.name = "Date"
        daily.sort_index(inplace=True)

        # Momentum: 3-day rolling mean of compound score
        daily["Sentiment_Momentum_3"] = daily["Sentiment_Score"].rolling(3, min_periods=1).mean()
        daily["Sentiment_Momentum_7"] = daily["Sentiment_Score"].rolling(7, min_periods=1).mean()

        cache_path = os.path.join(self.CACHE_DIR, f"{ticker}_sentiment.parquet")
        daily.to_parquet(cache_path)
        logger.info("Daily sentiment for %s: %d days", ticker, len(daily))
        return daily

    # ------------------------------------------------------------------ #
    #  Batch – multiple tickers
    # ------------------------------------------------------------------ #
    def build_daily_sentiment_batch(
        self, tickers: List[str]
    ) -> Dict[str, pd.DataFrame]:
        """Score sentiment for a list of tickers."""
        out: Dict[str, pd.DataFrame] = {}
        for t in tickers:
            try:
                out[t.upper()] = self.build_daily_sentiment(t)
            except Exception as exc:
                logger.warning("Sentiment failed for %s: %s", t, exc)
        return out

    # ------------------------------------------------------------------ #
    #  Synthetic (offline fallback)
    # ------------------------------------------------------------------ #
    @staticmethod
    def generate_synthetic_sentiment(
        date_index: pd.DatetimeIndex, seed: int = 42
    ) -> pd.DataFrame:
        rng = np.random.RandomState(seed)
        n = len(date_index)
        pos = rng.uniform(0.1, 0.6, n)
        neg = rng.uniform(0.05, 0.4, n)
        neu = np.clip(1 - pos - neg, 0, 1)
        compound = pos - neg
        df = pd.DataFrame({
            "Sentiment_Positive": pos,
            "Sentiment_Negative": neg,
            "Sentiment_Neutral": neu,
            "Sentiment_Score": compound,
            "Sentiment_Std": rng.uniform(0.05, 0.3, n),
            "News_Count": rng.randint(1, 10, n),
            "Sentiment_Momentum_3": pd.Series(compound).rolling(3, min_periods=1).mean().values,
            "Sentiment_Momentum_7": pd.Series(compound).rolling(7, min_periods=1).mean().values,
        }, index=date_index)
        df.index.name = "Date"
        logger.info("Generated synthetic sentiment for %d dates", n)
        return df
