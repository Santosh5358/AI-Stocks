"""
pipeline/sentiment_pipeline.py
================================
Financial news sentiment pipeline.

Steps:
    1. Fetch financial news headlines for a stock ticker
    2. Use FinBERT (ProsusAI/finbert) to score sentiment
    3. Convert headlines to numeric scores in [-1, +1]
    4. Aggregate sentiment daily
    5. Merge sentiment with stock price data

Output columns:
    date | ticker | sentiment_score | headline_count

Usage:
    from pipeline.sentiment_pipeline import SentimentPipeline

    pipe = SentimentPipeline()
    df   = pipe.run("RELIANCE.NS")                  # single ticker
    df   = pipe.run_batch(["RELIANCE.NS", "TCS.NS"]) # multiple tickers
"""

from __future__ import annotations

import logging
import os
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── optional dependencies ──────────────────────────────────────────────
try:
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, pipeline as hf_pipeline)
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False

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

CACHE_DIR = Path(__file__).resolve().parent.parent / ".sentiment_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================================
# 1. NEWS FETCHERS
# ======================================================================

class _YFinanceFetcher:
    """Fetch recent headlines via yfinance (no API key required)."""

    @staticmethod
    def fetch(ticker: str) -> List[Dict]:
        if not _HAS_YFINANCE:
            return []
        logger.info("Fetching news for %s via yfinance …", ticker)
        try:
            news = yf.Ticker(ticker).news or []
        except Exception as exc:
            logger.error("yfinance news error: %s", exc)
            return []

        items: List[Dict] = []
        for item in news:
            content = item.get("content", item) if isinstance(item, dict) else item
            title = (content.get("title")
                     or content.get("headline") or "").strip()
            published = (content.get("pubDate")
                         or content.get("providerPublishTime", ""))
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
                items.append({"headline": title, "date": published})
        logger.info("yfinance: %d headlines for %s", len(items), ticker)
        return items


class _GoogleRSSFetcher:
    """Fetch headlines from Google News RSS (no key, rate-limited)."""

    @staticmethod
    def fetch(ticker: str) -> List[Dict]:
        if not _HAS_FEEDPARSER:
            return []
        from urllib.parse import quote_plus
        # Use Indian locale for NSE stocks
        is_indian = ticker.endswith(".NS") or ticker.endswith(".BO")
        if is_indian:
            base = ticker.replace(".NS", "").replace(".BO", "")
            query = quote_plus(f"{base} stock NSE India")
            url = (f"https://news.google.com/rss/search?q={query}"
                   f"&hl=en-IN&gl=IN&ceid=IN:en")
        else:
            query = quote_plus(f"{ticker} stock")
            url = (f"https://news.google.com/rss/search?q={query}"
                   f"&hl=en-US&gl=US&ceid=US:en")

        logger.info("RSS fetch for %s …", ticker)
        try:
            feed = feedparser.parse(url)
        except Exception as exc:
            logger.error("RSS parse failed: %s", exc)
            return []

        items: List[Dict] = []
        for entry in feed.entries[:50]:
            title = (entry.get("title") or "").strip()
            pub = entry.get("published", "")
            try:
                pub = pd.to_datetime(pub).strftime("%Y-%m-%d")
            except Exception:
                pub = datetime.today().strftime("%Y-%m-%d")
            # Google News appends " - Source" at end
            if " - " in title:
                title = title.rsplit(" - ", 1)[0].strip()
            if title:
                items.append({"headline": title, "date": pub})
        logger.info("RSS: %d headlines for %s", len(items), ticker)
        return items


# ======================================================================
# 2. FinBERT SCORER
# ======================================================================

class _FinBERTScorer:
    """
    Lazy-loads ProsusAI/finbert and scores headlines.
    Each headline → compound score in [-1, +1].
    """

    MODEL_NAME = "ProsusAI/finbert"

    def __init__(self, device: int = -1):
        self.device = device
        self._pipeline = None

    @property
    def pipe(self):
        if self._pipeline is None:
            if not _HAS_TRANSFORMERS:
                raise RuntimeError(
                    "Install transformers & torch: pip install transformers torch")
            logger.info("Loading FinBERT (%s) …", self.MODEL_NAME)
            tok = AutoTokenizer.from_pretrained(self.MODEL_NAME)
            mdl = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
            self._pipeline = hf_pipeline(
                "sentiment-analysis", model=mdl, tokenizer=tok,
                device=self.device, top_k=None, truncation=True, max_length=512,
            )
            logger.info("FinBERT loaded.")
        return self._pipeline

    def score(self, headlines: List[str], batch_size: int = 16) -> List[Dict]:
        """
        Score headlines.

        Returns list of dicts with:
            positive, negative, neutral: float [0, 1]
            compound: float [-1, +1]  (= positive - negative)
            label: "positive" | "negative" | "neutral"
        """
        if not headlines:
            return []
        results: List[Dict] = []
        for i in range(0, len(headlines), batch_size):
            batch = headlines[i:i + batch_size]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                outputs = self.pipe(batch)
            for output in outputs:
                sm = {item["label"].lower(): item["score"] for item in output}
                pos = sm.get("positive", 0.0)
                neg = sm.get("negative", 0.0)
                neu = sm.get("neutral", 0.0)
                results.append({
                    "positive": round(pos, 4),
                    "negative": round(neg, 4),
                    "neutral": round(neu, 4),
                    "compound": round(pos - neg, 4),
                    "label": max(sm, key=sm.get),
                })
        return results


# ======================================================================
# 3. DAILY AGGREGATION
# ======================================================================

def _aggregate_daily(headline_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse per-headline rows → one row per date.

    Input columns:  date, headline, compound, positive, negative, neutral, label
    Output columns: date, sentiment_score, headline_count,
                    sentiment_std, positive_avg, negative_avg, neutral_avg
    """
    df = headline_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    daily = df.groupby("date").agg(
        sentiment_score=("compound", "mean"),
        headline_count=("compound", "count"),
        sentiment_std=("compound", "std"),
        positive_avg=("positive", "mean"),
        negative_avg=("negative", "mean"),
        neutral_avg=("neutral", "mean"),
    ).reset_index()

    daily["sentiment_std"] = daily["sentiment_std"].fillna(0)
    daily["sentiment_score"] = daily["sentiment_score"].round(4)
    daily.sort_values("date", inplace=True)
    daily.reset_index(drop=True, inplace=True)
    return daily


# ======================================================================
# 4. STOCK PRICE MERGE
# ======================================================================

def _fetch_stock_prices(ticker: str, lookback_days: int = 365) -> pd.DataFrame:
    """Fetch OHLCV data via yfinance."""
    if not _HAS_YFINANCE:
        raise RuntimeError("yfinance required: pip install yfinance")
    start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df


def _merge_sentiment_prices(
    sentiment_daily: pd.DataFrame,
    prices: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    """
    Merge daily sentiment with stock prices.
    Forward-fills sentiment on market days with no news.

    Output columns: date, ticker, sentiment_score, headline_count,
                    Open, High, Low, Close, Volume, ...
    """
    prices = prices.copy()
    prices.index.name = "date"
    prices = prices.reset_index()
    prices["date"] = pd.to_datetime(prices["date"])

    sentiment_daily["date"] = pd.to_datetime(sentiment_daily["date"])

    merged = pd.merge(prices, sentiment_daily, on="date", how="left")
    # Forward-fill sentiment for trading days without news
    fill_cols = ["sentiment_score", "headline_count", "sentiment_std",
                 "positive_avg", "negative_avg", "neutral_avg"]
    for col in fill_cols:
        if col in merged.columns:
            merged[col] = merged[col].ffill().fillna(0)

    merged.insert(1, "ticker", ticker)
    merged.sort_values("date", inplace=True)
    merged.reset_index(drop=True, inplace=True)
    return merged


# ======================================================================
# 5. MAIN PIPELINE CLASS
# ======================================================================

class SentimentPipeline:
    """
    End-to-end financial news sentiment pipeline.

    Steps:
        1. Fetch headlines (yfinance → Google RSS fallback)
        2. Score with FinBERT → compound scores in [-1, +1]
        3. Aggregate daily
        4. Merge with stock price data

    Output columns: date, ticker, sentiment_score, headline_count, ...
    """

    def __init__(self, finbert_device: int = -1, lookback_days: int = 365):
        self.lookback_days = lookback_days
        self._scorer = _FinBERTScorer(device=finbert_device)
        self._fetchers = [_YFinanceFetcher(), _GoogleRSSFetcher()]

    # ── Fetch headlines from all sources ──────────────────────────────
    def _fetch_headlines(self, ticker: str) -> List[Dict]:
        for fetcher in self._fetchers:
            items = fetcher.fetch(ticker)
            if items:
                return items
        logger.warning("No headlines found for %s", ticker)
        return []

    # ── Step 1-3: headlines → FinBERT → daily sentiment ──────────────
    def score_sentiment(self, ticker: str) -> pd.DataFrame:
        """
        Fetch headlines → FinBERT scoring → daily aggregation.

        Returns DataFrame: date, sentiment_score, headline_count, ...
        """
        headlines = self._fetch_headlines(ticker)
        if not headlines:
            return pd.DataFrame(columns=[
                "date", "sentiment_score", "headline_count",
            ])

        texts = [h["headline"] for h in headlines]
        scores = self._scorer.score(texts)

        rows = []
        for h, s in zip(headlines, scores):
            rows.append({"date": h["date"], "headline": h["headline"], **s})
        headline_df = pd.DataFrame(rows)

        daily = _aggregate_daily(headline_df)

        # Cache for later use
        cache_path = CACHE_DIR / f"{ticker.replace('.', '_')}_sentiment.csv"
        daily.to_csv(cache_path, index=False)
        logger.info("Sentiment cached → %s", cache_path)

        return daily

    # ── Step 4-5: merge with stock prices ────────────────────────────
    def run(self, ticker: str) -> pd.DataFrame:
        """
        Full pipeline: fetch → score → aggregate → merge with prices.

        Returns DataFrame with columns:
            date, ticker, sentiment_score, headline_count,
            Open, High, Low, Close, Volume, ...
        """
        logger.info("=" * 50)
        logger.info("  Sentiment pipeline: %s", ticker)
        logger.info("=" * 50)

        # Step 1-3: sentiment
        daily_sent = self.score_sentiment(ticker)

        # Step 4-5: stock prices + merge
        prices = _fetch_stock_prices(ticker, self.lookback_days)
        if prices.empty:
            logger.warning("No price data for %s", ticker)
            if daily_sent.empty:
                return pd.DataFrame()
            daily_sent.insert(0, "ticker", ticker)
            return daily_sent

        merged = _merge_sentiment_prices(daily_sent, prices, ticker)
        logger.info("  %s: %d rows after merge (%d with sentiment)",
                     ticker, len(merged),
                     int((merged["sentiment_score"] != 0).sum()))
        return merged

    # ── Batch mode: multiple tickers ─────────────────────────────────
    def run_batch(self, tickers: List[str]) -> pd.DataFrame:
        """Run pipeline for multiple tickers, return concatenated DataFrame."""
        all_dfs = []
        for ticker in tickers:
            try:
                df = self.run(ticker)
                if not df.empty:
                    all_dfs.append(df)
            except Exception as exc:
                logger.error("Sentiment pipeline failed for %s: %s", ticker, exc)
        if not all_dfs:
            return pd.DataFrame()
        return pd.concat(all_dfs, ignore_index=True)

    # ── Get headline-level detail (not aggregated) ───────────────────
    def get_headline_scores(self, ticker: str) -> pd.DataFrame:
        """
        Return per-headline FinBERT scores.

        Columns: ticker, date, headline, positive, negative, neutral,
                 compound, label
        """
        headlines = self._fetch_headlines(ticker)
        if not headlines:
            return pd.DataFrame()

        texts = [h["headline"] for h in headlines]
        scores = self._scorer.score(texts)

        rows = []
        for h, s in zip(headlines, scores):
            rows.append({
                "ticker": ticker,
                "date": h["date"],
                "headline": h["headline"],
                **s,
            })
        return pd.DataFrame(rows)

    # ── Sentiment-only DataFrame for ML pipeline integration ─────────
    def get_daily_for_features(self, ticker: str) -> pd.DataFrame:
        """
        Return sentiment DataFrame indexed by date, ready for merge with
        FeatureEngine._add_sentiment_features().

        Index: Date (DatetimeIndex)
        Columns: sentiment_score, headline_count, sentiment_std,
                 positive_avg, negative_avg, neutral_avg
        """
        daily = self.score_sentiment(ticker)
        if daily.empty:
            return daily
        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.set_index("date")
        daily.index.name = "Date"
        return daily


# ======================================================================
# 6. CLI
# ======================================================================

def main():
    import argparse
    import sys

    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from config import DEFAULT_UNIVERSE

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )

    ap = argparse.ArgumentParser(
        description="Financial news sentiment pipeline (FinBERT)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--ticker", type=str, help="Single ticker")
    grp.add_argument("--tickers", nargs="+", help="Multiple tickers")
    grp.add_argument("--universe", action="store_true",
                     help="Use default 20-stock universe")
    ap.add_argument("--lookback", type=int, default=365,
                    help="Days of price history (default: 365)")
    ap.add_argument("--headlines", action="store_true",
                    help="Show per-headline scores (--ticker only)")
    ap.add_argument("--output", "-o", type=str, default=None,
                    help="Save CSV to this path")
    ap.add_argument("--device", type=int, default=-1,
                    help="FinBERT device: -1=CPU, 0+=CUDA")
    args = ap.parse_args()

    pipe = SentimentPipeline(finbert_device=args.device,
                              lookback_days=args.lookback)

    if args.ticker:
        ticker = args.ticker.upper()

        if args.headlines:
            hdf = pipe.get_headline_scores(ticker)
            if hdf.empty:
                print(f"No headlines for {ticker}.")
                return
            print(f"\n  Per-headline FinBERT scores for {ticker}:")
            print(f"  {'Date':<14}{'Score':>8}{'Label':<12}  Headline")
            print("  " + "-" * 72)
            for _, r in hdf.iterrows():
                hl = r["headline"][:52] + ("…" if len(r["headline"]) > 52 else "")
                print(f"  {str(r['date'])[:10]:<14}{r['compound']:>+8.4f}"
                      f"  {r['label']:<12}{hl}")
            if args.output:
                hdf.to_csv(args.output, index=False)
                print(f"\n  Saved → {args.output}")
            return

        df = pipe.run(ticker)
        if df.empty:
            print(f"No data for {ticker}.")
            return

        # Print the core output columns
        print(f"\n  Sentiment + Price dataset for {ticker}:")
        print(f"  {'date':<14}{'ticker':<14}{'sentiment_score':>16}{'headline_count':>16}")
        print("  " + "-" * 60)
        for _, r in df.tail(20).iterrows():
            print(f"  {str(r['date'])[:10]:<14}{r['ticker']:<14}"
                  f"{r['sentiment_score']:>+16.4f}{int(r['headline_count']):>16}")

        if args.output:
            df.to_csv(args.output, index=False)
            print(f"\n  Saved → {args.output}")
        else:
            out = ROOT / "results" / f"sentiment_{ticker.replace('.', '_')}.csv"
            out.parent.mkdir(exist_ok=True)
            df.to_csv(out, index=False)
            print(f"\n  Saved → {out}")

    else:
        tickers = args.tickers if args.tickers else DEFAULT_UNIVERSE
        print(f"\nRunning sentiment pipeline for {len(tickers)} tickers …\n")

        df = pipe.run_batch(tickers)
        if df.empty:
            print("No results.")
            return

        # Summary per ticker
        summary = (df.groupby("ticker")
                     .agg(avg_sentiment=("sentiment_score", "mean"),
                          total_headlines=("headline_count", "sum"),
                          days=("date", "nunique"))
                     .sort_values("avg_sentiment", ascending=False)
                     .reset_index())
        print("=" * 66)
        print("  SENTIMENT SUMMARY")
        print("=" * 66)
        print(f"  {'Ticker':<14}{'Avg Sentiment':>16}{'Headlines':>12}{'Days':>8}")
        print("  " + "-" * 50)
        for _, r in summary.iterrows():
            print(f"  {r['ticker']:<14}{r['avg_sentiment']:>+16.4f}"
                  f"{int(r['total_headlines']):>12}{int(r['days']):>8}")
        print("=" * 66)

        out = args.output or str(ROOT / "results" / "sentiment_batch.csv")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"  Saved → {out}")


if __name__ == "__main__":
    main()
