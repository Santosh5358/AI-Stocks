"""
News Sentiment Scorer
=====================
Scores stocks based on financial news sentiment using FinBERT.

Data sources (tried in order):
    1. NewsAPI       – requires NEWSAPI_KEY env var
    2. Finnhub       – requires FINNHUB_KEY env var
    3. yfinance news – no key needed
    4. Google News RSS – no key needed

Sentiment model:
    ProsusAI/finbert  via HuggingFace transformers

Output schema
    ticker | date | sentiment_score | headline_count

Usage:
    # Score one ticker
    python news_sentiment_scorer.py --ticker AAPL

    # Score multiple tickers and rank by sentiment
    python news_sentiment_scorer.py --tickers AAPL MSFT GOOGL TSLA NVDA

    # Use the default 20-stock universe
    python news_sentiment_scorer.py --universe

    # Save results to CSV
    python news_sentiment_scorer.py --tickers AAPL MSFT --output results/sentiment.csv
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────
# Optional dependency detection
# ──────────────────────────────────────────────────────────────────────
try:
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, pipeline as hf_pipeline)
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False

try:
    import requests as _requests
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ======================================================================
# 1. NEWS FETCHERS
# ======================================================================

class _NewsAPIFetcher:
    """Fetch headlines from https://newsapi.org (requires free API key)."""

    BASE_URL = "https://newsapi.org/v2/everything"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def fetch(self, ticker: str, days_back: int = 7) -> List[Dict]:
        if not _HAS_REQUESTS:
            logger.warning("requests library not installed – NewsAPI unavailable")
            return []
        from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        params = {
            "q": f'"{ticker}" stock',
            "from": from_date,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 100,
            "apiKey": self.api_key,
        }
        try:
            resp = _requests.get(self.BASE_URL, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.error("NewsAPI request failed: %s", exc)
            return []

        articles = data.get("articles", [])
        items: List[Dict] = []
        for art in articles:
            title = (art.get("title") or "").strip()
            pub = art.get("publishedAt", "")
            if not title or title == "[Removed]":
                continue
            try:
                dt = pd.to_datetime(pub).strftime("%Y-%m-%d")
            except Exception:
                dt = datetime.utcnow().strftime("%Y-%m-%d")
            items.append({
                "headline": title,
                "date": dt,
                "source": art.get("source", {}).get("name", ""),
                "url": art.get("url", ""),
            })
        logger.info("NewsAPI: %d headlines for %s", len(items), ticker)
        return items


class _FinnhubFetcher:
    """Fetch company news from https://finnhub.io (requires free API key)."""

    BASE_URL = "https://finnhub.io/api/v1/company-news"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def fetch(self, ticker: str, days_back: int = 7) -> List[Dict]:
        if not _HAS_REQUESTS:
            logger.warning("requests library not installed – Finnhub unavailable")
            return []
        today = datetime.utcnow().strftime("%Y-%m-%d")
        from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        params = {
            "symbol": ticker.upper(),
            "from": from_date,
            "to": today,
            "token": self.api_key,
        }
        try:
            resp = _requests.get(self.BASE_URL, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.error("Finnhub request failed: %s", exc)
            return []

        if not isinstance(data, list):
            return []

        items: List[Dict] = []
        for art in data[:100]:
            title = (art.get("headline") or "").strip()
            ts = art.get("datetime", 0)
            if not title:
                continue
            try:
                dt = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")
            except Exception:
                dt = datetime.utcnow().strftime("%Y-%m-%d")
            items.append({
                "headline": title,
                "date": dt,
                "source": art.get("source", ""),
                "url": art.get("url", ""),
            })
        logger.info("Finnhub: %d headlines for %s", len(items), ticker)
        return items


class _YFinanceFetcher:
    """Fetch recent news headlines via yfinance (no API key)."""

    def fetch(self, ticker: str, **_) -> List[Dict]:
        if not _HAS_YFINANCE:
            return []
        logger.info("Fetching news for %s via yfinance …", ticker)
        stock = yf.Ticker(ticker)
        try:
            news = stock.news or []
        except Exception as exc:
            logger.error("yfinance news error: %s", exc)
            return []

        items: List[Dict] = []
        for item in news:
            content = item.get("content", item) if isinstance(item, dict) else item
            title = (content.get("title") or content.get("headline") or "").strip()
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
                items.append({
                    "headline": title,
                    "date": published,
                    "source": content.get("publisher", ""),
                    "url": content.get("link", content.get("url", "")),
                })
        logger.info("yfinance: %d headlines for %s", len(items), ticker)
        return items


class _GoogleRSSFetcher:
    """Fetch headlines from Google News RSS (no key, rate-limited)."""

    def fetch(self, ticker: str, **_) -> List[Dict]:
        if not _HAS_FEEDPARSER:
            return []
        url = (f"https://news.google.com/rss/search?q={ticker}+stock"
               f"&hl=en-US&gl=US&ceid=US:en")
        logger.info("RSS fetch for %s …", ticker)
        feed = feedparser.parse(url)
        items: List[Dict] = []
        for entry in feed.entries[:50]:
            title = (entry.get("title") or "").strip()
            pub = entry.get("published", "")
            try:
                pub = pd.to_datetime(pub).strftime("%Y-%m-%d")
            except Exception:
                pub = datetime.today().strftime("%Y-%m-%d")
            if title:
                items.append({
                    "headline": title,
                    "date": pub,
                    "source": entry.get("source", {}).get("title", ""),
                    "url": entry.get("link", ""),
                })
        logger.info("RSS: %d headlines for %s", len(items), ticker)
        return items


# ======================================================================
# 2. FinBERT SENTIMENT SCORER
# ======================================================================

class FinBERTScorer:
    """
    Lazy-loads the ProsusAI/finbert model and scores a list of headlines.
    Each headline is mapped to a compound score in [-1, +1].
    """

    MODEL_NAME = "ProsusAI/finbert"

    def __init__(self, device: int = -1):
        """
        Parameters
        ----------
        device : int
            -1 for CPU, 0+ for CUDA GPU index.
        """
        self.device = device
        self._pipeline = None

    @property
    def pipe(self):
        """Lazy-load the transformer pipeline on first use."""
        if self._pipeline is None:
            if not _HAS_TRANSFORMERS:
                raise RuntimeError(
                    "Install transformers & torch:  "
                    "pip install transformers torch"
                )
            logger.info("Loading FinBERT (%s) …", self.MODEL_NAME)
            tok = AutoTokenizer.from_pretrained(self.MODEL_NAME)
            mdl = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
            self._pipeline = hf_pipeline(
                "sentiment-analysis",
                model=mdl,
                tokenizer=tok,
                device=self.device,
                top_k=None,          # return all class probabilities
                truncation=True,
                max_length=512,
            )
            logger.info("FinBERT loaded.")
        return self._pipeline

    def score(self, headlines: List[str], batch_size: int = 16) -> List[Dict]:
        """
        Score a list of headline strings.

        Returns
        -------
        list[dict]
            Each dict has keys:
                positive  : float in [0, 1]
                negative  : float in [0, 1]
                neutral   : float in [0, 1]
                compound  : float in [-1, +1]  (= positive - negative)
                label     : str  ("positive" / "negative" / "neutral")
        """
        if not headlines:
            return []

        results: List[Dict] = []
        for i in range(0, len(headlines), batch_size):
            batch = headlines[i : i + batch_size]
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
                    "compound": round(pos - neg, 4),   # ∈ [-1, +1]
                    "label": max(sm, key=sm.get),
                })
        return results


# ======================================================================
# 3. AGGREGATOR  –  daily weighted sentiment
# ======================================================================

def _recency_weights(dates: pd.Series) -> np.ndarray:
    """
    Exponential recency weighting: more recent articles get higher weight.
    Weight = exp(-0.5 * days_ago).  Same-day articles get weight = 1.0.
    """
    most_recent = dates.max()
    days_ago = (most_recent - dates).dt.days.clip(lower=0)
    w = np.exp(-0.5 * days_ago.values.astype(float))
    return w


def aggregate_daily(
    headlines_df: pd.DataFrame,
    weighted: bool = True,
) -> pd.DataFrame:
    """
    Collapse per-headline rows into daily aggregates.

    Parameters
    ----------
    headlines_df : DataFrame
        Must have columns: date, compound (and optionally positive, negative, neutral).
    weighted : bool
        If True, apply recency-based exponential weighting within each day
        (articles published more recently within the day get higher weight).

    Returns
    -------
    DataFrame  with columns:
        date | sentiment_score | headline_count
        (plus sentiment_std, positive_avg, negative_avg, neutral_avg)
    """
    df = headlines_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    if weighted:
        # Within each day, weight by recency (intra-day ordering).
        # Since NewsAPI / Finnhub give publishedAt timestamps, articles
        # earlier in the day get slightly lower weight.
        df["weight"] = _recency_weights(df["date"])
    else:
        df["weight"] = 1.0

    grouped = df.groupby("date")

    def _wagg(g: pd.DataFrame) -> pd.Series:
        w = g["weight"].values
        w_sum = w.sum()
        if w_sum == 0:
            w_sum = 1.0
        score = np.average(g["compound"].values, weights=w)
        return pd.Series({
            "sentiment_score": round(float(score), 4),
            "headline_count": len(g),
            "sentiment_std": round(float(g["compound"].std()), 4)
                            if len(g) > 1 else 0.0,
            "positive_avg": round(float(np.average(g["positive"].values, weights=w)), 4)
                            if "positive" in g.columns else np.nan,
            "negative_avg": round(float(np.average(g["negative"].values, weights=w)), 4)
                            if "negative" in g.columns else np.nan,
            "neutral_avg": round(float(np.average(g["neutral"].values, weights=w)), 4)
                           if "neutral" in g.columns else np.nan,
        })

    daily = grouped.apply(_wagg).reset_index()
    daily.sort_values("date", inplace=True)
    daily.reset_index(drop=True, inplace=True)
    return daily


# ======================================================================
# 4. MAIN SCORER – public API
# ======================================================================

class NewsSentimentScorer:
    """
    End-to-end pipeline:
        fetch news  →  FinBERT scoring  →  daily aggregation  →  ranking.

    Usage::

        scorer = NewsSentimentScorer()                    # auto-detects API keys
        daily  = scorer.score_ticker("AAPL")              # single ticker
        ranked = scorer.score_and_rank(["AAPL", "MSFT"])  # multi-ticker ranking
    """

    def __init__(
        self,
        newsapi_key: Optional[str] = None,
        finnhub_key: Optional[str] = None,
        finbert_device: int = -1,
        days_back: int = 7,
    ):
        """
        Parameters
        ----------
        newsapi_key : str, optional
            NewsAPI key.  Falls back to env var ``NEWSAPI_KEY``.
        finnhub_key : str, optional
            Finnhub key.  Falls back to env var ``FINNHUB_KEY``.
        finbert_device : int
            -1 for CPU, 0+ for CUDA GPU.
        days_back : int
            How many days of news to fetch (for NewsAPI / Finnhub).
        """
        self.days_back = days_back

        # Build ordered fetcher chain
        self._fetchers: List[Tuple[str, object]] = []

        nkey = newsapi_key or os.environ.get("NEWSAPI_KEY", "")
        if nkey:
            self._fetchers.append(("NewsAPI", _NewsAPIFetcher(nkey)))

        fkey = finnhub_key or os.environ.get("FINNHUB_KEY", "")
        if fkey:
            self._fetchers.append(("Finnhub", _FinnhubFetcher(fkey)))

        self._fetchers.append(("yfinance", _YFinanceFetcher()))
        self._fetchers.append(("GoogleRSS", _GoogleRSSFetcher()))

        self._scorer = FinBERTScorer(device=finbert_device)

    # ------------------------------------------------------------------ #
    #  Fetching (tries sources in priority order)
    # ------------------------------------------------------------------ #
    def _fetch_headlines(self, ticker: str) -> List[Dict]:
        """Try each source until one returns results."""
        for name, fetcher in self._fetchers:
            items = fetcher.fetch(ticker, days_back=self.days_back)
            if items:
                logger.info("Using %s for %s (%d headlines)",
                            name, ticker, len(items))
                return items
        logger.warning("No headlines found for %s from any source", ticker)
        return []

    # ------------------------------------------------------------------ #
    #  Score single ticker
    # ------------------------------------------------------------------ #
    def score_ticker(self, ticker: str, weighted: bool = True) -> pd.DataFrame:
        """
        Fetch news → FinBERT score → daily aggregation for one ticker.

        Returns
        -------
        DataFrame with columns:
            ticker | date | sentiment_score | headline_count
            (+ sentiment_std, positive_avg, negative_avg, neutral_avg)
        """
        ticker = ticker.upper().strip()
        headlines = self._fetch_headlines(ticker)

        if not headlines:
            return pd.DataFrame(columns=[
                "ticker", "date", "sentiment_score", "headline_count",
                "sentiment_std", "positive_avg", "negative_avg", "neutral_avg",
            ])

        # FinBERT scoring
        texts = [h["headline"] for h in headlines]
        scores = self._scorer.score(texts)

        # Merge headline metadata + scores into a DataFrame
        rows = []
        for h, s in zip(headlines, scores):
            rows.append({
                "date": h["date"],
                "headline": h["headline"],
                "source": h.get("source", ""),
                **s,
            })
        hdf = pd.DataFrame(rows)

        # Daily aggregation
        daily = aggregate_daily(hdf, weighted=weighted)
        daily.insert(0, "ticker", ticker)
        return daily

    # ------------------------------------------------------------------ #
    #  Score & rank multiple tickers
    # ------------------------------------------------------------------ #
    def score_and_rank(
        self,
        tickers: List[str],
        weighted: bool = True,
    ) -> pd.DataFrame:
        """
        Score every ticker, then rank by **mean sentiment_score** descending.

        Returns
        -------
        DataFrame with columns:
            rank | ticker | avg_sentiment | total_headlines | latest_sentiment
            | latest_date | daily_detail (list of per-day rows)
        """
        all_daily: List[pd.DataFrame] = []
        for t in tickers:
            try:
                df = self.score_ticker(t, weighted=weighted)
                if not df.empty:
                    all_daily.append(df)
            except Exception as exc:
                logger.warning("Failed to score %s: %s", t, exc)

        if not all_daily:
            logger.warning("No results for any ticker.")
            return pd.DataFrame(columns=[
                "rank", "ticker", "avg_sentiment", "total_headlines",
                "latest_sentiment", "latest_date",
            ])

        combined = pd.concat(all_daily, ignore_index=True)

        # Per-ticker summary
        summary_rows = []
        for tk, grp in combined.groupby("ticker"):
            avg_sent = round(float(grp["sentiment_score"].mean()), 4)
            total_hl = int(grp["headline_count"].sum())
            latest = grp.loc[grp["date"].idxmax()]
            summary_rows.append({
                "ticker": tk,
                "avg_sentiment": avg_sent,
                "total_headlines": total_hl,
                "latest_sentiment": round(float(latest["sentiment_score"]), 4),
                "latest_date": latest["date"],
            })

        summary = pd.DataFrame(summary_rows)
        summary.sort_values("avg_sentiment", ascending=False, inplace=True)
        summary.reset_index(drop=True, inplace=True)
        summary.insert(0, "rank", range(1, len(summary) + 1))

        return summary, combined

    # ------------------------------------------------------------------ #
    #  Convenience: headline-level detail
    # ------------------------------------------------------------------ #
    def get_headline_scores(self, ticker: str) -> pd.DataFrame:
        """
        Return per-headline sentiment scores (not aggregated).

        Columns: ticker | date | headline | source | positive | negative
                 | neutral | compound | label
        """
        ticker = ticker.upper().strip()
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
                "source": h.get("source", ""),
                **s,
            })
        return pd.DataFrame(rows)


# ======================================================================
# 5. PRETTY PRINTING
# ======================================================================

def _print_ranking(summary: pd.DataFrame) -> None:
    """Print a nicely formatted ranking table to stdout."""
    print("\n" + "=" * 76)
    print("  STOCK SENTIMENT RANKING  (positive → negative)")
    print("=" * 76)
    print(f"  {'Rank':<6}{'Ticker':<8}{'Avg Sentiment':>15}"
          f"{'Headlines':>12}{'Latest Score':>15}{'Latest Date':>14}")
    print("-" * 76)
    for _, row in summary.iterrows():
        score = row["avg_sentiment"]
        # Color hint via text marker
        if score > 0.05:
            marker = "▲"
        elif score < -0.05:
            marker = "▼"
        else:
            marker = "●"
        print(f"  {int(row['rank']):<6}{row['ticker']:<8}{score:>+14.4f} {marker}"
              f"{int(row['total_headlines']):>11}"
              f"{row['latest_sentiment']:>+15.4f}"
              f"  {str(row['latest_date'])[:10]:>12}")
    print("=" * 76 + "\n")


def _print_daily(daily: pd.DataFrame, ticker: str) -> None:
    """Print daily sentiment breakdown for a single ticker."""
    sub = daily[daily["ticker"] == ticker].copy()
    if sub.empty:
        return
    print(f"\n  Daily sentiment for {ticker}:")
    print(f"  {'Date':<14}{'Score':>10}{'Headlines':>12}{'Std':>10}")
    print("  " + "-" * 46)
    for _, row in sub.iterrows():
        print(f"  {str(row['date'])[:10]:<14}{row['sentiment_score']:>+10.4f}"
              f"{int(row['headline_count']):>12}{row['sentiment_std']:>10.4f}")
    print()


# ======================================================================
# 6. CLI
# ======================================================================

def main():
    from config import DEFAULT_UNIVERSE

    parser = argparse.ArgumentParser(
        description="Score stocks by financial news sentiment using FinBERT.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--ticker", type=str, help="Single ticker to score")
    grp.add_argument("--tickers", nargs="+", help="Multiple tickers to score & rank")
    grp.add_argument("--universe", action="store_true",
                     help="Use default 20-stock universe")

    parser.add_argument("--days", type=int, default=7,
                        help="Days of news to fetch (default: 7)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Save results to CSV (optional)")
    parser.add_argument("--detail", action="store_true",
                        help="Print daily breakdown per ticker")
    parser.add_argument("--headlines", action="store_true",
                        help="Print per-headline scores for --ticker mode")
    parser.add_argument("--device", type=int, default=-1,
                        help="FinBERT device: -1=CPU, 0+=CUDA (default: -1)")
    parser.add_argument("--no-weight", action="store_true",
                        help="Disable recency weighting")
    args = parser.parse_args()

    scorer = NewsSentimentScorer(
        finbert_device=args.device,
        days_back=args.days,
    )

    if args.ticker:
        # ── Single ticker mode ──────────────────────────────────────
        ticker = args.ticker.upper()
        print(f"\nScoring {ticker} …")

        if args.headlines:
            hdf = scorer.get_headline_scores(ticker)
            if hdf.empty:
                print(f"No headlines found for {ticker}.")
                return
            print(f"\n  Per-headline scores for {ticker}:")
            print(f"  {'Date':<14}{'Score':>8}{'Label':<12}  Headline")
            print("  " + "-" * 70)
            for _, row in hdf.iterrows():
                hl = row["headline"][:50] + ("…" if len(row["headline"]) > 50 else "")
                print(f"  {str(row['date'])[:10]:<14}{row['compound']:>+8.4f}"
                      f"  {row['label']:<12}{hl}")
            print()
            if args.output:
                hdf.to_csv(args.output, index=False)
                print(f"  Saved to {args.output}")
            return

        daily = scorer.score_ticker(ticker, weighted=not args.no_weight)
        if daily.empty:
            print(f"No headlines found for {ticker}.")
            return

        print(f"\n  ticker | date       | sentiment_score | headline_count")
        print("  " + "-" * 56)
        for _, row in daily.iterrows():
            print(f"  {row['ticker']:<8}| {str(row['date'])[:10]:<11}"
                  f"| {row['sentiment_score']:>+15.4f} | {int(row['headline_count']):>14}")
        print()

        if args.output:
            daily.to_csv(args.output, index=False)
            print(f"  Saved to {args.output}")

    else:
        # ── Multi-ticker ranking mode ───────────────────────────────
        tickers = args.tickers if args.tickers else DEFAULT_UNIVERSE
        print(f"\nScoring {len(tickers)} tickers …\n")

        summary, combined = scorer.score_and_rank(
            tickers, weighted=not args.no_weight,
        )
        if summary.empty:
            print("No results.")
            return

        _print_ranking(summary)

        if args.detail:
            for t in summary["ticker"]:
                _print_daily(combined, t)

        # Save
        outdir = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(outdir, exist_ok=True)

        summary_path = args.output or os.path.join(outdir, "sentiment_ranking.csv")
        summary.to_csv(summary_path, index=False)
        print(f"  Ranking saved to {summary_path}")

        detail_path = os.path.join(outdir, "sentiment_daily.csv")
        combined.to_csv(detail_path, index=False)
        print(f"  Daily detail saved to {detail_path}")


if __name__ == "__main__":
    main()
