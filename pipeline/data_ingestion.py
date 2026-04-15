"""
pipeline/data_ingestion.py
==========================
Multi-source data ingestion with caching, cleaning, and labelling.
Sources: yfinance (OHLCV + fundamentals), market indices, VIX.
"""

from __future__ import annotations
import logging
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "pipeline_v2"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Indian market indices for cross-asset features
MARKET_INDICES = {
    "NIFTY50": "^NSEI",
    "SENSEX": "^BSESN",
    "NIFTY_BANK": "^NSEBANK",
    "INDIA_VIX": "^INDIAVIX",
}

# ── Module-level in-memory caches ────────────────────────────────────
# Shared across all DataIngestion instances within the same process.
# Avoids re-downloading the same 4 indices for every ticker in a batch scan.
_INDEX_MEM_CACHE: dict = {}          # name -> DataFrame
_INDEX_MEM_CACHE_TS: float = 0.0    # unix timestamp of last refresh
_INDEX_MEM_CACHE_TTL: float = 3600  # 1 hour

# Batch OHLCV memory cache: populated by prefetch_batch(), consumed by fetch_ohlcv()
_BATCH_OHLCV_CACHE: dict = {}        # ticker -> DataFrame
_BATCH_OHLCV_CACHE_TS: float = 0.0  # time the batch was fetched
_BATCH_OHLCV_CACHE_TTL: float = 3600  # 1 hour


class DataIngestion:
    """
    Fetches and aligns multi-source data for a single ticker.
    Returns a clean DataFrame with OHLCV + index features + fundamentals.
    """

    def __init__(self, ticker: str, start: str = "2020-01-01",
                 end: Optional[str] = None, cache: bool = True,
                 lookback_days: Optional[int] = None):
        self.ticker = ticker
        if lookback_days:
            self.start = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        else:
            self.start = start
        self.end = end or (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        self.use_cache = cache

    # ── Caching helpers ──────────────────────────────────────────────

    def _cache_key(self, tag: str) -> Path:
        h = hashlib.md5(f"{self.ticker}_{self.start}_{self.end}_{tag}".encode()).hexdigest()[:12]
        return CACHE_DIR / f"{tag}_{h}.parquet"

    def _read_cache(self, tag: str) -> Optional[pd.DataFrame]:
        p = self._cache_key(tag)
        if self.use_cache and p.exists():
            age_hrs = (datetime.now().timestamp() - p.stat().st_mtime) / 3600
            if age_hrs < 4:  # 4-hour cache validity
                try:
                    return pd.read_parquet(p)
                except Exception:
                    pass
        return None

    def _write_cache(self, tag: str, df: pd.DataFrame):
        if self.use_cache and not df.empty:
            try:
                df.to_parquet(self._cache_key(tag))
            except Exception:
                pass

    # ── Data fetchers ────────────────────────────────────────────────

    # ── Batch pre-fetch (class-level, call before scanning many tickers) ──

    @classmethod
    def prefetch_batch(cls, tickers: list, lookback_days: int = 500) -> None:
        """
        Batch-download OHLCV for *all* tickers in one yfinance call, then
        populate the in-memory batch cache.  Call this once before scanning
        many tickers to avoid per-ticker HTTP requests.
        """
        global _BATCH_OHLCV_CACHE, _BATCH_OHLCV_CACHE_TS
        import time as _time

        if not tickers:
            return

        start = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        end   = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        logger.info(f"Batch pre-fetching OHLCV for {len(tickers)} tickers...")
        try:
            df_all = yf.download(
                tickers, start=start, end=end,
                group_by="ticker", auto_adjust=True,
                progress=False, threads=True,
            )
            if df_all.empty:
                return
            for t in tickers:
                try:
                    sub = df_all[t] if len(tickers) > 1 else df_all
                    if sub is None or sub.empty:
                        continue
                    sub = sub[["Open", "High", "Low", "Close", "Volume"]].copy()
                    sub = sub.dropna(subset=["Close"])
                    sub.index = pd.to_datetime(sub.index).tz_localize(None)
                    sub.sort_index(inplace=True)
                    sub = sub[sub["Volume"] > 0]
                    pct = sub["Close"].pct_change().abs()
                    sub = sub[pct.fillna(0) < 0.50]
                    if not sub.empty:
                        _BATCH_OHLCV_CACHE[t] = sub
                except Exception:
                    pass
            _BATCH_OHLCV_CACHE_TS = _time.time()
            logger.info(f"Batch pre-fetch complete: {len(_BATCH_OHLCV_CACHE)} tickers cached")
        except Exception as exc:
            logger.warning(f"Batch pre-fetch failed: {exc}")

    def fetch_ohlcv(self) -> pd.DataFrame:
        """Fetch OHLCV data for the primary ticker."""
        import time as _time
        global _BATCH_OHLCV_CACHE, _BATCH_OHLCV_CACHE_TS

        # 1. Check in-memory batch cache (populated by prefetch_batch)
        if self.ticker in _BATCH_OHLCV_CACHE and \
                (_time.time() - _BATCH_OHLCV_CACHE_TS) < _BATCH_OHLCV_CACHE_TTL:
            return _BATCH_OHLCV_CACHE[self.ticker]

        # 2. Check file cache
        cached = self._read_cache("ohlcv")
        if cached is not None:
            return cached

        logger.info(f"Fetching OHLCV for {self.ticker}")
        tk = yf.Ticker(self.ticker)
        df = tk.history(start=self.start, end=self.end, auto_adjust=True)

        if df.empty:
            logger.warning(f"No data for {self.ticker}")
            return pd.DataFrame()

        # Standardise columns
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.sort_index(inplace=True)

        # Remove zero-volume days (holidays, glitches)
        df = df[df["Volume"] > 0]

        # Remove extreme outliers (>50% single-day move = data error)
        pct = df["Close"].pct_change().abs()
        df = df[pct.fillna(0) < 0.50]

        self._write_cache("ohlcv", df)
        return df

    def fetch_index_data(self) -> Dict[str, pd.DataFrame]:
        """Fetch market index data (shared in-memory cache avoids repeat downloads)."""
        import time as _time
        global _INDEX_MEM_CACHE, _INDEX_MEM_CACHE_TS

        # Serve from in-memory cache if fresh
        if _INDEX_MEM_CACHE and (_time.time() - _INDEX_MEM_CACHE_TS) < _INDEX_MEM_CACHE_TTL:
            return _INDEX_MEM_CACHE

        result = {}
        # Batch-download all 4 indices in one call
        symbols = list(MARKET_INDICES.values())
        names   = list(MARKET_INDICES.keys())
        try:
            df_all = yf.download(
                symbols, start=self.start, end=self.end,
                group_by="ticker", auto_adjust=True,
                progress=False, threads=True,
            )
            for name, symbol in MARKET_INDICES.items():
                try:
                    sub = df_all[symbol] if len(symbols) > 1 else df_all
                    if sub is not None and not sub.empty:
                        sub = sub[["Close", "Volume"]].copy()
                        sub.columns = [f"{name}_Close", f"{name}_Volume"]
                        sub.index = pd.to_datetime(sub.index).tz_localize(None)
                        result[name] = sub
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"Index batch download failed: {e}")
            # Per-ticker fallback
            for name, symbol in MARKET_INDICES.items():
                cached = self._read_cache(f"idx_{name}")
                if cached is not None:
                    result[name] = cached
                    continue
                try:
                    tk = yf.Ticker(symbol)
                    df = tk.history(start=self.start, end=self.end, auto_adjust=True)
                    if not df.empty:
                        df = df[["Close", "Volume"]].copy()
                        df.columns = [f"{name}_Close", f"{name}_Volume"]
                        df.index = pd.to_datetime(df.index).tz_localize(None)
                        self._write_cache(f"idx_{name}", df)
                        result[name] = df
                except Exception as e2:
                    logger.warning(f"Could not fetch {name}: {e2}")

        # Store in memory cache
        if result:
            _INDEX_MEM_CACHE.update(result)
            _INDEX_MEM_CACHE_TS = _time.time()

        return result

    def fetch_fundamentals(self) -> Dict:
        """Fetch basic data using fast_info only (avoids TRAILING_PEG_RATIO errors)."""
        try:
            tk = yf.Ticker(self.ticker)
            fi = tk.fast_info
            return {
                "pe_ratio": None,           # not available in fast_info
                "pb_ratio": None,
                "market_cap": getattr(fi, "market_cap", None),
                "dividend_yield": None,
                "beta": None,
                "sector": "Unknown",
                "industry": "Unknown",
            }
        except Exception:
            return {}

    # ── Labelling ────────────────────────────────────────────────────

    @staticmethod
    def add_labels(df: pd.DataFrame, horizon: int = 1,
                   dead_zone: float = 0.0) -> pd.DataFrame:
        """
        Add binary label: 1 = next-N-day close > today's close (UP), 0 = DOWN.
        Also adds forward return for analysis.

        Args:
            horizon: Number of days forward for direction label.
            dead_zone: Minimum absolute return to be labeled (e.g. 0.002 = 0.2%).
                       Rows with |return| < dead_zone get Target=NaN (excluded from training).
        """
        df = df.copy()
        df["Forward_Return"] = df["Close"].pct_change(horizon).shift(-horizon)
        df["Target"] = (df["Forward_Return"] > 0).astype(int)

        if dead_zone > 0:
            mask = df["Forward_Return"].abs() < dead_zone
            df.loc[mask, "Target"] = np.nan  # will be dropped during training

        return df

    # ── Main pipeline ────────────────────────────────────────────────

    def run(self, horizon: int = 1, dead_zone: float = 0.0) -> Tuple[pd.DataFrame, Dict]:
        """
        Full ingestion pipeline.
        Returns (df_with_index_features, fundamentals_dict).

        Args:
            horizon: Label horizon in trading days (1=next-day, 5=next-week).
            dead_zone: Minimum return magnitude to label (e.g. 0.002).
        """
        df = self.fetch_ohlcv()
        if df.empty:
            return df, {}

        # Merge index data
        indices = self.fetch_index_data()
        for name, idx_df in indices.items():
            df = df.join(idx_df, how="left")

        # Forward-fill index gaps (different trading calendars)
        idx_cols = [c for c in df.columns if any(n in c for n in MARKET_INDICES)]
        df[idx_cols] = df[idx_cols].ffill()

        # Add labels
        df = self.add_labels(df, horizon=horizon, dead_zone=dead_zone)

        # Drop rows with NaN in core columns
        df.dropna(subset=["Open", "High", "Low", "Close", "Volume", "Target"], inplace=True)

        fundamentals = self.fetch_fundamentals()

        logger.info(f"Ingested {len(df)} rows for {self.ticker} "
                     f"({df.index[0].date()} to {df.index[-1].date()})")
        return df, fundamentals
