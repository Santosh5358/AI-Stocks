"""
S&P 500 Scanner – Top-10 Stocks Most Likely to Increase Tomorrow
=================================================================

Scans ALL S&P 500 constituents through six stages:
    1. Download historical price data
    2. Calculate technical indicators & features
    3. Fetch latest news headlines
    4. Analyse sentiment (FinBERT / synthetic fallback)
    5. Run prediction through 4-model ensemble (RF, XGB, GB, LSTM)
    6. Return the top-N stocks ranked by P(price UP tomorrow)

Usage:
    # Full S&P 500 scan (default top 10)
    python sp500_scanner.py

    # Custom top-N, parallel workers, live sentiment
    python sp500_scanner.py --top 20 --workers 4 --live-sentiment

    # Quick test with a few tickers
    python sp500_scanner.py --test

    # Use a custom ticker list instead of S&P 500
    python sp500_scanner.py --tickers AAPL MSFT GOOGL NVDA TSLA
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ── Local imports ─────────────────────────────────────────────────────
from data.pipeline import DataPipeline
from features.engineering import FeatureEngineer
from news.sentiment import NewsSentimentAnalyzer
from models.base import BaseModel, SAVED_MODELS_DIR

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sp500_scanner")

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
#  1.  S&P 500 TICKER LIST
# ══════════════════════════════════════════════════════════════════════

def fetch_sp500_tickers() -> List[str]:
    """
    Scrape the current S&P 500 constituent list from Wikipedia.
    Falls back to a hardcoded list (as of 2024-06) if scraping fails.
    """
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(url, header=0)
        df = tables[0]
        tickers = df["Symbol"].str.strip().str.replace(".", "-", regex=False).tolist()
        logger.info("Fetched %d S&P 500 tickers from Wikipedia", len(tickers))
        return sorted(set(tickers))
    except Exception as exc:
        logger.warning("Wikipedia scrape failed (%s) – using hardcoded list", exc)
        return _hardcoded_sp500()


def _hardcoded_sp500() -> List[str]:
    """Fallback list – top ~500 tickers (truncated for brevity, replace
    with full list if needed)."""
    return sorted([
        "AAPL", "ABBV", "ABT", "ACN", "ADBE", "ADI", "ADM", "ADP", "ADSK",
        "AEE", "AEP", "AES", "AFL", "AIG", "AIZ", "AJG", "AKAM", "ALB",
        "ALGN", "ALK", "ALL", "ALLE", "AMAT", "AMCR", "AMD", "AME", "AMGN",
        "AMP", "AMT", "AMZN", "ANET", "ANSS", "AON", "AOS", "APA", "APD",
        "APH", "APTV", "ARE", "ATO", "ATVI", "AVB", "AVGO", "AVY", "AWK",
        "AXP", "AZO", "BA", "BAC", "BAX", "BBWI", "BBY", "BDX", "BEN",
        "BF-B", "BIIB", "BIO", "BK", "BKNG", "BKR", "BLK", "BMY", "BR",
        "BRK-B", "BRO", "BSX", "BWA", "BXP", "C", "CAG", "CAH", "CARR",
        "CAT", "CB", "CBOE", "CBRE", "CCI", "CCL", "CDAY", "CDNS", "CDW",
        "CE", "CEG", "CF", "CFG", "CHD", "CHRW", "CHTR", "CI", "CINF",
        "CL", "CLX", "CMA", "CMCSA", "CME", "CMG", "CMI", "CMS", "CNC",
        "CNP", "COF", "COO", "COP", "COST", "CPB", "CPRT", "CPT", "CRL",
        "CRM", "CSCO", "CSGP", "CSX", "CTAS", "CTLT", "CTRA", "CTSH",
        "CTVA", "CVS", "CVX", "CZR", "D", "DAL", "DD", "DE", "DFS",
        "DG", "DGX", "DHI", "DHR", "DIS", "DISH", "DLR", "DLTR", "DOV",
        "DOW", "DPZ", "DRI", "DTE", "DUK", "DVA", "DVN", "DXC", "DXCM",
        "EA", "EBAY", "ECL", "ED", "EFX", "EIX", "EL", "EMN", "EMR",
        "ENPH", "EOG", "EPAM", "EQIX", "EQR", "EQT", "ES", "ESS", "ETN",
        "ETR", "ETSY", "EVRG", "EW", "EXC", "EXPD", "EXPE", "EXR", "F",
        "FANG", "FAST", "FBHS", "FCX", "FDS", "FDX", "FE", "FFIV", "FIS",
        "FISV", "FITB", "FLT", "FMC", "FOX", "FOXA", "FRC", "FRT", "FTNT",
        "FTV", "GD", "GE", "GILD", "GIS", "GL", "GLW", "GM", "GNRC",
        "GOOG", "GOOGL", "GPC", "GPN", "GRMN", "GS", "GWW", "HAL", "HAS",
        "HBAN", "HCA", "HD", "HOLX", "HON", "HPE", "HPQ", "HRL", "HSIC",
        "HST", "HSY", "HUM", "HWM", "IBM", "ICE", "IDXX", "IEX", "IFF",
        "ILMN", "INCY", "INTC", "INTU", "INVH", "IP", "IPG", "IQV", "IR",
        "IRM", "ISRG", "IT", "ITW", "IVZ", "J", "JBHT", "JCI", "JKHY",
        "JNJ", "JNPR", "JPM", "K", "KDP", "KEY", "KEYS", "KHC", "KIM",
        "KLAC", "KMB", "KMI", "KMX", "KO", "KR", "L", "LDOS", "LEN",
        "LH", "LHX", "LIN", "LKQ", "LLY", "LMT", "LNC", "LNT", "LOW",
        "LRCX", "LUMN", "LUV", "LVS", "LW", "LYB", "LYV", "MA", "MAA",
        "MAR", "MAS", "MCD", "MCHP", "MCK", "MCO", "MDLZ", "MDT", "MET",
        "META", "MGM", "MHK", "MKC", "MKTX", "MLM", "MMC", "MMM", "MNST",
        "MO", "MOH", "MOS", "MPC", "MPWR", "MRK", "MRNA", "MRO", "MS",
        "MSCI", "MSFT", "MSI", "MTB", "MTCH", "MTD", "MU", "NCLH", "NDAQ",
        "NDSN", "NEE", "NEM", "NFLX", "NI", "NKE", "NOC", "NOW", "NRG",
        "NSC", "NTAP", "NTRS", "NUE", "NVDA", "NVR", "NWL", "NWS", "NWSA",
        "NXPI", "O", "ODFL", "OGN", "OKE", "OMC", "ON", "ORCL", "ORLY",
        "OTIS", "OXY", "PARA", "PAYC", "PAYX", "PCAR", "PCG", "PEAK",
        "PEG", "PEP", "PFE", "PFG", "PG", "PGR", "PH", "PHM", "PKG",
        "PKI", "PLD", "PM", "PNC", "PNR", "PNW", "POOL", "PPG", "PPL",
        "PRU", "PSA", "PSX", "PTC", "PVH", "PWR", "PXD", "PYPL", "QCOM",
        "QRVO", "RCL", "RE", "REG", "REGN", "RF", "RHI", "RJF", "RL",
        "RMD", "ROK", "ROL", "ROP", "ROST", "RSG", "RTX", "SBAC", "SBNY",
        "SBUX", "SCHW", "SEE", "SHW", "SIVB", "SJM", "SLB", "SNA", "SNPS",
        "SO", "SPG", "SPGI", "SRE", "STE", "STT", "STX", "STZ", "SWK",
        "SWKS", "SYF", "SYK", "SYY", "T", "TAP", "TDG", "TDY", "TECH",
        "TEL", "TER", "TFC", "TFX", "TGT", "TJX", "TMO", "TMUS", "TPR",
        "TRGP", "TRMB", "TROW", "TRV", "TSCO", "TSLA", "TSN", "TT",
        "TTWO", "TXN", "TXT", "TYL", "UAL", "UDR", "UHS", "ULTA", "UNH",
        "UNP", "UPS", "URI", "USB", "V", "VFC", "VICI", "VLO", "VMC",
        "VNO", "VRSK", "VRSN", "VRTX", "VTR", "VTRS", "VZ", "WAB", "WAT",
        "WBA", "WBD", "WDC", "WEC", "WELL", "WFC", "WHR", "WM", "WMB",
        "WMT", "WRB", "WRK", "WST", "WTW", "WY", "WYNN", "XEL", "XOM",
        "XRAY", "XYL", "YUM", "ZBH", "ZBRA", "ZION", "ZTS",
    ])


# ══════════════════════════════════════════════════════════════════════
#  2.  MODEL LOADER (one-time)
# ══════════════════════════════════════════════════════════════════════

MODEL_NAMES = ["RandomForest", "XGBoost", "GradientBoosting", "LSTM"]


def load_all_models() -> Dict[str, BaseModel]:
    """Load all pre-trained .pkl model files from models/saved/."""
    models: Dict[str, BaseModel] = {}
    for name in MODEL_NAMES:
        path = os.path.join(SAVED_MODELS_DIR, f"{name}.pkl")
        if os.path.exists(path):
            models[name] = BaseModel.load(path)
            logger.info("  Loaded %s", name)
        else:
            logger.warning("  %s.pkl not found – skipping", name)
    if not models:
        raise FileNotFoundError(
            "No trained models found in models/saved/. "
            "Run 'python ensemble_predictor.py --ticker AAPL' to train first."
        )
    return models


# ══════════════════════════════════════════════════════════════════════
#  3.  SINGLE TICKER SCORING
# ══════════════════════════════════════════════════════════════════════

def score_ticker(
    ticker: str,
    models: Dict[str, BaseModel],
    ensemble_weights: Optional[np.ndarray] = None,
    lookback_days: int = 365,
    use_live_sentiment: bool = False,
) -> Optional[Dict]:
    """
    Download data for *ticker*, build features, run every loaded model,
    and return the ensemble P(UP tomorrow).

    Returns None on any unrecoverable error (logged as warning).
    """
    try:
        # ── 1. Download OHLCV data ──────────────────────────────────
        end = datetime.today().strftime("%Y-%m-%d")
        start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

        dp = DataPipeline(ticker, start=start, end=end)
        df = dp.fetch()
        if df is None or df.empty:
            logger.warning("  %s – no data returned", ticker)
            return None
        df = DataPipeline.clean(df)

        if len(df) < 60:
            logger.warning("  %s – only %d rows, need ≥60", ticker, len(df))
            return None

        # ── 2. Earnings (best-effort) ───────────────────────────────
        earnings_df = pd.DataFrame()
        try:
            earnings_df = dp.fetch_earnings()
        except Exception:
            pass

        # ── 3 & 4. Sentiment ────────────────────────────────────────
        if use_live_sentiment:
            try:
                analyser = NewsSentimentAnalyzer()
                sentiment_df = analyser.build_daily_sentiment(ticker)
                if sentiment_df is None or sentiment_df.empty:
                    sentiment_df = NewsSentimentAnalyzer.generate_synthetic_sentiment(
                        df.index
                    )
            except Exception:
                sentiment_df = NewsSentimentAnalyzer.generate_synthetic_sentiment(
                    df.index
                )
        else:
            sentiment_df = NewsSentimentAnalyzer.generate_synthetic_sentiment(
                df.index
            )

        # ── 5. Feature engineering ──────────────────────────────────
        fe = FeatureEngineer(lag_days=5, rolling_windows=[5, 10, 20])
        df = fe.build(df, sentiment_df=sentiment_df, earnings_df=earnings_df)
        feature_cols = fe.get_feature_columns(df)

        if len(df) < 20:
            logger.warning("  %s – too few rows after feature build (%d)", ticker, len(df))
            return None

        # Scale
        scaler = StandardScaler()
        X_all = scaler.fit_transform(df[feature_cols].values)

        latest_date = df.index[-1]
        latest_close = float(df["Close"].iloc[-1])

        # ── 6. Model predictions ────────────────────────────────────
        prob_map: Dict[str, float] = {}
        prob_list: List[float] = []

        for name, m in models.items():
            try:
                if name == "LSTM":
                    probs = m.predict_proba(X_all)
                    p_up = float(probs[-1, 1])
                else:
                    probs = m.predict_proba(X_all[-1:, :])
                    p_up = float(probs[0, 1])
                prob_map[name] = round(p_up, 4)
                prob_list.append(p_up)
            except Exception as exc:
                logger.debug("  %s – %s failed: %s", ticker, name, exc)

        if not prob_list:
            logger.warning("  %s – all models failed", ticker)
            return None

        # ── Ensemble ────────────────────────────────────────────────
        if ensemble_weights is not None and len(ensemble_weights) == len(prob_list):
            w = ensemble_weights / ensemble_weights.sum()
        else:
            w = np.ones(len(prob_list)) / len(prob_list)

        ens_prob = float(np.dot(prob_list, w))

        return {
            "ticker": ticker,
            "date": str(latest_date.date()),
            "close": round(latest_close, 2),
            "prob_up_tomorrow": round(ens_prob, 4),
            "prediction": "UP" if ens_prob >= 0.5 else "DOWN",
            "model_probs": prob_map,
            "num_models": len(prob_list),
        }

    except Exception as exc:
        logger.warning("  %s – error: %s", ticker, exc)
        return None


# ══════════════════════════════════════════════════════════════════════
#  4.  DATA PRE-FETCH (parallel download)
# ══════════════════════════════════════════════════════════════════════

def prefetch_data(
    tickers: List[str],
    lookback_days: int = 365,
    workers: int = 8,
) -> None:
    """
    Download and cache OHLCV data for all tickers in parallel.
    This fills the parquet cache so score_ticker() reads locally.
    """
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    def _fetch_one(t: str) -> str:
        try:
            dp = DataPipeline(t, start=start, end=end)
            dp.fetch(use_cache=True)
            return f"{t}:OK"
        except Exception as exc:
            return f"{t}:FAIL({exc})"

    logger.info("Pre-fetching data for %d tickers with %d workers …", len(tickers), workers)
    done = 0
    total = len(tickers)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch_one, t): t for t in tickers}
        for fut in as_completed(futures):
            done += 1
            result = fut.result()
            if done % 50 == 0 or done == total:
                logger.info("  Pre-fetch progress: %d / %d", done, total)


# ══════════════════════════════════════════════════════════════════════
#  5.  MAIN SCANNER
# ══════════════════════════════════════════════════════════════════════

def scan(
    tickers: Optional[List[str]] = None,
    top_n: int = 10,
    workers: int = 8,
    lookback_days: int = 365,
    use_live_sentiment: bool = False,
    skip_prefetch: bool = False,
) -> pd.DataFrame:
    """
    Scan a list of tickers and return a DataFrame ranked by P(UP tomorrow).

    Parameters
    ----------
    tickers : list of str or None
        Tickers to scan.  None → full S&P 500.
    top_n : int
        How many top stocks to highlight (default 10).
    workers : int
        Parallel workers for data pre-fetch (default 8).
    lookback_days : int
        Days of historical data per ticker.
    use_live_sentiment : bool
        If True, fetch real news & run FinBERT; otherwise synthetic.
    skip_prefetch : bool
        If True, skip the parallel pre-fetch step.

    Returns
    -------
    pd.DataFrame  with ALL scanned tickers, sorted by prob_up_tomorrow desc.
    """
    wall_start = time.time()

    # ── Tickers ─────────────────────────────────────────────────────
    if tickers is None:
        tickers = fetch_sp500_tickers()
    logger.info("=" * 70)
    logger.info("  S&P 500 SCANNER – %d tickers", len(tickers))
    logger.info("=" * 70)

    # ── Load models (once) ──────────────────────────────────────────
    logger.info("Loading pre-trained models …")
    models = load_all_models()
    model_names = list(models.keys())
    logger.info("  Models ready: %s", ", ".join(model_names))

    # ── Parallel data download ──────────────────────────────────────
    if not skip_prefetch:
        prefetch_data(tickers, lookback_days=lookback_days, workers=workers)

    # ── Score each ticker ───────────────────────────────────────────
    results: List[Dict] = []
    failed: List[str] = []
    total = len(tickers)

    logger.info("Scoring %d tickers …", total)
    for i, ticker in enumerate(tickers, 1):
        res = score_ticker(
            ticker,
            models=models,
            lookback_days=lookback_days,
            use_live_sentiment=use_live_sentiment,
        )
        if res is not None:
            results.append(res)
        else:
            failed.append(ticker)

        # Progress every 25 tickers
        if i % 25 == 0 or i == total:
            logger.info(
                "  Scored %d / %d  (success=%d, fail=%d)",
                i, total, len(results), len(failed),
            )

    if not results:
        logger.error("No tickers produced valid predictions.")
        return pd.DataFrame()

    # ── Build results DataFrame ─────────────────────────────────────
    df = pd.DataFrame(results)
    df.sort_values("prob_up_tomorrow", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.index = df.index + 1  # 1-based rank
    df.index.name = "rank"

    # Expand per-model probabilities into columns
    model_df = pd.json_normalize(df["model_probs"])
    model_df.index = df.index
    df = pd.concat([df.drop(columns=["model_probs"]), model_df], axis=1)

    wall_elapsed = time.time() - wall_start

    # ── Display ─────────────────────────────────────────────────────
    top = df.head(top_n)

    print("\n")
    print("=" * 78)
    print(f"  TOP {top_n} STOCKS MOST LIKELY TO INCREASE TOMORROW")
    print(f"  Scanned {len(results)} / {total} tickers  |  "
          f"Failed: {len(failed)}  |  Time: {wall_elapsed:.1f}s")
    print("=" * 78)

    display_cols = ["ticker", "close", "prob_up_tomorrow", "prediction", "num_models"]
    # Add model prob columns if present
    for m in MODEL_NAMES:
        if m in df.columns:
            display_cols.append(m)

    print(top[display_cols].to_string())
    print("=" * 78)

    # ── Bottom 5 (least likely to go up) ────────────────────────────
    bottom = df.tail(5).iloc[::-1]
    print(f"\n  BOTTOM 5 – Least Likely to Increase:")
    print(bottom[["ticker", "close", "prob_up_tomorrow", "prediction"]].to_string())
    print()

    # ── Summary stats ───────────────────────────────────────────────
    n_up = (df["prediction"] == "UP").sum()
    n_down = (df["prediction"] == "DOWN").sum()
    avg_prob = df["prob_up_tomorrow"].mean()
    print(f"  Market breadth:  {n_up} UP  /  {n_down} DOWN  "
          f"(avg P(UP) = {avg_prob:.2%})")
    print(f"  Scan completed in {wall_elapsed:.1f} seconds\n")

    # ── Save to CSV ─────────────────────────────────────────────────
    csv_path = os.path.join(
        RESULTS_DIR,
        f"sp500_scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )
    df.to_csv(csv_path)
    logger.info("Full results saved to %s", csv_path)

    if failed:
        fail_path = os.path.join(RESULTS_DIR, "scan_failed_tickers.txt")
        with open(fail_path, "w") as f:
            f.write("\n".join(sorted(failed)))
        logger.info("Failed tickers (%d) saved to %s", len(failed), fail_path)

    return df


# ══════════════════════════════════════════════════════════════════════
#  6.  CLI
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="S&P 500 Scanner – find stocks most likely to increase tomorrow"
    )
    parser.add_argument(
        "--top", type=int, default=10,
        help="Number of top stocks to show (default: 10)",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Parallel workers for data download (default: 8)",
    )
    parser.add_argument(
        "--lookback", type=int, default=365,
        help="Days of historical data per ticker (default: 365)",
    )
    parser.add_argument(
        "--live-sentiment", action="store_true",
        help="Fetch real news and run FinBERT sentiment (slow)",
    )
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="Custom ticker list (overrides S&P 500)",
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Quick test mode – scan 10 major tickers only",
    )
    parser.add_argument(
        "--skip-prefetch", action="store_true",
        help="Skip parallel data pre-fetch (use existing cache only)",
    )
    args = parser.parse_args()

    if args.test:
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
                    "META", "TSLA", "JPM", "V", "UNH"]
    else:
        tickers = args.tickers  # None → will fetch S&P 500

    scan(
        tickers=tickers,
        top_n=args.top,
        workers=args.workers,
        lookback_days=args.lookback,
        use_live_sentiment=args.live_sentiment,
        skip_prefetch=args.skip_prefetch,
    )


if __name__ == "__main__":
    main()
