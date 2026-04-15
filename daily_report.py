"""
Daily Market Report Generator
==============================
Generates an end-of-day Excel report containing:
  Sheet 1 – Market Summary (indices, market status)
  Sheet 2 – Stock Prices & Signals (live prices, AI buy/sell, change %)
  Sheet 3 – Sector Performance
  Sheet 4 – Price Predictions (next-day open/close for every stock)
  Sheet 5 – Technical Indicators (RSI, MACD, ADX, ATR, Bollinger bands)
  Sheet 6 – Fundamentals Snapshot (PE, PB, EPS, margins, debt)
  Sheet 7 – Top Buy & Sell Picks
  Sheet 8 – News Headlines

Usage:
    python daily_report.py                     # generate for default universe
    python daily_report.py --tickers TCS.NS RELIANCE.NS  # specific tickers
    python daily_report.py --output my_report.xlsx
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ── Project root on path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_UNIVERSE
from live_data import (
    fetch_batch_quotes,
    fetch_live_details,
    fetch_market_overview,
    fetch_news_headlines,
    fetch_sector_performance,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────────────────────────────────
def _safe(val, default=""):
    """Return *val* if truthy, else *default*."""
    return val if val is not None else default


def _pct(val):
    """Format a value as percentage."""
    if val is None:
        return ""
    try:
        return round(float(val) * 100, 2) if abs(float(val)) < 1 else round(float(val), 2)
    except (TypeError, ValueError):
        return ""


def _fmt_large(val):
    """Format large numbers into Cr / Lakh."""
    if val is None:
        return ""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return str(val)
    if v >= 1e7:
        return f"₹{v / 1e7:,.2f} Cr"
    elif v >= 1e5:
        return f"₹{v / 1e5:,.2f} Lakh"
    else:
        return f"₹{v:,.2f}"


# ──────────────────────────────────────────────────────────────────────
#  DATA COLLECTORS
# ──────────────────────────────────────────────────────────────────────

def collect_market_summary() -> pd.DataFrame:
    """Sheet 1: Market indices overview."""
    logger.info("Collecting market indices...")
    indices = fetch_market_overview()
    if not indices:
        return pd.DataFrame()
    rows = []
    for idx in indices:
        rows.append({
            "Index": idx.get("name", ""),
            "Symbol": idx.get("symbol", ""),
            "Price": round(idx.get("price", 0), 2),
            "Change": round(idx.get("change", 0), 2),
            "Change %": round(idx.get("change_pct", 0), 2),
        })
    df = pd.DataFrame(rows)
    # Add report metadata
    meta = pd.DataFrame([{
        "Index": "--- Report Generated ---",
        "Symbol": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Price": "",
        "Change": "",
        "Change %": "",
    }])
    return pd.concat([meta, df], ignore_index=True)


def collect_stock_prices_and_signals(tickers: List[str]) -> pd.DataFrame:
    """Sheet 2: Live prices + AI signal for each stock."""
    logger.info("Collecting live stock prices for %d tickers...", len(tickers))
    quotes_df = fetch_batch_quotes(tickers)
    if quotes_df.empty:
        return pd.DataFrame()

    # Get AI signals
    from stock_ranker import StockRanker
    ranker = StockRanker(use_live_sentiment=False)

    rows = []
    for _, q in quotes_df.iterrows():
        ticker = q.get("ticker", "")
        signal_data = {}
        try:
            result = ranker._score_one(ticker)
            if result:
                signal_data = result
        except Exception as e:
            logger.warning("Signal failed for %s: %s", ticker, e)

        rows.append({
            "Ticker": ticker,
            "Company": q.get("name", ""),
            "Live Price (₹)": round(q.get("price", 0) or 0, 2),
            "Change (₹)": round(q.get("change", 0) or 0, 2),
            "Change %": round(q.get("change_pct", 0) or 0, 2),
            "Volume": q.get("volume", ""),
            "Market Cap": q.get("market_cap", ""),
            "AI Signal": signal_data.get("recommendation", "N/A"),
            "Buy Probability": round(signal_data.get("buy_probability", 0), 4),
            "Composite Score": round(signal_data.get("score", 0), 4),
            "Risk Level": signal_data.get("risk_level", "N/A"),
            "Technical": round(signal_data.get("technical_strength", 0), 4),
            "Sentiment": round(signal_data.get("sentiment_score", 0), 4),
            "Momentum": round(signal_data.get("momentum", 0), 4),
        })

    return pd.DataFrame(rows)


def collect_sector_performance() -> pd.DataFrame:
    """Sheet 3: Sector performance."""
    logger.info("Collecting sector performance...")
    df = fetch_sector_performance()
    if df.empty:
        return pd.DataFrame()
    df = df.rename(columns={
        "sector": "Sector",
        "price": "Price",
        "change": "Change",
        "change_pct": "Change %",
    })
    return df.sort_values("Change %", ascending=False).reset_index(drop=True)


def collect_price_predictions(tickers: List[str]) -> pd.DataFrame:
    """Sheet 4: Next-day open/close predictions for each stock."""
    logger.info("Collecting price predictions for %d tickers...", len(tickers))
    from price_predictor import predict_next_day

    rows = []
    for ticker in tickers:
        try:
            pred = predict_next_day(ticker)
            if "error" in pred:
                rows.append({
                    "Ticker": ticker,
                    "Current Price (₹)": "",
                    "Predicted Open (₹)": "",
                    "Predicted Close (₹)": "",
                    "Open Change %": "",
                    "Close Change %": "",
                    "Direction": "",
                    "Predicted High (₹)": "",
                    "Predicted Low (₹)": "",
                    "Support (₹)": "",
                    "Resistance (₹)": "",
                    "Reliability": "",
                    "Clamped": "",
                    "Notes": pred["error"],
                })
                continue

            rows.append({
                "Ticker": ticker,
                "Current Price (₹)": pred.get("reference_price", ""),
                "Predicted Open (₹)": pred.get("predicted_open", ""),
                "Predicted Close (₹)": pred.get("predicted_close", ""),
                "Open Change %": pred.get("open_change_pct", ""),
                "Close Change %": pred.get("expected_change_pct", ""),
                "Direction": pred.get("predicted_direction", ""),
                "Predicted High (₹)": pred.get("predicted_high", ""),
                "Predicted Low (₹)": pred.get("predicted_low", ""),
                "Support (₹)": pred.get("support", ""),
                "Resistance (₹)": pred.get("resistance", ""),
                "Reliability": pred.get("reliability", ""),
                "Clamped": "Yes" if pred.get("was_clamped") else "No",
                "Notes": "",
            })
        except Exception as e:
            logger.warning("Prediction failed for %s: %s", ticker, e)
            rows.append({"Ticker": ticker, "Notes": str(e)})

    return pd.DataFrame(rows)


def collect_technical_indicators(tickers: List[str]) -> pd.DataFrame:
    """Sheet 5: Latest technical indicators for each stock."""
    logger.info("Collecting technical indicators for %d tickers...", len(tickers))
    from data.pipeline import DataPipeline
    from features.engineering import FeatureEngineer

    rows = []
    for ticker in tickers:
        try:
            start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
            dp = DataPipeline(ticker, start=start)
            df = dp.fetch(use_cache=True)
            df = DataPipeline.clean(df)
            fe = FeatureEngineer()
            df = fe.add_technical_indicators(df)
            df = fe.add_volume_features(df)
            df = fe.add_volatility_features(df)

            latest = df.iloc[-1]
            rows.append({
                "Ticker": ticker,
                "Close (₹)": round(float(latest.get("Close", 0)), 2),
                "RSI": round(float(latest.get("RSI", 0)), 2),
                "MACD": round(float(latest.get("MACD", 0)), 4),
                "MACD Signal": round(float(latest.get("MACD_Signal", 0)), 4),
                "ADX": round(float(latest.get("ADX", 0)), 2),
                "SMA 20": round(float(latest.get("SMA_20", 0)), 2),
                "SMA 50": round(float(latest.get("SMA_50", 0)), 2),
                "EMA 12": round(float(latest.get("EMA_12", 0)), 2),
                "EMA 26": round(float(latest.get("EMA_26", 0)), 2),
                "BB Upper": round(float(latest.get("Upper_BB", 0)), 2),
                "BB Lower": round(float(latest.get("Lower_BB", 0)), 2),
                "BB %B": round(float(latest.get("BB_Pct", 0)), 4),
                "ATR 14": round(float(latest.get("ATR_14", latest.get("ATR", 0))), 2),
                "ATR %": round(float(latest.get("ATR_Pct", 0)), 2),
                "MFI": round(float(latest.get("MFI", 0)), 2),
                "OBV": latest.get("OBV", ""),
                "Vol Ratio": round(float(latest.get("Volume_Ratio", 0)), 2),
            })
        except Exception as e:
            logger.warning("Technical indicators failed for %s: %s", ticker, e)
            rows.append({"Ticker": ticker, "Notes": str(e)})

    return pd.DataFrame(rows)


def collect_fundamentals(tickers: List[str]) -> pd.DataFrame:
    """Sheet 6: Key fundamentals for each stock."""
    logger.info("Collecting fundamentals for %d tickers...", len(tickers))

    rows = []
    for ticker in tickers:
        try:
            details = fetch_live_details(ticker)
            if "error" in details:
                rows.append({"Ticker": ticker, "Notes": details["error"]})
                continue

            q = details.get("quote", {})
            f = details.get("fundamentals", {})
            a = details.get("analyst", {})
            d = details.get("dividends", {})
            p = details.get("performance", {})
            c = details.get("company", {})

            rows.append({
                "Ticker": ticker,
                "Company": c.get("name", ""),
                "Sector": c.get("sector", ""),
                "Price (₹)": _safe(q.get("price"), 0),
                "Market Cap": _safe(q.get("market_cap"), ""),
                "PE Trailing": _safe(f.get("pe_trailing"), ""),
                "PE Forward": _safe(f.get("pe_forward"), ""),
                "PB Ratio": _safe(f.get("pb_ratio"), ""),
                "EPS Trailing": _safe(f.get("eps_trailing"), ""),
                "EPS Forward": _safe(f.get("eps_forward"), ""),
                "Revenue Growth": _pct(f.get("revenue_growth")),
                "Earnings Growth": _pct(f.get("earnings_growth")),
                "Profit Margin %": _pct(f.get("profit_margins")),
                "EBITDA Margin %": _pct(f.get("ebitda_margins")),
                "ROE %": _pct(f.get("roe")),
                "ROA %": _pct(f.get("roa")),
                "Debt/Equity": _safe(f.get("debt_to_equity"), ""),
                "Current Ratio": _safe(f.get("current_ratio"), ""),
                "Beta": _safe(f.get("beta"), ""),
                "Dividend Yield %": _pct(d.get("dividend_yield")),
                "52W High (₹)": _safe(p.get("52w_high"), ""),
                "52W Low (₹)": _safe(p.get("52w_low"), ""),
                "Analyst Rec": _safe(a.get("recommendation"), ""),
                "Target Price (₹)": _safe(a.get("target_mean"), ""),
            })
        except Exception as e:
            logger.warning("Fundamentals failed for %s: %s", ticker, e)
            rows.append({"Ticker": ticker, "Notes": str(e)})

    return pd.DataFrame(rows)


def collect_top_picks(stock_df: pd.DataFrame) -> pd.DataFrame:
    """Sheet 7: Top BUY and SELL picks summary."""
    if stock_df.empty or "AI Signal" not in stock_df.columns:
        return pd.DataFrame()

    buy = stock_df[stock_df["AI Signal"] == "BUY"].sort_values(
        "Buy Probability", ascending=False
    ).head(10).copy()
    sell = stock_df[stock_df["AI Signal"] == "SELL"].sort_values(
        "Buy Probability", ascending=True
    ).head(10).copy()
    hold = stock_df[stock_df["AI Signal"] == "HOLD"].head(10).copy()

    buy["Category"] = "🟢 TOP BUY"
    sell["Category"] = "🔴 TOP SELL"
    hold["Category"] = "🟡 HOLD"

    result = pd.concat([buy, sell, hold], ignore_index=True)
    cols = ["Category", "Ticker", "Company", "Live Price (₹)", "Change %",
            "AI Signal", "Buy Probability", "Risk Level", "Composite Score"]
    existing = [c for c in cols if c in result.columns]
    return result[existing]


def collect_news(tickers: List[str], max_per_ticker: int = 5) -> pd.DataFrame:
    """Sheet 8: Latest news headlines for each stock."""
    logger.info("Collecting news headlines for %d tickers...", len(tickers))

    rows = []
    for ticker in tickers:
        try:
            news = fetch_news_headlines(ticker, max_items=max_per_ticker)
            for item in news:
                rows.append({
                    "Ticker": ticker,
                    "Title": item.get("title", ""),
                    "Source": item.get("source", ""),
                    "Published": item.get("published", ""),
                    "Link": item.get("link", ""),
                })
        except Exception as e:
            logger.warning("News failed for %s: %s", ticker, e)

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["Ticker", "Title", "Source", "Published", "Link"]
    )


# ──────────────────────────────────────────────────────────────────────
#  EXCEL WRITER with formatting
# ──────────────────────────────────────────────────────────────────────

def _style_excel(writer: pd.ExcelWriter, sheet_name: str, df: pd.DataFrame):
    """Apply formatting to an Excel sheet."""
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    ws = writer.sheets[sheet_name]

    # Header styling
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    for col_idx, col_name in enumerate(df.columns, 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border

    # Auto-fit column widths
    for col_idx, col_name in enumerate(df.columns, 1):
        max_len = len(str(col_name))
        for row_idx in range(2, min(len(df) + 2, 100)):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 3, 40)

    # Data cell borders
    for row_idx in range(2, len(df) + 2):
        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.border = thin_border
            cell.alignment = Alignment(vertical="center")

    # Conditional color for "Change %" columns and "AI Signal"
    green_font = Font(color="007A33", bold=True)
    red_font = Font(color="CC0000", bold=True)

    for col_idx, col_name in enumerate(df.columns, 1):
        if "Change %" in col_name:
            for row_idx in range(2, len(df) + 2):
                cell = ws.cell(row=row_idx, column=col_idx)
                try:
                    val = float(cell.value)
                    cell.font = green_font if val >= 0 else red_font
                except (TypeError, ValueError):
                    pass
        if col_name == "AI Signal":
            buy_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
            sell_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
            hold_fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
            for row_idx in range(2, len(df) + 2):
                cell = ws.cell(row=row_idx, column=col_idx)
                val = str(cell.value).upper()
                if val == "BUY":
                    cell.fill = buy_fill
                    cell.font = green_font
                elif val == "SELL":
                    cell.fill = sell_fill
                    cell.font = red_font
                elif val == "HOLD":
                    cell.fill = hold_fill
        if col_name == "Direction":
            for row_idx in range(2, len(df) + 2):
                cell = ws.cell(row=row_idx, column=col_idx)
                val = str(cell.value).upper()
                if val == "UP":
                    cell.font = green_font
                elif val == "DOWN":
                    cell.font = red_font
        if col_name == "Reliability":
            high_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
            low_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
            med_fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
            for row_idx in range(2, len(df) + 2):
                cell = ws.cell(row=row_idx, column=col_idx)
                val = str(cell.value).upper()
                if val == "HIGH":
                    cell.fill = high_fill
                elif val == "LOW":
                    cell.fill = low_fill
                elif val == "MEDIUM":
                    cell.fill = med_fill

    # Freeze top row
    ws.freeze_panes = "A2"


# ──────────────────────────────────────────────────────────────────────
#  MAIN REPORT GENERATOR
# ──────────────────────────────────────────────────────────────────────

def generate_daily_report(
    tickers: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    return_bytes: bool = False,
) -> str:
    """
    Generate the full daily Excel report.

    Parameters
    ----------
    tickers : list, optional
        List of NSE tickers. Defaults to config.DEFAULT_UNIVERSE.
    output_path : str, optional
        Path for the Excel file. Defaults to reports/daily_report_YYYYMMDD_HHMMSS.xlsx.
    return_bytes : bool
        If True, return BytesIO object instead of saving to file (for Streamlit download).

    Returns
    -------
    str or BytesIO
        Path to the saved report, or BytesIO buffer if return_bytes=True.
    """
    if tickers is None:
        tickers = DEFAULT_UNIVERSE

    date_str = datetime.now().strftime("%Y-%m-%d")
    time_str = datetime.now().strftime("%H:%M:%S")
    logger.info("=" * 66)
    logger.info("  DAILY MARKET REPORT — %s %s", date_str, time_str)
    logger.info("  Tickers: %d stocks", len(tickers))
    logger.info("=" * 66)

    # ── Collect all data ──────────────────────────────────────────────
    market_df = collect_market_summary()
    stock_df = collect_stock_prices_and_signals(tickers)
    sector_df = collect_sector_performance()
    prediction_df = collect_price_predictions(tickers)
    technical_df = collect_technical_indicators(tickers)
    fundamentals_df = collect_fundamentals(tickers)
    top_picks_df = collect_top_picks(stock_df)
    news_df = collect_news(tickers, max_per_ticker=3)

    # ── Write to Excel ────────────────────────────────────────────────
    if return_bytes:
        buffer = BytesIO()
        target = buffer
    else:
        if output_path is None:
            fname = f"daily_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            output_path = str(REPORTS_DIR / fname)
        target = output_path

    sheets = [
        ("Market Summary", market_df),
        ("Stock Prices & Signals", stock_df),
        ("Sector Performance", sector_df),
        ("Price Predictions", prediction_df),
        ("Technical Indicators", technical_df),
        ("Fundamentals", fundamentals_df),
        ("Top Picks", top_picks_df),
        ("News Headlines", news_df),
    ]

    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        for sheet_name, df in sheets:
            if df.empty:
                # Write a placeholder
                pd.DataFrame({"Info": [f"No data available for {sheet_name}"]}).to_excel(
                    writer, sheet_name=sheet_name, index=False,
                )
            else:
                df.to_excel(writer, sheet_name=sheet_name, index=False)
                _style_excel(writer, sheet_name, df)

    if return_bytes:
        buffer.seek(0)
        logger.info("Report generated in memory (%d bytes)", buffer.getbuffer().nbytes)
        return buffer
    else:
        logger.info("Report saved to: %s", output_path)
        return output_path


# ──────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate daily market report (Excel)")
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="List of NSE tickers (e.g. TCS.NS RELIANCE.NS). Default: full universe.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output Excel file path. Default: reports/daily_report_<timestamp>.xlsx",
    )
    args = parser.parse_args()

    path = generate_daily_report(tickers=args.tickers, output_path=args.output)
    print(f"\n✅ Daily report saved to: {path}")
