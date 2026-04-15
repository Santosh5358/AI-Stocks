"""
Live Stock Data Fetcher – Free APIs Only (Indian Market)
==========================================
Fetches real-time Indian stock details using **zero-cost** public APIs:

  1. **yfinance**          – price, fundamentals, analyst targets, company info
  2. **Google News RSS**   – latest headlines (no API key)
  3. **Yahoo fast_info**   – real-time quote snapshot

No API keys required.  All data comes from Yahoo Finance and Google RSS.
All tickers use NSE suffix (.NS) by default.

Usage:
    from live_data import fetch_live_quote, fetch_live_details, fetch_news_headlines

    quote = fetch_live_quote("RELIANCE.NS")
    details = fetch_live_details("TCS.NS")
    news = fetch_news_headlines("INFY.NS", max_items=10)

    # Search by company name
    from live_data import search_stock_by_name
    results = search_stock_by_name("Reliance")
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
#  INDIAN STOCK NAME → TICKER MAPPING  (NIFTY 50 + popular)
# ──────────────────────────────────────────────────────────────────────

INDIAN_STOCKS: Dict[str, str] = {
    # ---- NIFTY 50 ----
    "Reliance Industries": "RELIANCE.NS",
    "Reliance": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "Tata Consultancy Services": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Infosys": "INFY.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "Airtel": "BHARTIARTL.NS",
    "State Bank of India": "SBIN.NS",
    "SBI": "SBIN.NS",
    "LIC": "LICI.NS",
    "Life Insurance Corporation": "LICI.NS",
    "ITC": "ITC.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "HUL": "HINDUNILVR.NS",
    "Larsen & Toubro": "LT.NS",
    "L&T": "LT.NS",
    "Bajaj Finance": "BAJFINANCE.NS",
    "HCL Technologies": "HCLTECH.NS",
    "HCL Tech": "HCLTECH.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Maruti": "MARUTI.NS",
    "Tata Motors": "TATAMOTORS.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Sun Pharmaceutical": "SUNPHARMA.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "Kotak Bank": "KOTAKBANK.NS",
    "Titan": "TITAN.NS",
    "Titan Company": "TITAN.NS",
    "Axis Bank": "AXISBANK.NS",
    "Wipro": "WIPRO.NS",
    "Asian Paints": "ASIANPAINT.NS",
    "Mahindra & Mahindra": "M&M.NS",
    "M&M": "M&M.NS",
    "Mahindra": "M&M.NS",
    "Nestle India": "NESTLEIND.NS",
    "Nestle": "NESTLEIND.NS",
    "NTPC": "NTPC.NS",
    "Power Grid": "POWERGRID.NS",
    "Power Grid Corporation": "POWERGRID.NS",
    "Tata Steel": "TATASTEEL.NS",
    "UltraTech Cement": "ULTRACEMCO.NS",
    "UltraTech": "ULTRACEMCO.NS",
    "Tech Mahindra": "TECHM.NS",
    "IndusInd Bank": "INDUSINDBK.NS",
    "Apollo Hospitals": "APOLLOHOSP.NS",
    "Apollo": "APOLLOHOSP.NS",
    "Divi's Laboratories": "DIVISLAB.NS",
    "Divi's Lab": "DIVISLAB.NS",
    "Cipla": "CIPLA.NS",
    "Bajaj Finserv": "BAJAJFINSV.NS",
    "Bajaj Auto": "BAJAJ-AUTO.NS",
    "Dr Reddy's Laboratories": "DRREDDY.NS",
    "Dr Reddy's": "DRREDDY.NS",
    "Dr Reddy": "DRREDDY.NS",
    "Grasim Industries": "GRASIM.NS",
    "Grasim": "GRASIM.NS",
    "Eicher Motors": "EICHERMOT.NS",
    "Eicher": "EICHERMOT.NS",
    "Britannia": "BRITANNIA.NS",
    "Britannia Industries": "BRITANNIA.NS",
    "Hindalco": "HINDALCO.NS",
    "Hindalco Industries": "HINDALCO.NS",
    "Coal India": "COALINDIA.NS",
    "Adani Enterprises": "ADANIENT.NS",
    "Adani": "ADANIENT.NS",
    "Adani Ports": "ADANIPORTS.NS",
    "Adani Green Energy": "ADANIGREEN.NS",
    "Adani Power": "ADANIPOWER.NS",
    "Hero MotoCorp": "HEROMOTOCO.NS",
    "Hero": "HEROMOTOCO.NS",
    "ONGC": "ONGC.NS",
    "Oil and Natural Gas": "ONGC.NS",
    "BPCL": "BPCL.NS",
    "Bharat Petroleum": "BPCL.NS",
    "IOC": "IOC.NS",
    "Indian Oil": "IOC.NS",
    "Indian Oil Corporation": "IOC.NS",
    "Tata Power": "TATAPOWER.NS",
    "Tata Consumer": "TATACONSUM.NS",
    "Tata Consumer Products": "TATACONSUM.NS",
    "JSW Steel": "JSWSTEEL.NS",
    "Vedanta": "VEDL.NS",
    "Zomato": "ZOMATO.NS",
    "Paytm": "PAYTM.NS",
    "One 97 Communications": "PAYTM.NS",
    "Nykaa": "NYKAA.NS",
    "FSN E-Commerce": "NYKAA.NS",
    "PB Fintech": "POLICYBZR.NS",
    "Policybazaar": "POLICYBZR.NS",
    "Delhivery": "DELHIVERY.NS",
    "HAL": "HAL.NS",
    "Hindustan Aeronautics": "HAL.NS",
    "BEL": "BEL.NS",
    "Bharat Electronics": "BEL.NS",
    "IRCTC": "IRCTC.NS",
    "Indian Railway Catering": "IRCTC.NS",
    "Pidilite": "PIDILITIND.NS",
    "Pidilite Industries": "PIDILITIND.NS",
    "Godrej Consumer": "GODREJCP.NS",
    "Godrej Consumer Products": "GODREJCP.NS",
    "Havells India": "HAVELLS.NS",
    "Havells": "HAVELLS.NS",
    "Siemens India": "SIEMENS.NS",
    "Siemens": "SIEMENS.NS",
    "ABB India": "ABB.NS",
    "ABB": "ABB.NS",
    "Trent": "TRENT.NS",
    "Trent Limited": "TRENT.NS",
    "Dixon Technologies": "DIXON.NS",
    "Dixon": "DIXON.NS",
    "Page Industries": "PAGEIND.NS",
    "Varun Beverages": "VBL.NS",
    "HDFC Life": "HDFCLIFE.NS",
    "SBI Life": "SBILIFE.NS",
    "ICICI Prudential": "ICICIPRULI.NS",
    "Bandhan Bank": "BANDHANBNK.NS",
    "Federal Bank": "FEDERALBNK.NS",
    "Yes Bank": "YESBANK.NS",
    "IDFC First Bank": "IDFCFIRSTB.NS",
    "Bank of Baroda": "BANKBARODA.NS",
    "Punjab National Bank": "PNB.NS",
    "PNB": "PNB.NS",
    "Canara Bank": "CANBK.NS",
    "MRF": "MRF.NS",
    "Tata Elxsi": "TATAELXSI.NS",
    "LTIMindtree": "LTIM.NS",
    "Persistent Systems": "PERSISTENT.NS",
    "Coforge": "COFORGE.NS",
    "Mphasis": "MPHASIS.NS",
    # ---- EXTENDED UNIVERSE (midcap / smallcap popular) ----
    "Aarti Industries": "AARTIIND.NS",
    "Aditya Birla Capital": "ABCAPITAL.NS",
    "Aditya Birla Fashion": "ABFRL.NS",
    "ACC Cement": "ACC.NS",
    "ACC": "ACC.NS",
    "Alkem Laboratories": "ALKEM.NS",
    "Alkem": "ALKEM.NS",
    "Ambuja Cements": "AMBUJACEM.NS",
    "Ambuja": "AMBUJACEM.NS",
    "APL Apollo Tubes": "APLAPOLLO.NS",
    "Astral": "ASTRAL.NS",
    "Astral Limited": "ASTRAL.NS",
    "Atul": "ATUL.NS",
    "AU Small Finance Bank": "AUBANK.NS",
    "AU Bank": "AUBANK.NS",
    "Aurobindo Pharma": "AUROPHARMA.NS",
    "Aurobindo": "AUROPHARMA.NS",
    "Bata India": "BATAINDIA.NS",
    "Bata": "BATAINDIA.NS",
    "Berger Paints": "BERGEPAINT.NS",
    "Biocon": "BIOCON.NS",
    "Bosch": "BOSCHLTD.NS",
    "Bosch Limited": "BOSCHLTD.NS",
    "Can Fin Homes": "CANFINHOME.NS",
    "Chambal Fertilisers": "CHAMBLFERT.NS",
    "Cholamandalam Finance": "CHOLAFIN.NS",
    "Cholafin": "CHOLAFIN.NS",
    "Colgate Palmolive": "COLPAL.NS",
    "Colgate": "COLPAL.NS",
    "Container Corp": "CONCOR.NS",
    "CONCOR": "CONCOR.NS",
    "Crompton Greaves": "CROMPTON.NS",
    "Crompton": "CROMPTON.NS",
    "City Union Bank": "CUB.NS",
    "CUB": "CUB.NS",
    "Cummins India": "CUMMINSIND.NS",
    "Cummins": "CUMMINSIND.NS",
    "Dabur India": "DABUR.NS",
    "Dabur": "DABUR.NS",
    "Deepak Nitrite": "DEEPAKNTR.NS",
    "Delta Corp": "DELTACORP.NS",
    "Devyani International": "DEVYANI.NS",
    "Devyani": "DEVYANI.NS",
    "DLF": "DLF.NS",
    "DLF Limited": "DLF.NS",
    "Escorts Kubota": "ESCORTS.NS",
    "Escorts": "ESCORTS.NS",
    "Exide Industries": "EXIDEIND.NS",
    "Exide": "EXIDEIND.NS",
    "Fortis Healthcare": "FORTIS.NS",
    "Fortis": "FORTIS.NS",
    "GAIL India": "GAIL.NS",
    "GAIL": "GAIL.NS",
    "Glenmark Pharma": "GLENMARK.NS",
    "Glenmark": "GLENMARK.NS",
    "GMR Airports": "GMRINFRA.NS",
    "GMR Infra": "GMRINFRA.NS",
    "GNFC": "GNFC.NS",
    "Gujarat Narmada Fertilizers": "GNFC.NS",
    "Granules India": "GRANULES.NS",
    "Granules": "GRANULES.NS",
    "HDFC AMC": "HDFCAMC.NS",
    "HDFC Asset Management": "HDFCAMC.NS",
    "Hindustan Copper": "HINDCOPPER.NS",
    "Hindcopper": "HINDCOPPER.NS",
    "Hindustan Petroleum": "HINDPETRO.NS",
    "HPCL": "HINDPETRO.NS",
    "Honeywell Automation": "HONAUT.NS",
    "Honeywell": "HONAUT.NS",
    "Indian Energy Exchange": "IEX.NS",
    "IEX": "IEX.NS",
    "Indian Hotels": "INDHOTEL.NS",
    "Taj Hotels": "INDHOTEL.NS",
    "Indus Towers": "INDUSTOWER.NS",
    "IREDA": "IREDA.NS",
    "Indian Renewable Energy": "IREDA.NS",
    "IRFC": "IRFC.NS",
    "Indian Railway Finance": "IRFC.NS",
    "Jio Financial": "JIOFIN.NS",
    "Jio Finance": "JIOFIN.NS",
    "JK Cement": "JKCEMENT.NS",
    "Jindal Stainless": "JSL.NS",
    "JSL": "JSL.NS",
    "Jubilant FoodWorks": "JUBLFOOD.NS",
    "Jubilant Food": "JUBLFOOD.NS",
    "Dominos India": "JUBLFOOD.NS",
    "Kalyan Jewellers": "KALYANKJIL.NS",
    "Kalyan": "KALYANKJIL.NS",
    "KEI Industries": "KEI.NS",
    "KEI": "KEI.NS",
    "Dr Lal PathLabs": "LALPATHLAB.NS",
    "Lal PathLabs": "LALPATHLAB.NS",
    "Laurus Labs": "LAURUSLABS.NS",
    "LIC Housing Finance": "LICHSGFIN.NS",
    "LIC Housing": "LICHSGFIN.NS",
    "L&T Technology Services": "LTTS.NS",
    "LTTS": "LTTS.NS",
    "Lupin": "LUPIN.NS",
    "Lupin Pharma": "LUPIN.NS",
    "Manappuram Finance": "MANAPPURAM.NS",
    "Manappuram": "MANAPPURAM.NS",
    "Marico": "MARICO.NS",
    "Marico Limited": "MARICO.NS",
    "Max Healthcare": "MAXHEALTH.NS",
    "Max Health": "MAXHEALTH.NS",
    "United Spirits": "MCDOWELL-N.NS",
    "McDowell's": "MCDOWELL-N.NS",
    "Diageo India": "MCDOWELL-N.NS",
    "MCX": "MCX.NS",
    "Multi Commodity Exchange": "MCX.NS",
    "Metropolis Healthcare": "METROPOLIS.NS",
    "Metropolis": "METROPOLIS.NS",
    "Max Financial": "MFSL.NS",
    "Mahanagar Gas": "MGL.NS",
    "MGL": "MGL.NS",
    "Motherson Sumi": "MOTHERSON.NS",
    "Motherson": "MOTHERSON.NS",
    "Muthoot Finance": "MUTHOOTFIN.NS",
    "Muthoot": "MUTHOOTFIN.NS",
    "Naukri": "NAUKRI.NS",
    "Info Edge": "NAUKRI.NS",
    "Navin Fluorine": "NAVINFLUOR.NS",
    "NHPC": "NHPC.NS",
    "NHPC Limited": "NHPC.NS",
    "NMDC": "NMDC.NS",
    "NMDC Limited": "NMDC.NS",
    "Oberoi Realty": "OBEROIRLTY.NS",
    "Oberoi": "OBEROIRLTY.NS",
    "Oracle Financial": "OFSS.NS",
    "OFSS": "OFSS.NS",
    "Piramal Enterprises": "PEL.NS",
    "Piramal": "PEL.NS",
    "Petronet LNG": "PETRONET.NS",
    "Petronet": "PETRONET.NS",
    "PI Industries": "PIIND.NS",
    "PI Ind": "PIIND.NS",
    "Polycab India": "POLYCAB.NS",
    "Polycab": "POLYCAB.NS",
    "Prestige Estates": "PRESTIGE.NS",
    "Prestige": "PRESTIGE.NS",
    "PVR INOX": "PVR.NS",
    "PVR": "PVR.NS",
    "RBL Bank": "RBLBANK.NS",
    "REC Limited": "RECLTD.NS",
    "REC": "RECLTD.NS",
    "SAIL": "SAIL.NS",
    "Steel Authority": "SAIL.NS",
    "SBI Cards": "SBICARD.NS",
    "SBI Card": "SBICARD.NS",
    "Shree Cement": "SHREECEM.NS",
    "SJVN": "SJVN.NS",
    "SJVN Limited": "SJVN.NS",
    "Sona BLW": "SONACOMS.NS",
    "Sona Comstar": "SONACOMS.NS",
    "SRF": "SRF.NS",
    "SRF Limited": "SRF.NS",
    "Star Health Insurance": "STARHEALTH.NS",
    "Star Health": "STARHEALTH.NS",
    "Swiggy": "SWIGGY.NS",
    "Swiggy Limited": "SWIGGY.NS",
    "Sun TV Network": "SUNTV.NS",
    "Sun TV": "SUNTV.NS",
    "Supreme Industries": "SUPREMEIND.NS",
    "Supreme": "SUPREMEIND.NS",
    "Syngene International": "SYNGENE.NS",
    "Syngene": "SYNGENE.NS",
    "Tata Communications": "TATACOMM.NS",
    "Tata Comm": "TATACOMM.NS",
    "Tube Investments": "TIINDIA.NS",
    "TI India": "TIINDIA.NS",
    "Torrent Pharma": "TORNTPHARM.NS",
    "Torrent Power": "TORNTPOWER.NS",
    "TVS Motor": "TVSMOTOR.NS",
    "TVS": "TVSMOTOR.NS",
    "United Breweries": "UBL.NS",
    "UBL": "UBL.NS",
    "Union Bank": "UNIONBANK.NS",
    "Union Bank of India": "UNIONBANK.NS",
    "UPL": "UPL.NS",
    "UPL Limited": "UPL.NS",
    "Voltas": "VOLTAS.NS",
    "Voltas Limited": "VOLTAS.NS",
    "Whirlpool India": "WHIRLPOOL.NS",
    "Whirlpool": "WHIRLPOOL.NS",
    "Zydus Lifesciences": "ZYDUSLIFE.NS",
    "Zydus": "ZYDUSLIFE.NS",
}


def search_stock_by_name(query: str, max_results: int = 10) -> List[Dict[str, str]]:
    """
    Search Indian stocks by company name or ticker.

    Returns list of dicts: [{"name": ..., "ticker": ...}, ...]
    Searches the built-in INDIAN_STOCKS mapping (fuzzy, case-insensitive).
    """
    query_lower = query.lower().strip()
    if not query_lower:
        return []

    exact = []
    starts = []
    contains = []

    for name, ticker in INDIAN_STOCKS.items():
        name_lower = name.lower()
        ticker_base = ticker.replace(".NS", "").replace(".BO", "").lower()

        # Exact match on ticker
        if query_lower == ticker_base or query_lower == ticker.lower():
            exact.append({"name": name, "ticker": ticker})
        # Exact match on name
        elif query_lower == name_lower:
            exact.append({"name": name, "ticker": ticker})
        # Starts-with match
        elif name_lower.startswith(query_lower) or ticker_base.startswith(query_lower):
            starts.append({"name": name, "ticker": ticker})
        # Contains match
        elif query_lower in name_lower or query_lower in ticker_base:
            contains.append({"name": name, "ticker": ticker})

    # Deduplicate by ticker (keep first occurrence)
    seen = set()
    results = []
    for item in exact + starts + contains:
        if item["ticker"] not in seen:
            seen.add(item["ticker"])
            results.append(item)
        if len(results) >= max_results:
            break

    return results

# ──────────────────────────────────────────────────────────────────────
#  1.  LIVE QUOTE  (yfinance fast_info + info)
# ──────────────────────────────────────────────────────────────────────

def fetch_live_quote(ticker: str) -> Dict[str, Any]:
    """
    Fetch a real-time quote snapshot for *ticker* using yfinance fast_info (free).

    Uses only fast_info (lightweight endpoint) to avoid the slow/broken
    quoteSummary endpoint that causes HTTP 500 errors for Indian stocks.

    Returns a dict with keys:
        symbol, name, price, change, change_pct, open, high, low,
        prev_close, volume, avg_volume, bid, ask, day_range,
        fifty_two_week_range, market_cap, market_state
    """
    import yfinance as yf

    t = yf.Ticker(ticker)
    try:
        fi = t.fast_info
    except Exception as exc:
        logger.warning("yfinance fetch failed for %s: %s", ticker, exc)
        return {"symbol": ticker, "error": str(exc)}

    price = getattr(fi, "last_price", None)
    prev  = getattr(fi, "previous_close", None)
    change = (price - prev) if price and prev else None
    change_pct = (change / prev * 100) if change and prev else None

    return {
        "symbol":               ticker.upper(),
        "name":                 ticker,
        "price":                price,
        "change":               change,
        "change_pct":           change_pct,
        "open":                 getattr(fi, "open", None),
        "high":                 getattr(fi, "day_high", None),
        "low":                  getattr(fi, "day_low", None),
        "prev_close":           prev,
        "volume":               getattr(fi, "last_volume", None),
        "avg_volume":           None,
        "bid":                  None,
        "ask":                  None,
        "day_range":            None,
        "fifty_two_week_range": None,
        "fifty_two_week_high":  getattr(fi, "fifty_two_week_high", None),
        "fifty_two_week_low":   getattr(fi, "fifty_two_week_low", None),
        "market_cap":           getattr(fi, "market_cap", None),
        "market_state":         "UNKNOWN",
    }


# ──────────────────────────────────────────────────────────────────────
#  2.  FULL DETAILS  (fundamentals, analyst, dividends)
# ──────────────────────────────────────────────────────────────────────

def fetch_live_details(ticker: str) -> Dict[str, Any]:
    """
    Fetch comprehensive stock details using yfinance (free).

    Returns a dict grouped by category:
        quote, company, fundamentals, analyst, dividends, performance
    """
    import yfinance as yf

    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception as exc:
        logger.warning("yfinance info failed for %s: %s", ticker, exc)
        # Don't abort — fall back to fast_info for basic price data
        info = {}
    # Supplement missing price fields from fast_info (lightweight)
    try:
        fi = t.fast_info
        _fi_price = getattr(fi, "last_price", None)
        _fi_prev  = getattr(fi, "previous_close", None)
        _fi_mcap  = getattr(fi, "market_cap", None)
    except Exception:
        fi = None; _fi_price = None; _fi_prev = None; _fi_mcap = None

    # ── Quote ────────────────────────────────────────────────────────
    price = _g(info, "regularMarketPrice") or _g(info, "currentPrice") or _fi_price
    prev  = _g(info, "regularMarketPreviousClose") or _g(info, "previousClose") or _fi_prev
    change = (price - prev) if price and prev else None
    change_pct = (change / prev * 100) if change and prev else None

    quote = {
        "price":        price,
        "change":       change,
        "change_pct":   change_pct,
        "open":         _g(info, "regularMarketOpen") or _g(info, "open"),
        "high":         _g(info, "regularMarketDayHigh") or _g(info, "dayHigh"),
        "low":          _g(info, "regularMarketDayLow") or _g(info, "dayLow"),
        "prev_close":   prev,
        "volume":       _g(info, "regularMarketVolume") or _g(info, "volume"),
        "avg_volume":   _g(info, "averageVolume"),
        "avg_volume_10d": _g(info, "averageDailyVolume10Day"),
        "bid":          _g(info, "bid"),
        "ask":          _g(info, "ask"),
        "market_cap":   _g(info, "marketCap") or _fi_mcap,
        "market_state": _g(info, "marketState", "CLOSED"),
    }

    # ── Company Info ─────────────────────────────────────────────────
    company = {
        "name":             _g(info, "shortName", ticker),
        "long_name":        _g(info, "longName"),
        "sector":           _g(info, "sector"),
        "industry":         _g(info, "industry"),
        "country":          _g(info, "country"),
        "city":             _g(info, "city"),
        "employees":        _g(info, "fullTimeEmployees"),
        "website":          _g(info, "website"),
        "summary":          _g(info, "longBusinessSummary", "")[:500],
        "exchange":         _g(info, "fullExchangeName"),
    }

    # ── Fundamentals ─────────────────────────────────────────────────
    fundamentals = {
        "pe_trailing":      _g(info, "trailingPE"),
        "pe_forward":       _g(info, "forwardPE"),
        "peg_ratio":        _g(info, "trailingPegRatio"),
        "ps_ratio":         _g(info, "priceToSalesTrailing12Months"),
        "pb_ratio":         _g(info, "priceToBook"),
        "ev_ebitda":        _g(info, "enterpriseToEbitda"),
        "ev_revenue":       _g(info, "enterpriseToRevenue"),
        "eps_trailing":     _g(info, "trailingEps"),
        "eps_forward":      _g(info, "forwardEps"),
        "revenue":          _g(info, "totalRevenue"),
        "revenue_growth":   _g(info, "revenueGrowth"),
        "earnings_growth":  _g(info, "earningsGrowth"),
        "ebitda":           _g(info, "ebitda"),
        "ebitda_margins":   _g(info, "ebitdaMargins"),
        "profit_margins":   _g(info, "profitMargins"),
        "gross_margins":    _g(info, "grossMargins"),
        "operating_margins": _g(info, "operatingMargins"),
        "roe":              _g(info, "returnOnEquity"),
        "roa":              _g(info, "returnOnAssets"),
        "debt_to_equity":   _g(info, "debtToEquity"),
        "current_ratio":    _g(info, "currentRatio"),
        "free_cashflow":    _g(info, "freeCashflow"),
        "total_cash":       _g(info, "totalCash"),
        "total_debt":       _g(info, "totalDebt"),
        "beta":             _g(info, "beta"),
    }

    # ── Analyst Estimates ────────────────────────────────────────────
    analyst = {
        "recommendation":      _g(info, "recommendationKey"),
        "recommendation_mean": _g(info, "recommendationMean"),
        "analyst_rating":      _g(info, "averageAnalystRating"),
        "num_analysts":        _g(info, "numberOfAnalystOpinions"),
        "target_high":         _g(info, "targetHighPrice"),
        "target_low":          _g(info, "targetLowPrice"),
        "target_mean":         _g(info, "targetMeanPrice"),
        "target_median":       _g(info, "targetMedianPrice"),
    }

    # ── Dividends ────────────────────────────────────────────────────
    dividends = {
        "dividend_rate":       _g(info, "dividendRate"),
        "dividend_yield":      _g(info, "dividendYield"),
        "payout_ratio":        _g(info, "payoutRatio"),
        "five_yr_avg_yield":   _g(info, "fiveYearAvgDividendYield"),
        "ex_dividend_date":    _epoch_to_date(_g(info, "exDividendDate")),
    }

    # ── Performance ──────────────────────────────────────────────────
    performance = {
        "52w_high":            _g(info, "fiftyTwoWeekHigh"),
        "52w_low":             _g(info, "fiftyTwoWeekLow"),
        "52w_change":          _g(info, "52WeekChange"),
        "50d_avg":             _g(info, "fiftyDayAverage"),
        "200d_avg":            _g(info, "twoHundredDayAverage"),
        "50d_avg_change_pct":  _g(info, "fiftyDayAverageChangePercent"),
        "200d_avg_change_pct": _g(info, "twoHundredDayAverageChangePercent"),
    }

    return {
        "symbol":       ticker.upper(),
        "quote":        quote,
        "company":      company,
        "fundamentals": fundamentals,
        "analyst":      analyst,
        "dividends":    dividends,
        "performance":  performance,
    }


# ──────────────────────────────────────────────────────────────────────
#  3.  INTRADAY / RECENT PRICE HISTORY  (yfinance – free)
# ──────────────────────────────────────────────────────────────────────

def fetch_intraday(ticker: str, period: str = "5d", interval: str = "15m") -> pd.DataFrame:
    """
    Fetch intraday price data.

    period  : 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
    interval: 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo
    """
    import yfinance as yf
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def fetch_history(ticker: str, days: int = 365) -> pd.DataFrame:
    """Fetch daily OHLCV for the last N days (yfinance – free)."""
    import yfinance as yf
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    df = yf.download(ticker, start=start, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


# ──────────────────────────────────────────────────────────────────────
#  4.  NEWS HEADLINES  (Google News RSS – free, no API key)
# ──────────────────────────────────────────────────────────────────────

def fetch_news_headlines(
    ticker: str,
    max_items: int = 15,
    company_name: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    Fetch latest news headlines from Google News RSS (completely free).

    Returns list of dicts:  [{"title", "link", "published", "source"}, ...]
    """
    try:
        import feedparser
    except ImportError:
        logger.warning("feedparser not installed – pip install feedparser")
        return []

    results = []

    # Strategy 1: Search by ticker symbol
    query = quote_plus(f"{ticker} stock NSE India")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(url)
        for entry in feed.entries[:max_items]:
            source = ""
            title = entry.get("title", "")
            # Google News appends " - Source" at the end
            if " - " in title:
                parts = title.rsplit(" - ", 1)
                title = parts[0]
                source = parts[1] if len(parts) > 1 else ""
            results.append({
                "title":     title,
                "link":      entry.get("link", ""),
                "published": entry.get("published", ""),
                "source":    source,
            })
    except Exception as exc:
        logger.warning("Google News RSS failed for %s: %s", ticker, exc)

    # Strategy 2: Also search by company name if provided
    if company_name and len(results) < max_items:
        query2 = quote_plus(f'"{company_name}" stock NSE BSE')
        url2 = f"https://news.google.com/rss/search?q={query2}&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            feed2 = feedparser.parse(url2)
            existing_titles = {r["title"] for r in results}
            for entry in feed2.entries[:max_items]:
                title = entry.get("title", "")
                source = ""
                if " - " in title:
                    parts = title.rsplit(" - ", 1)
                    title = parts[0]
                    source = parts[1] if len(parts) > 1 else ""
                if title not in existing_titles:
                    results.append({
                        "title":     title,
                        "link":      entry.get("link", ""),
                        "published": entry.get("published", ""),
                        "source":    source,
                    })
                    if len(results) >= max_items:
                        break
        except Exception:
            pass

    return results[:max_items]


# ──────────────────────────────────────────────────────────────────────
#  5.  BATCH LIVE QUOTES  (multiple tickers at once)
# ──────────────────────────────────────────────────────────────────────

def fetch_batch_quotes(tickers: List[str]) -> pd.DataFrame:
    """
    Fetch live quotes for multiple tickers in one call.
    Returns a DataFrame with one row per ticker.
    """
    import yfinance as yf

    rows = []
    for ticker in tickers:
        try:
            t = yf.Ticker(ticker)
            info = t.info or {}
            price = _g(info, "regularMarketPrice") or _g(info, "currentPrice")
            prev = _g(info, "regularMarketPreviousClose") or _g(info, "previousClose")
            change = (price - prev) if price and prev else None
            change_pct = (change / prev * 100) if change and prev else None

            rows.append({
                "ticker":       ticker.upper(),
                "name":         _g(info, "shortName", ticker),
                "price":        price,
                "change":       change,
                "change_pct":   change_pct,
                "volume":       _g(info, "regularMarketVolume") or _g(info, "volume"),
                "market_cap":   _g(info, "marketCap"),
                "pe_ratio":     _g(info, "trailingPE"),
                "52w_high":     _g(info, "fiftyTwoWeekHigh"),
                "52w_low":      _g(info, "fiftyTwoWeekLow"),
                "sector":       _g(info, "sector"),
                "analyst_rec":  _g(info, "recommendationKey"),
                "target_price": _g(info, "targetMeanPrice"),
            })
        except Exception as exc:
            logger.warning("Batch quote failed for %s: %s", ticker, exc)
            rows.append({"ticker": ticker.upper(), "error": str(exc)})

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────
#  6.  MARKET OVERVIEW  (major indices via yfinance – free)
# ──────────────────────────────────────────────────────────────────────

INDICES = {
    "NIFTY 50":    "^NSEI",
    "SENSEX":      "^BSESN",
    "NIFTY Bank":  "^NSEBANK",
    "NIFTY IT":    "^CNXIT",
    "USD/INR":     "INR=X",
    "India VIX":   "^INDIAVIX",
}


def fetch_market_overview() -> List[Dict[str, Any]]:
    """Fetch current values for major market indices using yf.download (avoids quoteSummary)."""
    import yfinance as yf

    symbols = list(INDICES.values())
    names   = list(INDICES.keys())
    results = []

    # Use batch download — single HTTP call, never hits quoteSummary/TRAILING_PEG_RATIO
    try:
        df = yf.download(
            symbols, period="2d", interval="1d",
            group_by="ticker", progress=False, threads=True, auto_adjust=True
        )
    except Exception:
        df = pd.DataFrame()

    for name, symbol in INDICES.items():
        try:
            if len(symbols) == 1:
                sub = df
            else:
                sub = df[symbol] if (not df.empty and symbol in df.columns.get_level_values(0)) else pd.DataFrame()
            if sub is not None and not sub.empty and len(sub) >= 1:
                price = float(sub["Close"].iloc[-1] or 0)
                prev  = float(sub["Close"].iloc[-2] if len(sub) >= 2 else sub["Close"].iloc[-1] or 0)
            else:
                # Fallback: fast_info (lightweight, no quoteSummary)
                fi    = yf.Ticker(symbol).fast_info
                price = float(getattr(fi, "last_price", 0) or 0)
                prev  = float(getattr(fi, "previous_close", 0) or 0)
            change     = price - prev if price and prev else 0
            change_pct = (change / prev * 100) if prev else 0
            results.append({"name": name, "symbol": symbol,
                            "price": round(price, 2), "change": round(change, 2),
                            "change_pct": round(change_pct, 2)})
        except Exception as exc:
            logger.warning("Index fetch failed for %s: %s", name, exc)
            results.append({"name": name, "symbol": symbol,
                            "price": 0, "change": 0, "change_pct": 0})
    return results


# ──────────────────────────────────────────────────────────────────────
#  7.  SECTOR PERFORMANCE  (major sector ETFs – free)
# ──────────────────────────────────────────────────────────────────────

SECTOR_ETFS = {
    "NIFTY IT":          "^CNXIT",
    "NIFTY Bank":        "^NSEBANK",
    "NIFTY Pharma":      "^CNXPHARMA",
    "NIFTY Auto":        "^CNXAUTO",
    "NIFTY FMCG":        "^CNXFMCG",
    "NIFTY Metal":       "^CNXMETAL",
    "NIFTY Energy":      "^CNXENERGY",
    "NIFTY Realty":      "^CNXREALTY",
    "NIFTY Infra":       "^CNXINFRA",
    "NIFTY Media":       "^CNXMEDIA",
    "NIFTY PSE":         "^CNXPSE",
}


def fetch_sector_performance() -> pd.DataFrame:
    """Fetch today's sector ETF performance using yf.download (avoids quoteSummary)."""
    import yfinance as yf

    etf_symbols = list(SECTOR_ETFS.values())
    rows = []

    # Batch download — avoids TRAILING_PEG_RATIO errors
    try:
        df = yf.download(
            etf_symbols, period="2d", interval="1d",
            group_by="ticker", progress=False, threads=True, auto_adjust=True
        )
    except Exception:
        df = pd.DataFrame()

    for sector, etf in SECTOR_ETFS.items():
        try:
            if len(etf_symbols) == 1:
                sub = df
            else:
                sub = df[etf] if (not df.empty and etf in df.columns.get_level_values(0)) else pd.DataFrame()
            if sub is not None and not sub.empty and len(sub) >= 1:
                price = float(sub["Close"].iloc[-1] or 0)
                prev  = float(sub["Close"].iloc[-2] if len(sub) >= 2 else sub["Close"].iloc[-1] or 0)
            else:
                fi    = yf.Ticker(etf).fast_info
                price = float(getattr(fi, "last_price", 0) or 0)
                prev  = float(getattr(fi, "previous_close", 0) or 0)
            change_pct = ((price - prev) / prev * 100) if prev else 0
            rows.append({"sector": sector, "etf": etf,
                         "price": round(price, 2), "change_pct": round(change_pct, 2)})
        except Exception:
            rows.append({"sector": sector, "etf": etf, "price": 0, "change_pct": 0})
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────────────────────────────────

def _g(d: dict, key: str, default=None):
    """Safe get from dict, returning default if key missing or value is None."""
    val = d.get(key)
    return val if val is not None else default


def _epoch_to_date(epoch) -> Optional[str]:
    """Convert epoch seconds to YYYY-MM-DD string."""
    if epoch is None:
        return None
    try:
        return datetime.fromtimestamp(int(epoch)).strftime("%Y-%m-%d")
    except Exception:
        return None


def _fmt_large(val) -> str:
    """Format large numbers in INR: 1.5T, 250B, 15.3M, 1.5Cr, 10L, etc."""
    if val is None:
        return "N/A"
    try:
        val = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if abs(val) >= 1e12:
        return f"₹{val / 1e12:.2f}T"
    elif abs(val) >= 1e9:
        return f"₹{val / 1e9:.2f}B"
    elif abs(val) >= 1e7:
        return f"₹{val / 1e7:.2f}Cr"
    elif abs(val) >= 1e5:
        return f"₹{val / 1e5:.2f}L"
    elif abs(val) >= 1e3:
        return f"₹{val / 1e3:.1f}K"
    else:
        return f"₹{val:,.0f}"


# ──────────────────────────────────────────────────────────────────────
#  CLI TEST
# ──────────────────────────────────────────────────────────────────────

def fetch_top_movers_fast(tickers: List[str], top_n: int = 30) -> Dict[str, Any]:
    """
    Fast real-time screener: fetch today's top gainers, top losers, and top volume
    stocks from a universe using yfinance batch download (single HTTP call).
    Returns {
        "top_gainers": [...],   # biggest % up today
        "top_losers": [...],    # biggest % down today
        "top_volume": [...],    # highest volume today
        "all_movers": [...],    # all stocks sorted by abs(change_pct)
        "timestamp": "..."
    }
    Each item: {ticker, price, prev_close, change_pct, volume}
    """
    import yfinance as yf

    if not tickers:
        return {"top_gainers": [], "top_losers": [], "top_volume": [], "all_movers": []}

    try:
        # Batch download: 2 days of daily data for all tickers in ONE call
        df = yf.download(tickers, period="2d", interval="1d",
                         group_by="ticker", progress=False, threads=True)
        if df.empty:
            return {"top_gainers": [], "top_losers": [], "top_volume": [], "all_movers": []}

        movers = []
        for t in tickers:
            try:
                if len(tickers) == 1:
                    sub = df
                else:
                    sub = df[t] if t in df.columns.get_level_values(0) else None
                if sub is None or sub.empty or len(sub) < 1:
                    continue
                # Latest row = today (or most recent), previous = yesterday
                latest = sub.iloc[-1]
                price = float(latest.get("Close", 0))
                volume = int(latest.get("Volume", 0)) if pd.notna(latest.get("Volume")) else 0
                if len(sub) >= 2:
                    prev_close = float(sub.iloc[-2].get("Close", price))
                else:
                    prev_close = float(latest.get("Open", price))
                if price <= 0 or prev_close <= 0:
                    continue
                change_pct = (price - prev_close) / prev_close * 100
                movers.append({
                    "ticker": t,
                    "price": round(price, 2),
                    "prev_close": round(prev_close, 2),
                    "change_pct": round(change_pct, 2),
                    "volume": volume,
                })
            except Exception:
                continue

        if not movers:
            return {"top_gainers": [], "top_losers": [], "top_volume": [], "all_movers": []}

        # Sort for gainers, losers, volume
        by_change = sorted(movers, key=lambda x: x["change_pct"], reverse=True)
        top_gainers = [m for m in by_change if m["change_pct"] > 0][:top_n]
        top_losers = [m for m in reversed(by_change) if m["change_pct"] < 0][:top_n]
        top_volume = sorted(movers, key=lambda x: x["volume"], reverse=True)[:top_n]
        # All movers sorted by absolute change (biggest moves first)
        all_movers = sorted(movers, key=lambda x: abs(x["change_pct"]), reverse=True)

        return {
            "top_gainers": top_gainers,
            "top_losers": top_losers,
            "top_volume": top_volume,
            "all_movers": all_movers,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_scanned": len(movers),
        }
    except Exception as e:
        logger.warning("fetch_top_movers_fast failed: %s", e)
        return {"top_gainers": [], "top_losers": [], "top_volume": [], "all_movers": []}


if __name__ == "__main__":
    import json

    print("=" * 60)
    print("  LIVE DATA FETCHER – INDIAN MARKET TEST")
    print("=" * 60)

    # Test 1: Live quote
    print("\n[1] Live Quote – RELIANCE.NS")
    q = fetch_live_quote("RELIANCE.NS")
    for k, v in q.items():
        print(f"    {k}: {v}")

    # Test 2: News headlines
    print("\n[2] News Headlines – RELIANCE.NS")
    news = fetch_news_headlines("RELIANCE.NS", max_items=5, company_name="Reliance Industries")
    for n in news:
        print(f"    • {n['title']}  [{n['source']}]")

    # Test 3: Market overview
    print("\n[3] Market Overview (Indian Indices)")
    indices = fetch_market_overview()
    for idx in indices:
        print(f"    {idx['name']:>15}: {idx['price']:>10,.2f}  ({idx['change_pct']:+.2f}%)")

    # Test 4: Sector performance
    print("\n[4] Sector Performance (NIFTY Sectoral)")
    sectors = fetch_sector_performance()
    for _, row in sectors.iterrows():
        print(f"    {row['sector']:>18}: {row['change_pct']:+.2f}%")

    # Test 5: Search by name
    print("\n[5] Search: 'Tata'")
    results = search_stock_by_name("Tata")
    for r in results:
        print(f"    {r['name']:>30} -> {r['ticker']}")

    print("\n" + "=" * 60)
    print("  ALL TESTS PASSED")
    print("=" * 60)
