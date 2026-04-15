# 🤖 AI Stock Trading System

A complete AI-powered stock trading system for the **Indian market (NSE)** — from
data collection, ML training, and stock ranking all the way to a **live dashboard**
with paper trading, auto-pilot, and a ready-to-connect **AngelOne** live broker.

> **No trading experience needed.** The dashboard is written in plain English with
> tooltips everywhere. If you can use a web browser, you can use this.

---

## 📸 What You Get

| Page | Description |
|------|-------------|
| 🏠 **Overview** | Top stocks to buy/sell ranked by AI, with confidence scores |
| 🔴 **Live Market** | Real-time prices, AI predictions updated every 15 sec |
| 📊 **Stock Details** | Price chart, AI forecast, fundamentals with ℹ️ tooltips |
| 📈 **Stock Health Check** | RSI, MACD, Bollinger Bands — all with beginner-friendly labels |
| 💰 **Past Performance** | Backtest results (how the AI *would have* performed) |
| 🤖 **Practice Trading** | Paper trading bot with auto-pilot, AI stock discovery |

---

## ⚡ Quick Start (2 commands)

### Prerequisites

- **Python 3.10+** (3.11 recommended)
- **Windows / macOS / Linux** (tested on Windows 11)
- **Git** (to clone the repo)
- ~4 GB RAM minimum (8 GB recommended for LSTM training)
- Internet connection (for live stock data from Yahoo Finance)

### 1. Clone & install

```bash
git clone <your-repo-url> stock
cd stock

# Create virtual environment (recommended)
python -m venv venv

# Activate it:
#   Windows:
venv\Scripts\activate
#   macOS/Linux:
source venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

### 2. Launch the dashboard

```bash
streamlit run dashboard.py
```

Open **http://localhost:8501** in your browser. That's it! 🎉

> **No manual training needed.** The dashboard **automatically trains AI models**
> on first launch. You'll see a progress bar — it takes ~2-5 min per stock.
> Once trained, models are saved to `saved_models_v3/` and reused.
> Models older than 7 days are automatically retrained.

### Optional: Pre-train models before launching

If you prefer to train before opening the dashboard:

```bash
# Train on 22 popular Indian stocks (takes 10-30 min depending on your PC)
python run_pipeline.py

# Or train on specific stocks only:
python run_pipeline.py RELIANCE.NS TCS.NS HDFCBANK.NS INFY.NS
```

This will:
- Download 10 years of price data for each stock
- Generate 80+ technical features
- Train 4 ML models (RandomForest, XGBoost, GradientBoosting, LSTM)
- Run walk-forward cross-validation
- Save trained models to `saved_models_v3/`

---

## 📁 Project Structure

```
stock/
│
├── dashboard.py               # 🖥️  Main Streamlit dashboard (6200+ lines)
├── config.py                  # ⚙️  Central configuration & hyperparameters
├── requirements.txt           # 📦  All Python dependencies
├── .env.example               # 🔑  Template for API keys (copy to .env)
│
├── ── DATA & FEATURES ──────────────────────────────────────
├── live_data.py               # 📡  Live stock data (Yahoo Finance, Google News)
├── data/
│   └── pipeline.py            #     OHLCV fetch, caching, train/test split
├── features/
│   └── engineering.py         #     80+ technical features (TA, volume, volatility)
│
├── ── ML MODELS ─────────────────────────────────────────────
├── models/
│   ├── base.py                #     Abstract model interface
│   ├── random_forest.py       #     RandomForest (balanced weights)
│   ├── xgboost_model.py       #     XGBoost (multi:softprob)
│   ├── gradient_boosting.py   #     GradientBoosting
│   ├── lstm_model.py          #     LSTM neural network (PyTorch)
│   └── evaluation.py          #     Metrics, backtesting, comparison
│
├── ── ML PIPELINE ───────────────────────────────────────────
├── pipeline/
│   ├── data_ingestion.py      #     Download & clean data
│   ├── feature_engineering.py #     Advanced feature building
│   ├── model_training.py      #     Training orchestrator
│   ├── ensemble_model.py      #     Ensemble trainer (weighted avg)
│   ├── walk_forward.py        #     Walk-forward cross-validation
│   ├── hyperparameter_tuner.py#     Optuna hyperparameter tuning
│   ├── prediction.py          #     Prediction pipeline
│   ├── sentiment_pipeline.py  #     FinBERT sentiment pipeline
│   ├── stock_ranking.py       #     AI stock ranking algorithm
│   ├── market_scanner.py      #     Market scanning
│   ├── hedge_fund.py          #     Hedge fund strategy
│   └── trading_bot.py         #     Trading bot logic
│
├── ── TRAINING SCRIPTS ──────────────────────────────────────
├── run_pipeline.py            # 🚀  End-to-end ML pipeline (recommended)
├── train.py                   #     Train RF/XGB/LSTM models
├── train_ensemble.py          #     Train ensemble model
├── predict.py                 #     Score & rank stocks
├── agent.py                   #     Orchestrator: train → predict → analyse
│
├── ── UTILITIES ─────────────────────────────────────────────
├── ensemble_predictor.py      # 🧠  4-model ensemble (RF+XGB+GB+LSTM)
├── price_predictor.py         # 🔮  Next-day & 5-min price forecasts
├── stock_ranker.py            # 📊  Multi-factor stock ranking
├── backtester.py              # 📈  Walk-forward backtesting
├── news_sentiment_scorer.py   # 📰  FinBERT news sentiment scoring
├── daily_agent.py             # 🤖  Autonomous daily recommendation agent
├── daily_report.py            # 📋  Daily Excel report generator
├── scheduler.py               # ⏰  Scheduled daily job runner
│
├── ── BROKER INTEGRATION ────────────────────────────────────
├── broker_base.py             # 🔌  Abstract broker interface (BaseBroker)
├── broker_paper.py            # 🧪  Paper trading broker (virtual money)
├── broker_angelone.py         # 💰  AngelOne SmartAPI broker (real money)
├── scripts/
│   └── generate_angelone_symbols.py  # Downloads NSE symbol mapping
├── ANGELONE_INTEGRATION.md    # 📖  Step-by-step AngelOne setup guide
│
├── ── OUTPUT ────────────────────────────────────────────────
├── results/                   #     CSVs, backtest reports, model metrics
├── reports/                   #     Generated Excel reports
├── trades/                    #     Paper trading state & trade logs
├── saved_models_v3/           #     Trained model files
├── logs/                      #     Application logs
└── news/                      #     News sentiment data & cache
```

---

## 🧠 How the AI Works

### Models (4 ML models ensembled)

| Model | Library | What it does |
|-------|---------|-------------|
| RandomForest | scikit-learn | 500 trees, captures non-linear patterns |
| XGBoost | xgboost | Gradient boosting, best for tabular data |
| GradientBoosting | scikit-learn | Alternative ensemble for diversity |
| LSTM | PyTorch | Neural network that learns from price sequences |

### Features (80+ signals fed into each model)

| Category | Examples |
|----------|---------|
| **Trend** | SMA(10/20/50), EMA, MACD, ADX, CCI, Aroon |
| **Momentum** | RSI, Stochastic K/D, Williams %R, ROC, TSI |
| **Volatility** | Bollinger Bands, ATR, Keltner Channel, Garman-Klass Vol |
| **Volume** | OBV, VWAP, MFI, CMF, Force Index, volume profile |
| **Price** | Returns, log returns, lagged returns, rolling stats |
| **Calendar** | Day-of-week, month, quarter, earnings proximity |
| **Sentiment** | FinBERT news scores, momentum, dispersion |

### How Predictions Work

**Swing (Multi-Day) Trading — uses daily data:**
1. Each model outputs: **P(UP)** — probability the stock goes up tomorrow
2. Models are weighted by their validation F1 scores (auto-calibrated)
3. Combined score → **BUY** (>60%), **SELL** (<35%), **HOLD** (in between)
4. Stocks ranked by combined score → Top picks displayed on dashboard
5. Models are **pre-trained and saved** to disk (`saved_models_v3/`)

**Intraday (Same-Day) Trading — uses 5-minute candle data:**
1. Fetches 30 days of **5-minute candles** (~2,250 data points per stock)
2. Builds short-term features: fast SMAs, RSI(7), VWAP, volume spikes, candle patterns
3. Ensemble of **GradientBoosting + Ridge regression** predicts the next 5-min return
4. Predicted return is clamped to ±0.5% (realistic 5-min range)
5. Models are **trained fresh on every prediction** (always uses the latest data)

> **Why different data for each?** Intraday trading reacts to minute-level patterns
> (price dips, volume surges, VWAP crossings). Daily data averages all of that away.
> Using 5-min candles gives the AI 75× more data points and sees patterns that
> play out within hours, not days.

---

## 🖥️ Dashboard Pages (Beginner-Friendly)

All trading jargon is replaced with plain English. Every metric has a tooltip.

### 🏠 Overview
- Top stocks ranked by AI with buy/sell signals
- KPIs: "Chance of Going Up", "News Mood", "Confidence Score"
- Interactive charts & radar diagrams

### 🔴 Live Market
- Real-time prices auto-refreshed every 15 seconds
- AI prediction scores per stock
- FinBERT AI news mood analysis
- 5-minute price predictions (during market hours)

### 📊 Stock Details
- Candlestick chart with 20-Day / 50-Day moving averages
- Fundamentals tab (P/E, ROE, debt, dividends) — all with ℹ️ tooltips
  - "P/E" → *"How many years of profit you're paying for. Lower = cheaper"*
  - "ROE" → *"How well the company uses shareholder money. Above 15% = great"*
- Expert analyst opinions and price targets
- AI price forecast (1-day and 5-day)

### 📈 Stock Health Check
- RSI, MACD, Bollinger Bands, ATR gauges
- Plain English signals: "Stock may be overpriced, consider waiting"
- No jargon — everything explained

### 💰 Past Performance (Backtesting)
- Shows how the AI would have performed on historical data
- ₹ Indian Rupee amounts (not $)
- "Risk-Adjusted Return", "Biggest Drop", "Profit/Loss Ratio"
- Full trade log with profit/loss per trade

### 🤖 Practice Trading
- **Paper trading** with virtual ₹1,00,000 capital
- Two modes:
  - **Buy & Hold for Days** — buy promising stocks, hold for days (trained on daily data)
  - **Quick Trades (Same Day)** — buy and sell within the same day (trained on 5-min candles)
- **Auto-Pilot**: AI scans every 5 min, buys/sells automatically
  - ✅ **Runs in background** — works from ANY dashboard page, not just Practice Trading
  - ✅ **Starts automatically** when you open the dashboard (if previously enabled)
  - ✅ **Persists settings** — allocation %, profit target, stop loss saved to disk
- **AI Stock Discovery**: finds the best stocks across 170+ NSE stocks
- **Full Auto Mode**: one click → discover → add to watchlist → auto-trade
- Trade feedback learning: AI improves from past trade results
- Daily reports downloadable as .txt
- **Broker Mode Toggle**: switch between Practice (virtual) and AngelOne (real money) in the sidebar

---

## 📋 All CLI Commands Reference

### Training

```bash
# RECOMMENDED: Full pipeline (all 22 stocks, 4 models, walk-forward CV)
python run_pipeline.py

# Specific stocks only
python run_pipeline.py RELIANCE.NS TCS.NS INFY.NS

# With Optuna hyperparameter tuning (slower but better models)
python run_pipeline.py --tune --tune-trials 50

# Train ensemble separately
python train_ensemble.py

# Simple training (single ticker, 3 models)
python train.py --ticker RELIANCE.NS --mode 3class

# Multiple tickers pooled into one training set
python train.py --tickers RELIANCE.NS TCS.NS HDFCBANK.NS --mode 3class

# With live FinBERT sentiment (needs GPU for speed)
python train.py --ticker RELIANCE.NS --sentiment
```

### Prediction & Ranking

```bash
# Score full universe → Top 10
python predict.py --universe --top 10

# Score specific stocks
python predict.py --tickers RELIANCE.NS TCS.NS INFY.NS HDFCBANK.NS --top 5

# Stock ranker (multi-factor scoring)
python stock_ranker.py
python stock_ranker.py --tickers RELIANCE.NS TCS.NS --top 10

# 4-model ensemble predictor
python ensemble_predictor.py --ticker RELIANCE.NS
python ensemble_predictor.py --tickers RELIANCE.NS TCS.NS HDFCBANK.NS
```

### Backtesting

```bash
# Backtest single stock
python backtester.py --ticker RELIANCE.NS

# Custom buy/sell thresholds
python backtester.py --ticker RELIANCE.NS --buy 0.60 --sell 0.40

# Backtest multiple stocks
python backtester.py --tickers RELIANCE.NS TCS.NS HDFCBANK.NS

# With custom starting capital
python backtester.py --ticker RELIANCE.NS --initial-capital 500000
```

### Reports & Automation

```bash
# Generate daily Excel report
python daily_report.py

# Custom tickers and output file
python daily_report.py --tickers TCS.NS RELIANCE.NS --output my_report.xlsx

# Daily recommendation agent (pre-market analysis)
python daily_agent.py --top 10

# With live news sentiment
python daily_agent.py --top 10 --live-sentiment

# News sentiment scorer
python news_sentiment_scorer.py --ticker RELIANCE.NS
python news_sentiment_scorer.py --universe
```

### Scheduling

```bash
# Start persistent scheduler (runs daily at 8:30 AM, skips weekends)
python scheduler.py

# One-shot run (for cron/Task Scheduler)
python scheduler.py --run-now

# Custom time
python scheduler.py --hour 9 --minute 0

# Report only (no trading)
python scheduler.py --report-only --run-now

# Test mode (10 tickers only)
python scheduler.py --test --run-now
```

### Dashboard

```bash
# Start the dashboard
streamlit run dashboard.py

# On a custom port
streamlit run dashboard.py --server.port 8080

# On a specific host (for network access)
streamlit run dashboard.py --server.address 0.0.0.0
```

---

## ⏰ Automated Daily Scheduling

### Windows Task Scheduler

```powershell
schtasks /create /tn "StockAI_Daily" /tr "python e:\stock\scheduler.py --run-now" /sc daily /st 08:30
```

### Linux/macOS Cron

```bash
# Run at 8:30 AM, Monday-Friday
30 8 * * 1-5 cd /path/to/stock && python scheduler.py --run-now
```

### Keep Running in Background

```bash
# Persistent mode — runs automatically every weekday at 8:30 AM
python scheduler.py
```

---

## 💰 AngelOne Live Trading

When you're confident with paper trading results, connect to a real AngelOne
demat account. Full guide: [ANGELONE_INTEGRATION.md](ANGELONE_INTEGRATION.md)

### Quick Setup (5 steps)

```bash
# 1. Install AngelOne SDK
pip install smartapi-python pyotp python-dotenv

# 2. Copy credentials template
copy .env.example .env
# Edit .env → fill ANGELONE_API_KEY, CLIENT_ID, PASSWORD, TOTP_SECRET

# 3. Generate NSE symbol mapping
python scripts/generate_angelone_symbols.py

# 4. Test connection
python -c "from broker_angelone import AngelOneBroker; b = AngelOneBroker(); print(b.get_account())"

# 5. Launch dashboard → switch sidebar toggle to "💰 AngelOne (Real Money)"
streamlit run dashboard.py
```

### Architecture

```
Dashboard  →  BaseBroker (abstract interface)
                  ├── PaperBroker    (virtual money, default)
                  └── AngelOneBroker (real money via SmartAPI)
```

Both brokers have the **exact same** `buy()`, `sell()`, `get_positions()` API.
Switching from paper to live = flipping one sidebar toggle. Zero code changes.

---

## 🔧 Configuration

### config.py — Key Settings

| Setting | Default | What it does |
|---------|---------|-------------|
| `DEFAULT_UNIVERSE` | 22 NSE stocks | Stocks the AI trains on & tracks |
| `mode` | `3class` | `binary` (UP/DOWN) or `3class` (BUY/HOLD/SELL) |
| `prediction_horizon` | `1` day | How far ahead to predict |
| `buy_threshold` | `0.01` (1%) | Forward return to label as BUY |
| `sell_threshold` | `-0.01` (-1%) | Forward return to label as SELL |
| `rec_buy_threshold` | `0.2` | Ensemble score > 0.2 → BUY signal |
| `top_n` | `10` | Show top N recommendations |
| `initial_capital` | `₹1,00,000` | Starting capital for backtests |

### .env — API Keys (Optional)

```bash
copy .env.example .env
```

| Variable | Needed for | How to get |
|----------|-----------|-----------|
| `ANGELONE_API_KEY` | Live trading only | https://smartapi.angelone.in/ |
| `ANGELONE_CLIENT_ID` | Live trading only | Your AngelOne login ID |
| `ANGELONE_PASSWORD` | Live trading only | Your trading password |
| `ANGELONE_TOTP_SECRET` | Live trading only | Angel One app → Settings → TOTP |

> **No API keys are needed for the dashboard.** Live market data comes from
> Yahoo Finance (free, no key required). API keys are only needed for placing
> real trades via AngelOne.

---

## 📦 Installing Dependencies

### Standard Install (covers dashboard + training)

```bash
pip install -r requirements.txt
```

### What gets installed

| Package | Purpose |
|---------|---------|
| `numpy`, `pandas`, `scikit-learn` | Data processing & ML |
| `yfinance`, `pyarrow` | Stock data download & caching |
| `ta` | Technical indicators (RSI, MACD, etc.) |
| `xgboost` | XGBoost model |
| `torch` | PyTorch for LSTM neural network |
| `streamlit`, `plotly` | Dashboard UI & interactive charts |
| `transformers`, `tokenizers` | FinBERT sentiment (optional, GPU recommended) |
| `tqdm` | Progress bars |
| `matplotlib` | Static charts |
| `feedparser` | News fetching |

### Extra packages for specific features

```bash
# For AngelOne live trading:
pip install smartapi-python pyotp python-dotenv

# For daily Excel reports:
pip install openpyxl

# For scheduled automation:
pip install schedule

# For hyperparameter tuning:
pip install optuna

# For timezone-accurate market hours:
pip install pytz
```

---

## 🔍 Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'xxx'` | Run `pip install -r requirements.txt` |
| Dashboard shows "No data available" | Models auto-train on first load. If still stuck: `python run_pipeline.py` |
| `streamlit: command not found` | Run `pip install streamlit` |
| Training takes forever | Use fewer stocks: `python run_pipeline.py RELIANCE.NS TCS.NS` |
| LSTM training very slow | Install CUDA PyTorch for GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| "recommendations.csv not found" | Run `python predict.py --universe` or `python run_pipeline.py` |
| Live prices not showing | Check internet; Yahoo Finance may be temporarily down |
| FinBERT not working | `pip install transformers torch` (first run downloads ~500MB) |
| AngelOne login fails | Verify TOTP secret is correct, password hasn't changed |
| "Symbol token not found" | Run `python scripts/generate_angelone_symbols.py` |
| Port 8501 in use | `streamlit run dashboard.py --server.port 8080` |
| Charts look broken | `pip install --upgrade plotly streamlit` |
| `PermissionError` on Windows | Run terminal as Administrator, or use a different folder |
| `torch` install fails | Try: `pip install torch --index-url https://download.pytorch.org/whl/cpu` |

---

## 📊 Output Files

| Location | What's There |
|----------|-------------|
| `results/recommendations.csv` | Full AI-scored & ranked stock list |
| `results/top_recommendations.csv` | Top N buy picks |
| `results/ensemble_summary.csv` | Ensemble model performance metrics |
| `results/*_backtest_comparison.csv` | Backtest stats per stock |
| `results/*_feature_importances.csv` | Which features matter most |
| `reports/` | Generated Excel daily reports |
| `trades/paper_trades.json` | Paper trading positions & state |
| `trades/paper_intraday.json` | Intraday paper trading state |
| `trades/trade_feedback.json` | AI learning from past trades |
| `trades/angelone/` | AngelOne trade log (when live) |
| `saved_models_v3/` | Trained model files (.joblib, .pt) |
| `config/angelone_symbols.json` | Yahoo → AngelOne symbol mapping |
| `logs/` | Application logs |

---

## 🚀 Recommended First-Time Workflow

```bash
# Step 1: Install everything
pip install -r requirements.txt

# Step 2: Launch dashboard (models auto-train on first load!)
streamlit run dashboard.py

# Step 3: In the browser (http://localhost:8501):
#   → Wait for auto-training to complete (progress bar shown)
#   → Go to "🤖 Practice Trading" page
#   → Click "🚀 Full Auto — Discover & Start Trading"
#   → Enable Auto-Pilot toggle (swing and/or intraday)
#   → That's it! The bot now trades automatically.
#
# Step 4: From now on, just open the dashboard:
#   → Auto-pilot starts trading in the background immediately
#   → Works from ANY page (Overview, Live Market, etc.)
#   → No need to stay on the Practice Trading page
#   → Check results anytime on "💰 Past Performance" page
#
# Step 5: (After 30+ days of good results)
#   → Set up AngelOne (see ANGELONE_INTEGRATION.md)
#   → Switch sidebar toggle to "💰 AngelOne (Real Money)"
#   → Start with ₹5,000-10,000 only!
```

### What Happens When You Open the Dashboard

1. **Auto-train**: Checks all stocks — trains missing/stale models (once per session)
2. **Auto-pilot starts**: Background thread begins scanning every 5 min
3. **Swing bot**: Checks watchlist for buy/sell signals + trailing stops
4. **Intraday bot**: Scans for quick trades, auto-exits at TP/SL, squares off by 3:15 PM
5. **All settings persisted**: Your watchlists, allocation %, TP/SL — all saved to disk

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. Stock market
predictions are inherently uncertain. The AI models cannot guarantee profits.

- **Practice mode** uses virtual money — no real money is involved
- **Live trading** (AngelOne) uses real money — **use at your own risk**
- Always start with small amounts and proper risk management
- Past performance does not guarantee future results
- The authors are not responsible for any financial losses
