# AngelOne Integration Guide
## Going from Practice Trading → Real Money

---

### Architecture Overview

```
┌─────────────────────────────────────────────┐
│            Dashboard (dashboard.py)          │
│  ┌───────────────────────────────────────┐   │
│  │  broker.buy()  /  broker.sell()       │   │
│  │  broker.get_positions()               │   │
│  │  broker.get_account()                 │   │
│  └─────────────┬─────────────────────────┘   │
│                │                             │
│    ┌───────────┴──────────────┐              │
│    │     BaseBroker (ABC)     │              │
│    │   broker_base.py         │              │
│    └───┬──────────────┬───────┘              │
│        │              │                      │
│   ┌────┴────┐   ┌─────┴──────┐               │
│   │  Paper  │   │  AngelOne  │               │
│   │ Broker  │   │  Broker    │               │
│   └─────────┘   └────────────┘               │
└─────────────────────────────────────────────┘
```

Both brokers implement the **exact same interface** (`BaseBroker`).
The dashboard doesn't know or care which one it's using.

---

### Step-by-Step Setup

#### Step 1: Install SmartAPI SDK
```bash
pip install smartapi-python pyotp python-dotenv
```

#### Step 2: Get AngelOne API Credentials
1. Open an AngelOne demat account at https://www.angelone.in/
2. Go to https://smartapi.angelone.in/ → Sign in → Create a new **App**
3. Copy your **API Key**
4. Note your **Client ID** (your login ID, e.g. "A123456")
5. Your **Password** is your regular trading password
6. Enable **TOTP** in the Angel One mobile app:
   - Open app → Profile → Settings → Toggle TOTP ON
   - It will show a secret key — copy it

#### Step 3: Configure .env
```bash
copy .env.example .env
```
Then edit `.env`:
```env
ANGELONE_API_KEY=your_api_key_here
ANGELONE_CLIENT_ID=A123456
ANGELONE_PASSWORD=your_trading_password
ANGELONE_TOTP_SECRET=your_totp_secret_from_app
```

#### Step 4: Generate Symbol Mapping
```bash
python scripts/generate_angelone_symbols.py
```
This downloads AngelOne's instrument list and creates `config/angelone_symbols.json`
with the Yahoo → AngelOne symbol mapping (e.g. `RELIANCE.NS` → `RELIANCE-EQ`).

#### Step 5: Test Connection
```python
python -c "
from broker_angelone import AngelOneBroker
broker = AngelOneBroker()
print('Login OK!')
print('Account:', broker.get_account())
print('Positions:', broker.get_positions())
"
```

#### Step 6: Switch Mode in Dashboard
In the sidebar, change **Trading Mode** from "🧪 Practice" to "💰 AngelOne".

---

### Files Created

| File | Purpose |
|------|---------|
| `broker_base.py` | Abstract interface — defines `buy()`, `sell()`, `get_positions()`, etc. |
| `broker_paper.py` | Paper trading implementation (current behavior, virtual money) |
| `broker_angelone.py` | AngelOne SmartAPI implementation (real money!) |
| `scripts/generate_angelone_symbols.py` | Downloads NSE symbol mappings for AngelOne |
| `.env.example` | Template for API credentials |

---

### How to Wire It Into dashboard.py (Future Step)

When you're ready to fully integrate, the migration is straightforward.
Replace the direct `_paper_execute_buy()` / `_paper_execute_sell()` calls
with the broker interface:

```python
# At the top of dashboard.py
from broker_paper import PaperBroker
from broker_angelone import AngelOneBroker

def _get_broker():
    """Return the active broker based on sidebar selection."""
    mode = st.session_state.get("broker_mode", "PAPER")
    if mode == "LIVE":
        if "live_broker" not in st.session_state:
            st.session_state.live_broker = AngelOneBroker()
        return st.session_state.live_broker
    else:
        if "paper_broker" not in st.session_state:
            st.session_state.paper_broker = PaperBroker()
        return st.session_state.paper_broker

# Then in any buy/sell logic:
broker = _get_broker()
result = broker.buy("RELIANCE.NS", price=2450.0, allocation_pct=0.10)
if result.success:
    st.success(result.message)
else:
    st.error(result.message)
```

---

### Safety Checklist Before Going Live

- [ ] Paper traded for at least **30 days** with consistent profits
- [ ] Win rate above **55%** in paper trading
- [ ] Tested AngelOne connection with `broker.get_account()`
- [ ] Symbol mapping generated and verified
- [ ] Start with **very small capital** (₹5,000 – ₹10,000)
- [ ] Set strict **stop-loss limits** (1-2% per trade)
- [ ] Keep **maximum 5 positions** at a time
- [ ] Monitor first 10 live trades manually before enabling auto-pilot
- [ ] AngelOne session refreshes automatically (token expires every ~6 hours)

---

### Common Issues

| Issue | Solution |
|-------|----------|
| Login fails | Check TOTP secret is correct, password hasn't changed |
| "Symbol token not found" | Run `generate_angelone_symbols.py` to refresh |
| Order rejected | Check if market is open, sufficient balance, correct price |
| Session expired | Call `broker.refresh_session()` or restart dashboard |
| Prices don't match | AngelOne LTP may have slight delay vs Yahoo Finance |

---

### Order Types Supported

| Type | Use | Product |
|------|-----|---------|
| CNC (Cash & Carry) | Buy & Hold (delivery) | Stocks held overnight |
| MIS (Margin Intraday) | Quick Trades (same day) | Auto-squared off at 3:15 PM |

The current implementation uses **CNC** by default. To switch to MIS for
intraday trades, change `"producttype": "CNC"` → `"producttype": "MIS"`
in `broker_angelone.py`.
