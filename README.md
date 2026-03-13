# ⚙️ Wheel Strategy Optimizer

A Streamlit app for maximizing premium yield through the options wheel strategy.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

Opens at: http://localhost:8501

---

## Features

### 🔵 Cash-Secured Puts (CSP)
- Fetches live OTM puts from Yahoo Finance options chain
- Filters by OTM%, annualized yield, open interest
- Shows breakeven, collateral required, max contracts & income
- Scores and ranks by yield adjusted for OTM distance
- Highlights the single optimal pick

### 🟡 Covered Calls (CC)
- Fetches live OTM calls
- Calculates yield vs your cost basis
- Shows "called away" P&L if options are exercised
- Same scoring/ranking system

### 🔄 Wheel Cycle Projection
- Blended annualized yield (CSP + CC average)
- Estimated annual income on your capital

---

## Sidebar Controls

| Setting | Description |
|---|---|
| Ticker Symbol | Any US equity or ETF (SPY, AAPL, TSLA…) |
| Strategy Mode | CSP only / CC only / Both |
| Min/Max OTM % | Strike distance from current price |
| Min Ann. Yield % | Filter out low-premium options |
| Min Open Interest | Liquidity filter |
| Available Capital | Used to calculate max contracts |
| Cost Basis/Share | For CC yield calculation |

---

## Scoring Logic

**CSP Score** = `Ann.Yield% − OTM% × 0.3`
Favors higher yield while penalizing strikes too far from money.

**CC Score** = `Ann.Yield% + OTM% × 0.1`
Favors yield with slight bonus for upside capture room.

**Annualized Yield** = `(Premium / Strike) × (365 / DTE) × 100`

---

> ⚠️ For educational purposes only. Options trading involves substantial risk. Not financial advice.
