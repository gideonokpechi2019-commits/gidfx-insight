# GidFX Trader

**MT5 Trading Tool for Boom & Crash Synthetic Assets**

Automated trading bot that combines technical analysis, fundamental/statistical analysis, and risk management to generate BUY/SELL signals for Deriv synthetic indices (Boom 500/1000, Crash 500/1000) via the MetaTrader 5 platform.

---

## Features

### Technical Analysis
- **EMA Crossover** (9/21/50) — trend direction and momentum
- **RSI** (14) — overbought/oversold zones
- **MACD** (12/26/9) — momentum and histogram divergence
- **Bollinger Bands** (20, 2σ) — mean-reversion signals
- **Stochastic Oscillator** (14/3/3) — K/D crossovers in extreme zones
- **ATR** (14) — volatility-based SL/TP calculation
- **ADX** (14) — trend strength filter

### Fundamental / Statistical Analysis
- **Spike Detection** — identifies up/down spikes characteristic of Boom/Crash indices
- **Volatility Regime Classification** — low/normal/high volatility states
- **Trend Bias** — linear regression slope as directional score
- **Asset-Type Awareness** — different logic for Boom (up-spikes) vs Crash (down-spikes)

### Signal Engine
- Weighted composite scoring system (score range: -100 to +100)
- Configurable BUY/SELL thresholds
- Higher-timeframe trend confirmation filter
- Per-indicator breakdown for transparency

### Risk Management
- **Dynamic Position Sizing** — risk-based (% of balance) or fixed lot
- **ATR-based Stop Loss / Take Profit** — adapts to current volatility
- **Trailing Stop** — locks in profits as trade moves favorably
- **Max Drawdown Protection** — auto-shutdown if drawdown exceeds limit
- **Daily Loss Limit** — stops trading after excessive daily losses
- **Trade Cooldown** — pause after losing trades to prevent revenge trading
- **Max Open Trades** — caps concurrent exposure

---

## Project Structure

```
gidfx-insight/
├── config/
│   └── settings.yaml          # All configurable parameters
├── src/
│   └── gidfx_trader/
│       ├── __init__.py
│       ├── config.py           # YAML config loader & dataclasses
│       ├── technical_analysis.py  # RSI, MACD, BB, EMA, ATR, Stochastic, ADX
│       ├── fundamental_analysis.py # Spike detection, volatility, trend bias
│       ├── signal_engine.py    # Weighted scoring → BUY/SELL/HOLD
│       ├── risk_manager.py     # Position sizing, SL/TP, drawdown limits
│       ├── mt5_connector.py    # MT5 connection & order execution
│       └── main.py             # Bot orchestrator & CLI entry point
├── tests/
│   ├── test_technical_analysis.py
│   ├── test_signal_engine.py
│   └── test_risk_manager.py
├── pyproject.toml
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.10+
- MetaTrader 5 terminal installed (Windows only for live trading)
- A Deriv MT5 account with synthetic indices enabled

### Setup

```bash
# Clone the repository
git clone https://github.com/gideonokpechi2019-commits/gidfx-insight.git
cd gidfx-insight

# Install core dependencies
pip install -e .

# Install MT5 package (Windows only)
pip install -e ".[mt5]"

# Install dev dependencies (for testing)
pip install -e ".[dev]"
```

---

## Configuration

Edit `config/settings.yaml` to set your MT5 credentials and tune parameters:

```yaml
mt5:
  login: 12345678          # Your MT5 account number
  password: "your_pass"    # Your MT5 password
  server: "Deriv-Server"   # Your broker server

symbols:
  - "Boom 1000 Index"
  - "Crash 1000 Index"

risk:
  risk_per_trade: 1.0      # 1% of balance per trade
  max_drawdown: 10.0       # Shutdown at 10% drawdown
  sl_atr_multiplier: 2.0   # SL = 2x ATR
  tp_atr_multiplier: 3.0   # TP = 3x ATR (1.5:1 RR)
```

See `config/settings.yaml` for all available options.

---

## Usage

### Live Trading (Windows with MT5)

```bash
# Run with default config
gidfx-trader

# Run with custom config
gidfx-trader -c path/to/settings.yaml
```

### Paper Trading (any platform)

When MT5 is not installed or configured, the bot automatically uses a paper-trading connector:

```bash
gidfx-trader
# Output: "Using paper-trading connector (MT5 not available or not configured)"
```

---

## How It Works

### Signal Flow

```
  Market Data (M5 candles)
         │
         ▼
  ┌──────────────────┐
  │ Technical Analysis│  RSI, MACD, EMA, BB, Stochastic
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │  Fundamental /   │  Spike detection, volatility regime,
  │  Statistical     │  trend bias, asset-type awareness
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │  Signal Engine   │  Weighted composite score → BUY/SELL/HOLD
  │                  │  + Higher-timeframe confirmation
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │  Risk Manager    │  Can we trade? Position sizing, SL/TP
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │  MT5 Executor    │  Place order with calculated lot, SL, TP
  └──────────────────┘
```

### Signal Scoring

Each indicator produces a score from -100 (strong sell) to +100 (strong buy).
Scores are weighted and summed:

| Indicator       | Weight |
|-----------------|--------|
| EMA Crossover   | 20%    |
| RSI             | 15%    |
| MACD            | 20%    |
| Bollinger Bands | 10%    |
| Stochastic      | 10%    |
| Spike Pattern   | 10%    |
| Trend Strength  | 15%    |

A composite score ≥ 40 triggers **BUY**; ≤ -40 triggers **SELL**.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Lint

```bash
ruff check src/ tests/
```

---

## Disclaimer

This software is for educational and research purposes only. Trading synthetic indices involves significant risk of loss. Past performance does not guarantee future results. Always test thoroughly with paper trading before using real funds. The authors are not responsible for any financial losses incurred from using this software.

---

## License

MIT
