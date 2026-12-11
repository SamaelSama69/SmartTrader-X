# Auto-Bot Enhanced Architecture

## Overview

This directory contains an enhanced version of the SmartTrader-X auto-trading bot with architecture improvements per the deep-research-report.md recommendations.

## New Architecture Components

### 1. Pre-Trade Risk Engine (`pre_trade_risk.py`)

**Purpose**: Comprehensive risk validation before order submission.

**Features**:
- Position limits (per stock, per sector, aggregate)
- Capital allocation limits (₹80,000 cap per deep-research-report)
- Drawdown circuit breakers with kill-switch
- Daily loss limits (2% default)
- Leverage/exposure limits
- Fat-finger checks
- Price band validation
- Consecutive losses circuit breaker
- Thread-safe with atomic checks

**Key Classes**:
- `PreTradeRiskEngine`: Main risk engine orchestrator
- `RiskCheckResult`: Result of a single risk check
- `RiskAction`: Action to take (ALLOW, REDUCE, BLOCK, KILL_SWITCH)

**Integration**:
```python
engine = PreTradeRiskEngine()
result = engine.check_order(
    ticker="RELIANCE.NS",
    shares=100,
    price=2500,
    side="BUY",
    sector="Energy",
)
if result.is_allowed:
    allowed_shares = result.allowed_quantity
    # Submit to OMS
```

### 2. Order Management System (`oms.py`)

**Purpose**: Central system of record for all orders and positions.

**Features**:
- Complete order lifecycle management (NEW ↔ SUBMITTED ↔ FILLED/CANCELLED)
- Position tracking with P&L calculation
- Fill processing and audit trail
- Thread-safe concurrent access
- Real-time callbacks for fills and position updates
- Broker-agnostic design with pluggable adapters

**Key Classes**:
- `OrderManagementSystem`: Main OMS orchestrator
- `Order`: Immutable order representation
- `Fill`: Immutable fill/execution representation
- `Position`: Current position from fills

**Order States**:
- `NEW`: Order created, not yet submitted
- `SUBMITTED`: Submitted to broker/exchange
- `PARTIAL_FILL`: Partially executed
- `FILLED`: Fully executed
- `CANCELLED`: Cancelled by user/system
- `REJECTED`: Rejected by broker
- `EXPIRED`: Expired (GTC orders)

**Integration**:
```python
oms = OrderManagementSystem()
oms.register_order_callback(lambda order: print(f"Order updated: {order.status}"))
oms.register_fill_callback(lambda fill: process_fill(fill))
oms.register_position_callback(lambda pos: update_dashboard(pos))

order = oms.create_order(
    ticker="RELIANCE.NS",
    side=OrderSide.BUY,
    quantity=100,
    price=2500,
    strategy="indian_momentum",
    sector="Energy",
)

oms.submit_order(order.order_id)
print(oms.get_status())
```

### 3. Execution Management System (`ems.py`)

**Purpose**: Order routing and execution algorithms.

**Features**:
- Smart order routing (SOR) to venues
- Pluggable execution algorithms (TWAP, VWAP, POV, Sniper, etc.)
- Multi-broker support with failover
- Market impact minimization
- Broker-agnostic adapter pattern
- Real-time fill callbacks to OMS

**Execution Algorithms**:
- `MARKET`: Immediate market order execution
- `LIMIT`: Passive limit order
- `TWAP`: Time-Weighted Average Price
- `VWAP`: Volume-Weighted Average Price
- `POV`: Percentage-of-Volume
- `SNIPER`: Opportunistic limit order

**Broker Adapters**:
- `BaseBrokerAdapter`: Abstract base class for broker adapters
- `PaperBrokerAdapter`: Paper trading simulation

**Integration**:
```python
ems = ExecutionManagementSystem()
ems.set_oms(oms)

# Add paper broker
paper_broker = PaperBrokerAdapter(paper_config, market_data_provider)
ems.add_broker("paper", paper_broker, make_active=True)

# Submit with algorithm
strategy = ExecutionAlgorithm.TWAP
ems.submit_order(order.order_id, algorithm=strategy)

# Start scheduler for algo execution
ems.start_scheduler(interval_seconds=30)
```

### 4. Transaction Cost Model (`cost_model.py`)

**Purpose**: Comprehensive cost modeling per regulatory requirements.

**Features**:
- All Indian market charges:
  - STT (Securities Transaction Tax): 0.1% (delivery) / 0.025% (intraday)
  - Stamp Duty: 0.015% (delivery) / 0.003% (intraday)
  - Exchange charges: 0.00325% (NSE)
  - SEBI turnover fee: 0.0001%
  - GST: 18% on (brokerage + exchange + SEBI)
  - Brokerage: Broker-specific rates
- Configurable per-broker fee schedules (Zerodha, Groww, Upstox, Angel One, Shoonya)
- Support for F&O contracts

**Usage**:
```python
model = CostModel(broker="zerodha")
result = model.estimate_round_trip(
    shares=100,
    entry_price=500,
    exit_price=550,
    side=Side.BUY,
    product=ProductType.DELIVERY
)

print(f"Net P&L: ₹{result.net_pnl:.2f}")
print(f"Charges: {result.charges_entry}")
print(f"Net R:R: {result.net_reward_risk}")
```

### 5. Slippage Model (`slippage_model.py`)

**Purpose**: Realistic execution cost estimation based on liquidity and volatility.

**Features**:
- Slippage = f(volatility, liquidity, order_size, market_condition)
- Volatility component: ATR-based
- Liquidity component: Inverse to average daily volume
- Market impact: Square-root model (Almgren-Chriss)
- Spread cost: Bid-ask spread based
- VIX and time-of-day adjustments
- Tiered models for Large-Cap, Mid-Cap, Small-Cap, Illiquid

**Slippage Estimates**:
- Large Caps: 3-8 bps (typical)
- Mid Caps: 8-15 bps
- Small Caps: 15-30 bps
- Crisis/Volatile: 2x typical
- Auctions: 0.5x spreads

**Usage**:
```python
model = SlippageModel()
est = model.estimate_slippage(
    shares=1000,
    price=2500,
    avg_daily_volume=500000,
    daily_volatility_pct=2.0,
    vix=18,
)

print(f"Slippage: {est.bps:.2f} bps ({est.absolute:.2f})")
print(f"Components: {est.components}")

effective_price = model.apply_to_price(2500, 1000, 500000, 2.0, side="buy")
print(f"Effective buy price: ₹{effective_price:.2f}")
```

## Architecture Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                        Strategy Layer                           │
│  (RegimeAnalyzer, IndianMomentumStrategy, etc.)                 │
└───────────────┬─────────────────────────────────────────────────┘
                │ Signals generated
                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Signal Generator                           │
│  (per-ticker analysis, trend, sentiment, regime weights)       │
└───────────────┬─────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────┐
│               Pre-Trade Risk Engine                             │
│  (position limits, drawdown, capital, fat-finger checks)       │
└───────────────┬─────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Order Management                            │
│  (OMS - order state machine, fills, positions)                 │
└───────────────┬─────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Execution Management                          │
│  (EMS - SOR, algorithms, broker routing)                        │
└───────────────┬─────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Broker/Exchange                             │
│  (Shoonya Broker, Paper Trading, etc.)                        │
└─────────────────────────────────────────────────────────────────┘
```

## Key Improvements vs Original

### 1. Clear Separation of Concerns
- **Original**: Auto-bot contained all logic mixed together
- **Enhanced**: Separate modules for Risk, OMS, EMS, Costs, Slippage

### 2. Robust Risk Management
- **Original**: Risk checks embedded in bot logic
- **Enhanced**: Dedicated pre-trade risk engine with kill-switch architecture

### 3. Order Lifecycle Management
- **Original**: PaperTradeManager stored trades in SQLite
- **Enhanced**: OMS provides centralized order/position tracking with real-time updates

### 4. Realistic Cost Modeling
- **Original**: Basic charges (stubs)
- **Enhanced**: Complete Indian market cost model with STT, Stamp Duty, GST

### 5. Slippage-aware Execution
- **Original**: No slippage modeling
- **Enhanced**: Position-size, volatility, liquidity-aware slippage estimates

### 6. Pluggable Architecture
- **Original**: Broker-dependent execution
- **Enhanced**: Broker adapter pattern, multiple execution algorithms

## Testing

Tests directory structure:
- `_test_cost_model.py`: Test transaction cost calculations
- `_test_slippage_model.py`: Test slippage estimates
- `_test_pre_trade_risk.py`: Test risk engine logic
- `_test_oms.py`: Test OMS lifecycle
- `_test_ems.py`: Test execution algorithms

## Migration Path

To migrate from original `auto_bot.py` to enhanced version:

1. Add `cost_model.py`, `slippage_model.py`, `pre_trade_risk.py`, `oms.py`, `ems.py` to imports
2. Replace `PaperTradeManager` usage with `OMS`
3. Add `PreTradeRiskEngine` before OMS
4. Add `EMS` after OMS with algorithm selection
5. Integrate cost and slippage models into fill processing

## Documentation

- Architecture decisions: `docs/enhanced-architecture.md`
- API reference: `docs/api-reference.md`
- Examples: `examples/`

### 6. Kite Connect Broker Integration (`kite_broker.py`, `kite_adapter.py`)

**Purpose**: Live market data access and order execution via Zerodha Kite Connect API.

**Features**:
- OAuth2 authentication flow with automatic token management
- Live market data (quotes, OHLC, historical candles)
- Order management (place, modify, cancel, history)
- Position and holding tracking
- Paper trading mode with simulated fills
- Rate limiting and token caching
- Integration with EMS/OMS via `KiteBrokerAdapter`

**Key Classes**:
- `KiteBroker`: Main Kite Connect wrapper
- `KiteBrokerAdapter`: EMS-compatible broker adapter
- `Instrument`, `Quote`, `Order`: Data classes

**Authentication Flow**:
```python
from auto_bot_enhanced.kite_broker import create_kite_broker, authenticate_kite_broker

# Create broker (paper trading for testing)
broker = create_kite_broker(paper_trading=True)

# For live trading, authenticate via OAuth
broker_live = create_kite_broker(paper_trading=False)
authenticate_kite_broker(broker_live)  # Opens browser, handles callback
```

**Market Data**:
```python
# Live quotes
quotes = broker.get_quotes(["RELIANCE", "TCS", "INFY"])
for sym, q in quotes.items():
    print(f"{sym}: ₹{q.last_price:.2f}")

# OHLC
ohlc = broker.get_ohlc(["RELIANCE"])

# Historical data (30 days daily)
candles = broker.get_historical_data("RELIANCE", interval="day")
```

**Order Execution**:
```python
# Paper trading (simulated)
order = broker.place_order(
    tradingsymbol="RELIANCE",
    exchange="NSE",
    transaction_type="BUY",
    quantity=10,
    order_type="MARKET",
    product="CNC",
)

# Live trading (requires authentication)
order = broker.place_order(...)

# Order management
orders = broker.get_order_history()
trades = broker.get_trades()
positions = broker.get_positions()
holdings = broker.get_holdings()
```

**EMS Integration**:
```python
from auto_bot_enhanced.ems import ExecutionManagementSystem, BrokerConfig
from auto_bot_enhanced.kite_adapter import KiteBrokerAdapter

ems = ExecutionManagementSystem()
config = BrokerConfig(
    name="zerodha",
    api_key=os.getenv("ZERODHA_API_KEY"),
    api_secret=os.getenv("ZERODHA_API_SECRET"),
    paper_trading=True,  # Set False for live
)
kite_adapter = KiteBrokerAdapter(config)
ems.add_broker("zerodha", kite_adapter, make_active=True)

# Submit order with execution algorithm
ems.submit_order(order_id, algorithm=ExecutionAlgorithm.TWAP)
```

**Environment Variables**:
```bash
export ZERODHA_API_KEY="your_api_key"
export ZERODHA_API_SECRET="your_api_secret"
export ZERODHA_ACCESS_TOKEN="your_access_token"  # Optional, can be generated
```

**Files**:
- `kite_broker.py`: Main Kite Connect wrapper
- `kite_adapter.py`: EMS adapter for Kite
- `examples/kite_live_example.py`: Complete usage examples

## Testing

Tests directory structure:
- `_test_cost_model.py`: Test transaction cost calculations
- `_test_slippage_model.py`: Test slippage estimates
- `_test_pre_trade_risk.py`: Test risk engine logic
- `_test_oms.py`: Test OMS lifecycle
- `_test_ems.py`: Test execution algorithms
- `_test_kite_broker.py`: Test Kite broker integration

## Migration Path

To migrate from original `auto_bot.py` to enhanced version:

1. Add `cost_model.py`, `slippage_model.py`, `pre_trade_risk.py`, `oms.py`, `ems.py`, `kite_broker.py`, `kite_adapter.py` to imports
2. Replace `PaperTradeManager` usage with `OMS`
3. Add `PreTradeRiskEngine` before OMS
4. Add `EMS` after OMS with algorithm selection
5. Integrate cost and slippage models into fill processing
6. Replace `ShoonyaBroker` with `KiteBroker` for live market data and trading

## Documentation

- Architecture decisions: `docs/enhanced-architecture.md`
- API reference: `docs/api-reference.md`
- Examples: `examples/`
- Kite integration guide: `examples/kite_live_example.py`

## References

- Deep Research Report: `../../Downloads/deep-research-report.md`
- Original Bot: `../../auto_bot.py`
- Config: `../../config.py`
- Risk Manager (legacy): `../../utils/risk_manager.py`
- Paper Trade Manager (legacy): `../../utils/paper_trade_manager.py`
- Shoonya Broker (legacy): `../../utils/shoonya_broker.py`
- Kite Connect API: https://kite.trade/docs/connect/v3/