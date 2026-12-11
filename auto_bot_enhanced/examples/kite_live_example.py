"""
Example: Using Kite Connect (Zerodha) for Live Market Data and Trading

This example demonstrates:
1. Setting up Kite broker with OAuth2 authentication
2. Fetching live market data (quotes, OHLC, historical)
3. Paper trading mode (simulated orders)
4. Live trading mode (real orders)
5. Integration with EMS/OMS

Prerequisites:
- Zerodha Kite Connect API credentials
- pip install kiteconnect

Environment variables needed:
- ZERODHA_API_KEY
- ZERODHA_API_SECRET
- ZERODHA_ACCESS_TOKEN (optional, can be generated via OAuth)
"""

import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Fix Windows console encoding for Rupee symbol
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from auto_bot_enhanced.kite_broker import KiteBroker, create_kite_broker, authenticate_kite_broker
from auto_bot_enhanced.kite_adapter import KiteBrokerAdapter
from auto_bot_enhanced.ems import ExecutionManagementSystem, ExecutionAlgorithm, BrokerConfig
from auto_bot_enhanced.oms import OrderManagementSystem, OrderSide, OrderType, TimeInForce
from auto_bot_enhanced.pre_trade_risk import PreTradeRiskEngine, RiskLimits


def setup_logging():
    """Configure logging."""
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def demo_live_market_data():
    """Demonstrate live market data fetching."""
    print("\n" + "="*60)
    print("DEMO: Live Market Data")
    print("="*60)
    
    # Create broker in paper trading mode (no auth needed for quotes)
    broker = create_kite_broker(paper_trading=True)
    
    # For live market data, we need authentication
    # In paper mode, quotes will be simulated or fetched from cache
    
    # Try to load cached token
    if broker._load_token_cache():
        print("Loaded cached access token")
    else:
        print("No cached token - will use paper/simulated data")
    
    # Get quotes for some stocks
    symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]
    
    print(f"\nFetching quotes for: {', '.join(symbols)}")
    quotes = broker.get_quotes(symbols)
    
    for sym, quote in quotes.items():
        print(f"  {sym}: ₹{quote.last_price:.2f} (Change: {quote.change:+.2f}%)")
    
    # Get OHLC
    print("\nFetching OHLC...")
    ohlc = broker.get_ohlc(symbols[:3])
    for sym, data in ohlc.items():
        print(f"  {sym}: O={data['open']:.2f} H={data['high']:.2f} L={data['low']:.2f} C={data['close']:.2f}")
    
    # Get historical data (last 30 days)
    print("\nFetching historical data for RELIANCE (last 30 days)...")
    candles = broker.get_historical_data("RELIANCE", interval="day")
    if candles:
        print(f"  Got {len(candles)} candles")
        print(f"  Latest: {candles[-1]['date']} - Close: ₹{candles[-1]['close']:.2f}")
    
    print("\nBroker status:", broker.get_status())


def demo_paper_trading():
    """Demonstrate paper trading mode."""
    print("\n" + "="*60)
    print("DEMO: Paper Trading")
    print("="*60)
    
    broker = create_kite_broker(paper_trading=True)
    
    # Place a paper buy order
    print("\nPlacing paper BUY order: 10 RELIANCE @ MARKET")
    order = broker.place_order(
        tradingsymbol="RELIANCE",
        exchange="NSE",
        transaction_type="BUY",
        quantity=10,
        order_type="MARKET",
        product="CNC",
    )
    print(f"  Order ID: {order.order_id}")
    print(f"  Status: {order.status}")
    print(f"  Filled: {order.filled_quantity} @ ₹{order.average_price:.2f}")
    
    # Place a paper limit sell order
    print("\nPlacing paper SELL limit order: 5 RELIANCE @ ₹2600")
    order2 = broker.place_order(
        tradingsymbol="RELIANCE",
        exchange="NSE",
        transaction_type="SELL",
        quantity=5,
        order_type="LIMIT",
        product="CNC",
        price=2600.0,
    )
    print(f"  Order ID: {order2.order_id}")
    print(f"  Status: {order2.status}")
    
    # Check paper positions
    print("\nPaper Positions:")
    positions = broker.get_positions()
    for pos in positions.get('net', []):
        print(f"  {pos['tradingsymbol']}: Qty={pos['quantity']}, Avg={pos['average_price']:.2f}, PnL={pos['pnl']:.2f}")
    
    # Check paper trades
    print("\nPaper Trades:")
    trades = broker.get_trades()
    for trade in trades:
        print(f"  {trade['tradingsymbol']}: {trade['transaction_type']} {trade['quantity']} @ ₹{trade['price']:.2f}")
    
    print("\nBroker status:", broker.get_status())


def demo_ems_integration():
    """Demonstrate EMS integration with Kite broker."""
    print("\n" + "="*60)
    print("DEMO: EMS Integration")
    print("="*60)
    
    # Create OMS
    oms = OrderManagementSystem()
    
    # Create EMS
    ems = ExecutionManagementSystem()
    ems.set_oms(oms)
    
    # Create Kite broker adapter
    config = BrokerConfig(
        name="zerodha",
        api_key=os.getenv("ZERODHA_API_KEY", "demo_key"),
        api_secret=os.getenv("ZERODHA_API_SECRET", "demo_secret"),
        paper_trading=True,
    )
    
    kite_adapter = KiteBrokerAdapter(config)
    ems.add_broker("zerodha", kite_adapter, make_active=True)
    
    # Set market data provider
    def market_data_provider(ticker: str) -> dict:
        # In real usage, this would fetch from Kite or another source
        return {'last': 2500.0, 'bid': 2499.5, 'ask': 2500.5}
    
    ems.set_market_data_provider(market_data_provider)
    
    # Create an order in OMS
    order = oms.create_order(
        ticker="RELIANCE",
        side=OrderSide.BUY,
        quantity=10,
        order_type=OrderType.MARKET,
        price=None,
        time_in_force=TimeInForce.DAY,
        strategy="indian_momentum",
        sector="Energy",
    )
    
    print(f"Created order: {order.order_id[:8]} {order.side.value} {order.quantity} {order.ticker}")
    
    # Submit via EMS with TWAP algorithm
    print("Submitting via EMS with TWAP algorithm...")
    success = ems.submit_order(order.order_id, algorithm=ExecutionAlgorithm.TWAP)
    print(f"  Success: {success}")
    
    # Check order status
    updated_order = oms.get_order(order.order_id)
    print(f"  Order status: {updated_order.status.value}")
    
    # Get EMS status
    print("\nEMS Status:", ems.get_status())
    print("OMS Metrics:", oms.get_metrics())


def demo_risk_engine_integration():
    """Demonstrate Pre-Trade Risk Engine with Kite."""
    print("\n" + "="*60)
    print("DEMO: Pre-Trade Risk Engine Integration")
    print("="*60)
    
    # Create risk engine
    risk_engine = PreTradeRiskEngine()
    
    # Simulate some existing positions
    risk_engine.update_position(
        ticker="RELIANCE.NS",
        shares=50,
        price=2400.0,
        side="BUY",
        sector="Energy",
        cap_eligible=True,
    )
    
    risk_engine.update_position(
        ticker="TCS.NS",
        shares=20,
        price=3500.0,
        side="BUY",
        sector="IT",
        cap_eligible=True,
    )
    
    # Try to place a new order - should be checked against limits
    print("\nChecking risk for new order: 100 RELIANCE @ ₹2500")
    result = risk_engine.check_order(
        ticker="RELIANCE.NS",
        shares=100,
        price=2500.0,
        side="BUY",
        sector="Energy",
        reference_price=2500.0,
        last_close=2480.0,
    )
    
    print(f"  Action: {result.action.value}")
    print(f"  Message: {result.message}")
    print(f"  Allowed Quantity: {result.allowed_quantity}")
    print(f"  Details: {result.details}")
    
    # Check risk status
    print("\nRisk Engine Status:")
    status = risk_engine.get_status()
    for key, value in status.items():
        print(f"  {key}: {value}")


def demo_live_trading_setup():
    """Show how to set up live trading (requires credentials)."""
    print("\n" + "="*60)
    print("DEMO: Live Trading Setup (requires credentials)")
    print("="*60)
    
    # Check if credentials are available
    api_key = os.getenv("ZERODHA_API_KEY")
    api_secret = os.getenv("ZERODHA_API_SECRET")
    
    if not api_key or not api_secret:
        print("ZERODHA_API_KEY and ZERODHA_API_SECRET not set in environment")
        print("Skipping live trading setup demo")
        print("\nTo enable live trading:")
        print("1. Get API credentials from https://developers.kite.trade")
        print("2. Set environment variables:")
        print("   export ZERODHA_API_KEY='your_api_key'")
        print("   export ZERODHA_API_SECRET='your_api_secret'")
        print("3. Run authentication flow:")
        print("   broker = create_kite_broker(paper_trading=False)")
        print("   authenticate_kite_broker(broker)")
        return
    
    # Create broker in live mode
    broker = create_kite_broker(paper_trading=False)
    
    # Check if already authenticated
    if broker.is_authenticated():
        print("Already authenticated!")
        profile = broker.get_profile()
        print(f"User: {profile.get('user_id')}")
        
        # Get margins
        margins = broker.get_margins()
        if margins:
            print(f"Available margin: ₹{margins.get('equity', {}).get('available', {}).get('cash', 0):,.2f}")
    else:
        print("Not authenticated. Run authenticate_kite_broker(broker) to login.")
        print(f"Login URL: {broker.get_login_url()}")
    
    print("\nBroker status:", broker.get_status())


def demo_full_integration():
    """Full integration example: Risk -> OMS -> EMS -> Kite"""
    print("\n" + "="*60)
    print("DEMO: Full Integration (Risk -> OMS -> EMS -> Kite)")
    print("="*60)
    
    # 1. Risk Engine
    risk_engine = PreTradeRiskEngine()
    
    # 2. OMS
    oms = OrderManagementSystem()
    
    # 3. EMS
    ems = ExecutionManagementSystem()
    ems.set_oms(oms)
    
    # 4. Kite Broker (paper trading)
    config = BrokerConfig(
        name="zerodha",
        api_key=os.getenv("ZERODHA_API_KEY", "demo"),
        api_secret=os.getenv("ZERODHA_API_SECRET", "demo"),
        paper_trading=True,
    )
    kite_adapter = KiteBrokerAdapter(config)
    ems.add_broker("zerodha", kite_adapter, make_active=True)
    
    # Market data provider (in production, use kite_adapter.get_kite_broker().get_quotes)
    def market_data_provider(ticker: str) -> dict:
        kite = kite_adapter.get_kite_broker()
        quotes = kite.get_quotes([ticker.replace('.NS', '')])
        if quotes:
            q = quotes[ticker.replace('.NS', '')]
            return {'last': q.last_price, 'bid': q.last_price - 0.5, 'ask': q.last_price + 0.5}
        return {'last': 2500.0}
    
    ems.set_market_data_provider(market_data_provider)
    
    # Simulate a trading signal
    signal = {
        'ticker': 'RELIANCE.NS',
        'side': 'BUY',
        'price': 2500.0,
        'quantity': 50,
        'stop_loss': 2400.0,
        'target': 2700.0,
        'sector': 'Energy',
        'strategy': 'indian_momentum',
    }
    
    print(f"\nProcessing signal: {signal['side']} {signal['quantity']} {signal['ticker']} @ ₹{signal['price']}")
    
    # Step 1: Pre-trade risk check
    risk_result = risk_engine.check_order(
        ticker=signal['ticker'],
        shares=signal['quantity'],
        price=signal['price'],
        side=signal['side'],
        sector=signal['sector'],
        reference_price=signal['price'],
        last_close=2480.0,
    )
    
    print(f"\n1. Risk Check: {risk_result.action.value} - {risk_result.message}")
    if not risk_result.is_allowed:
        print("   Order blocked by risk engine!")
        return
    
    allowed_qty = risk_result.allowed_quantity
    print(f"   Allowed quantity: {allowed_qty}")
    
    # Step 2: Create order in OMS
    order = oms.create_order(
        ticker=signal['ticker'],
        side=OrderSide.BUY if signal['side'] == 'BUY' else OrderSide.SELL,
        quantity=allowed_qty,
        order_type=OrderType.MARKET,
        price=signal['price'],
        time_in_force=TimeInForce.DAY,
        strategy=signal['strategy'],
        sector=signal['sector'],
        tags={'stop_loss': str(signal['stop_loss']), 'target': str(signal['target'])},
    )
    print(f"\n2. OMS Order Created: {order.order_id[:8]}")
    
    # Step 3: Submit via EMS
    success = ems.submit_order(order.order_id, algorithm=ExecutionAlgorithm.MARKET)
    print(f"\n3. EMS Submit: {'Success' if success else 'Failed'}")
    
    # Step 4: Check final status
    updated_order = oms.get_order(order.order_id)
    print(f"   Final Status: {updated_order.status.value}")
    print(f"   Filled: {updated_order.filled_quantity}/{updated_order.quantity} @ ₹{updated_order.avg_fill_price:.2f}")
    
    # Step 5: Check positions
    positions = oms.get_all_positions()
    print(f"\n4. Current Positions:")
    for sym, pos in positions.items():
        print(f"   {sym}: {pos.quantity} @ ₹{pos.avg_entry_price:.2f} (Unrealized PnL: ₹{pos.unrealized_pnl:.2f})")


def main():
    """Run all demos."""
    setup_logging()
    
    print("\n" + "#"*60)
    print("# Kite Connect (Zerodha) Integration Examples")
    print("#"*60)
    
    # Demo 1: Live market data
    try:
        demo_live_market_data()
    except Exception as e:
        print(f"Live market data demo failed: {e}")
    
    # Demo 2: Paper trading
    try:
        demo_paper_trading()
    except Exception as e:
        print(f"Paper trading demo failed: {e}")
    
    # Demo 3: EMS integration
    try:
        demo_ems_integration()
    except Exception as e:
        print(f"EMS integration demo failed: {e}")
    
    # Demo 4: Risk engine integration
    try:
        demo_risk_engine_integration()
    except Exception as e:
        print(f"Risk engine demo failed: {e}")
    
    # Demo 5: Live trading setup
    try:
        demo_live_trading_setup()
    except Exception as e:
        print(f"Live trading setup demo failed: {e}")
    
    # Demo 6: Full integration
    try:
        demo_full_integration()
    except Exception as e:
        print(f"Full integration demo failed: {e}")
    
    print("\n" + "="*60)
    print("All demos completed!")
    print("="*60)


if __name__ == "__main__":
    main()