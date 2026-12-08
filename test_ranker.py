#!/usr/bin/env python
"""Test the high-throughput ranking engine with Fin-VADER sentiment."""
import sys
sys.path.insert(0, 'Z:/Sham_5/SmartTrader-X')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from recommender.ranking import (
    create_high_throughput_ranker,
    rank_for_recommendations,
    analyze_sentiment,
    classify,
)

# Create test price data
def create_test_frame(ticker: str, start_price: float, volatility: float = 0.01, days: int = 90):
    """Generate synthetic price data for a ticker."""
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    # Simple random walk with drift
    prices = [start_price]
    for i in range(1, days):
        change = np.random.normal(0.001, volatility)  # 0.1% drift, volatility-based
        prices.append(prices[-1] * (1 + change))
    
    return pd.DataFrame({
        'Open': prices,
        'High': [p * 1.01 for p in prices],
        'Low': [p * 0.99 for p in prices],
        'Close': prices,
        'Volume': np.random.randint(1000000, 5000000, days),
    }, index=dates)

print("=== High-Throughput Ranker Test ===\n")

# Create test data for 50+ stocks
np.random.seed(42)  # Reproducibility
tickers = [f"TCS.NS", "INFY.NS", "HDFCBANK.NS", "RELIANCE.NS", "AXISBANK.NS",
           "ITC.NS", "HINDUNILVR.NS", "SBIN.NS", "MARUTI.NS", "LAHIRI.NS",
           "TATASTEEL.NS", "JSWSTEEL.NS", "BHARTIARTL.NS", "NTPC.NS", "ADANIPORTS.NS",
           "CIPLA.NS", "SUNPHARMA.NS", "DIVISLAB.NS", "DRREDDY.NS", "ECLERK.NS",
           "WIPRO.NS", "TECHM.NS", "COALINDIA.NS", "SAIL.NS", "BHEL.NS",
           "ONGC.NS", "GAIL.NS", "BPCL.NS", "IDEA.NS", "JIOFIN.NS",
           "TATAMOTORS.NS", "M&M.NS", "HEROMOTOCO.NS", "BAJAJFINSV.NS", "SHREECEM.NS",
           "GRASIM.NS", "ULTRACEMCO.NS", "ASHOKLEY.NS", "CENGINE.NS", "PERSISTENT.NS",
           "ZOMATO.NS", "DTCL.NS", "NAVITAS.NS", "AARTIIND.NS", "GRUNDEN.NS",
           "GILLETTE.NS", "DABUR.NS", "NESTLEIND.NS", "DIVISLAB.NS"]

# Generate price frames
tickers = {t: create_test_frame(t, 1000 + np.random.uniform(-200, 200)) for t in tickers[:50]}

sectors = {
    'TCS.NS': 'IT', 'INFY.NS': 'IT', 'TECHM.NS': 'IT', 'WIPRO.NS': 'IT',
    'HDFCBANK.NS': 'Banking', 'SBIN.NS': 'Banking', 'AXISBANK.NS': 'Banking',
    'RELIANCE.NS': 'Diversified', 'ITC.NS': 'FMCG', 'HINDUNILVR.NS': 'FMCG',
    'MARUTI.NS': 'Auto', 'M&M.NS': 'Auto', 'HEROMOTOCO.NS': 'Auto',
    'TATASTEEL.NS': 'Metals', 'JSWSTEEL.NS': 'Metals', 'SAIL.NS': 'Metals',
    'NTPC.NS': 'Energy', 'ONGC.NS': 'Energy', 'GAIL.NS': 'Energy',
    'BIPPLA.NS': 'Auto', 'ZOMATO.NS': 'IT', 'CIPLA.NS': 'Pharma',
}

print("Test data prepared:")
print(f"  Tickers: {len(tickers)}")
print(f"  Sectors mapped: {len(sectors)}")
print()

# Test the ranker
ranker = create_high_throughput_ranker(max_workers=5)
result = ranker.rank_stocks(tickers, sectors, max_buys=10, max_sells=10)

print(f"Ranking Results:")
print(f"  Timestamp: {result.timestamp}")
print(f"  Total stocks processed: {result.total_stocks}")
print(f"  Processing time: {result.processing_time_sec}s")
print(f"  Throughput: {result.throughput_stocks_per_sec} stocks/sec")
print()

print("TOP 10 BUY RECOMMENDATIONS:")
for i, stock in enumerate(result.top_buys, 1):
    print(f"  {i}. {stock.ticker:<15} {stock.signal.upper():<8} "
          f"Score: {stock.rank_score:+.3f} | Price: ₹{stock.last_price:>8.2f} | "
          f"Sentiment: {stock.sentiment_score:+.3f} ({stock.sentiment_class})")

print()
print("TOP 10 SELL RECOMMENDATIONS:")
for i, stock in enumerate(result.top_sells, 1):
    print(f"  {i}. {stock.ticker:<15} {stock.signal.upper():<8} "
          f"Score: {stock.rank_score:+.3f} | Price: ₹{stock.last_price:>8.2f} | "
          f"Sentiment: {stock.sentiment_score:+.3f} ({stock.sentiment_class})")

if result.top_buys or result.top_sells:
    print()
    print("SUCCESS: High-throughput ranker working!")
else:
    print()
    print("WARNING: No buy/sell signals generated (all neutral)")

# Test the simpler function interface
print("\n=== Testing rank_for_recommendations() ===")
recs = rank_for_recommendations(tickers, sectors)
print(f"Total recommendations: {len(recs)}")
for r in recs[:3]:
    print(f"  {r['ticker']}: {r['signal']} (score={r['rank_score']}, sentiment={r['sentiment_score']})")