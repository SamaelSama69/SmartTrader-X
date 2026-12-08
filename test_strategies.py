import sys
sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import json

# Import strategies
from strategies.indian_momentum import IndianMomentumStrategy
from strategies.stocks import StockStrategy, MomentumBreakoutStrategy, SectorRotationStrategy, OpeningRangeBreakout
from strategies.algorithms import (
    IndianMomentumAlgorithm,
    BuffettValueAlgorithm,
    DalioAllWeatherAlgorithm,
    BullsAIStyleAlgorithm,
    WoodDisruptiveGrowthAlgorithm,
    MomentumBreakoutAlgorithm,
    SectorRotationAlgorithm,
    MeanReversionBBAlgorithm,
    NiftyOptionsWriter,
    BudgetDayStrategy,
    NormalizedMomentumAlgorithm
)

# Get tickers and data
tickers = [
    'TCS.NS', 'RELIANCE.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS',
    'SBIN.NS', 'ITC.NS', 'HINDUNILVR.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS',
    'LT.NS', 'ASIANPAINT.NS', 'MARUTI.NS', 'SUNPHARMA.NS', 'TATASTEEL.NS',
    'WIPRO.NS', 'AXISBANK.NS', 'BAJFINANCE.NS', 'NESTLEIND.NS', 'ULTRACEMCO.NS'
]

end = datetime.now()
start = end - timedelta(days=14)

frames = {}
benchmark_df = None

for t in tickers:
    try:
        hist = yf.Ticker(t).history(start=start, end=end, auto_adjust=True)
        if len(hist) >= 5:
            frames[t] = hist
    except Exception as e:
        pass

# Get benchmark (NIFTY)
try:
    benchmark_df = yf.Ticker('^NSEI').history(start=start, end=end, auto_adjust=True)
except:
    pass

# Get sentiment for each ticker
from recommender.ranking.news import fetch_sentiment
sentiment_scores = {}
for t in frames:
    try:
        score, cls = fetch_sentiment(t, 'unknown')
        sentiment_scores[t] = score
        print(f"  {t}: sentiment={score:.3f} ({cls})")
    except Exception as e:
        sentiment_scores[t] = 0.0

print("\n" + "="*80)
print("STRATEGY ANALYSIS ON PAST 2 WEEKS DATA")
print("="*80)

# Test each strategy
strategies_results = {}

# 1. IndianMomentumStrategy (from indian_momentum.py)
print("\n1. IndianMomentumStrategy (indian_momentum.py)")
strategy1 = IndianMomentumStrategy()
results1 = {}
for ticker, df in frames.items():
    result = strategy1.analyze_ticker(ticker, df, benchmark_df, sentiment_scores.get(ticker, 0.0))
    results1[ticker] = result
    print(f"  {ticker}: {result['signal']} (conf={result['confidence']:.2f}) - {result['reason'][:60]}...")
strategies_results['IndianMomentumStrategy'] = results1

# 2. StockStrategy (from stocks.py) 
print("\n2. StockStrategy (stocks.py)")
strategy2 = StockStrategy()
results2 = {}
for ticker, df in frames.items():
    result = strategy2.analyze_ticker(ticker, detailed=False, regime='BULL_TREND', sector_boost=0.0)
    results2[ticker] = result
    print(f"  {ticker}: {result['signal']} (conf={result['confidence']:.2f})")
strategies_results['StockStrategy'] = results2

# 3. MomentumBreakoutStrategy (from stocks.py)
print("\n3. MomentumBreakoutStrategy (stocks.py)")
strategy3 = MomentumBreakoutStrategy()
results3 = strategy3.find_breakouts(list(frames.keys()))
for r in results3:
    print(f"  {r['ticker']}: {r['signal']} (conf={r['confidence']:.2f}), vol_ratio={r['volume_ratio']:.2f}")
strategies_results['MomentumBreakoutStrategy'] = results3

# 4. SectorRotationStrategy (from stocks.py)
print("\n4. SectorRotationStrategy (stocks.py)")
strategy4 = SectorRotationStrategy()
results4 = strategy4.get_sector_performance()
print(f"  Sector performance: {results4}")
top_sectors = strategy4.recommend_sectors()
print(f"  Top sectors: {top_sectors}")
strategies_results['SectorRotationStrategy'] = {'sectors': results4, 'top': top_sectors}

# 5. OpeningRangeBreakout (from stocks.py) - skip as it needs intraday data
print("\n5. OpeningRangeBreakout (stocks.py) - SKIPPED (needs intraday)")

# 6. IndianMomentumAlgorithm (from algorithms.py)
print("\n6. IndianMomentumAlgorithm (algorithms.py)")
strategy6 = IndianMomentumAlgorithm()
strategy6._is_backtesting = True  # Skip OI fetch
results6 = {}
for ticker, df in frames.items():
    result = strategy6.analyze(ticker, df, sentiment_scores.get(ticker, 0.0), 0.0)
    results6[ticker] = result
    print(f"  {ticker}: {result['signal']} (conf={result['confidence']:.2f}, score={result['score']})")
strategies_results['IndianMomentumAlgorithm'] = results6

# 7. BuffettValueAlgorithm
print("\n7. BuffettValueAlgorithm")
strategy7 = BuffettValueAlgorithm()
results7 = {}
for ticker in frames:
    result = strategy7.analyze(ticker)
    results7[ticker] = result
    print(f"  {ticker}: {result['signal']} (conf={result['confidence']:.2f}, score={result['score']})")
strategies_results['BuffettValueAlgorithm'] = results7

# 8. BullsAIStyleAlgorithm
print("\n8. BullsAIStyleAlgorithm")
strategy8 = BullsAIStyleAlgorithm()
results8 = {}
for ticker, df in frames.items():
    result = strategy8.analyze(ticker, df)
    results8[ticker] = result
    print(f"  {ticker}: {result['signal']} (conf={result['confidence']:.2f}, score={result['score']})")
strategies_results['BullsAIStyleAlgorithm'] = results8

# 9. MomentumBreakoutAlgorithm
print("\n9. MomentumBreakoutAlgorithm")
strategy9 = MomentumBreakoutAlgorithm()
strategy9._is_backtesting = True
results9 = {}
for ticker, df in frames.items():
    result = strategy9.analyze(ticker, df)
    results9[ticker] = result
    print(f"  {ticker}: {result['signal']} (conf={result['confidence']:.2f})")
strategies_results['MomentumBreakoutAlgorithm'] = results9

# 10. SectorRotationAlgorithm
print("\n10. SectorRotationAlgorithm")
strategy10 = SectorRotationAlgorithm()
strategy10._is_backtesting = True
results10 = {}
for ticker, df in frames.items():
    result = strategy10.analyze(ticker, df)
    results10[ticker] = result
    print(f"  {ticker}: {result['signal']} (conf={result['confidence']:.2f})")
strategies_results['SectorRotationAlgorithm'] = results10

# 11. MeanReversionBBAlgorithm
print("\n11. MeanReversionBBAlgorithm")
strategy11 = MeanReversionBBAlgorithm()
results11 = {}
for ticker, df in frames.items():
    result = strategy11.analyze(ticker, df)
    results11[ticker] = result
    print(f"  {ticker}: {result['signal']} (conf={result['confidence']:.2f})")
strategies_results['MeanReversionBBAlgorithm'] = results11

# 12. NormalizedMomentumAlgorithm
print("\n12. NormalizedMomentumAlgorithm")
strategy12 = NormalizedMomentumAlgorithm()
results12 = {}
for ticker, df in frames.items():
    result = strategy12.analyze(ticker, df)
    results12[ticker] = result
    print(f"  {ticker}: {result['signal']} (conf={result['confidence']:.2f})")
strategies_results['NormalizedMomentumAlgorithm'] = results12

print("\n" + "="*80)
print("SUMMARY: BUY/SELL SIGNALS BY STRATEGY")
print("="*80)

for strat_name, results in strategies_results.items():
    buys = []
    sells = []
    holds = 0
    if isinstance(results, list):
        for r in results:
            if r.get('signal') == 'BUY':
                buys.append(r['ticker'])
            elif r.get('signal') == 'SELL':
                sells.append(r['ticker'])
            else:
                holds += 1
    else:
        for ticker, r in results.items():
            sig = r.get('signal', 'HOLD')
            if sig == 'BUY':
                buys.append(ticker)
            elif sig == 'SELL':
                sells.append(ticker)
            else:
                holds += 1
    print(f"\n{strat_name}:")
    print(f"  BUY:  {buys}")
    print(f"  SELL: {sells}")
    print(f"  HOLD: {holds}")

# Save results
with open('strategy_comparison_results.json', 'w') as f:
    # Convert to serializable
    serializable = {}
    for k, v in strategies_results.items():
        if isinstance(v, list):
            serializable[k] = v
        else:
            serializable[k] = {tk: {key: val for key, val in r.items() if isinstance(val, (str, int, float, bool, type(None)))} 
                             for tk, r in v.items()}
    json.dump(serializable, f, indent=2, default=str)

print("\nResults saved to strategy_comparison_results.json")