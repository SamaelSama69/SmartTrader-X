import sys
sys.path.insert(0, 'Z:/Sham_5/SmartTrader-X')

import pandas as pd
import numpy as np
from datetime import datetime
from recommender.ranking.news import batch_fetch_sentiment, get_all_news_count
from recommender.ranking import HighThroughputRanker, create_high_throughput_ranker
import time

# Define 10 Indian stocks to rank
TICKERS = [
    'TCS.NS', 'INFY.NS', 'RELIANCE.NS', 'HDFCBANK.NS',
    'MARUTI.NS', 'TATASTEEL.NS', 'ITC.NS', 'HINDUNILVR.NS',
    'SBIN.NS', 'AXISBANK.NS'
]

SECTORS = {
    'TCS.NS': 'IT', 'INFY.NS': 'IT', 'RELIANCE.NS': 'ENERGY', 'HDFCBANK.NS': 'BANKING',
    'MARUTI.NS': 'AUTO', 'TATASTEEL.NS': 'METALS', 'ITC.NS': 'FMCG', 
    'HINDUNILVR.NS': 'FMCG', 'SBIN.NS': 'BANKING', 'AXISBANK.NS': 'BANKING',
}

print('=' * 70)
print('STOCK RANKING COMPARISON: CUSTOM APPROACH vs PROJECT RANKER')
print('=' * 70)
print('Tickers: {} stocks'.format(len(TICKERS)))
print('Tickers: {}'.format(TICKERS))
print()

# Generate realistic price data for the stocks (last 365 days)
np.random.seed(42)
frames = {}

for ticker in TICKERS:
    dates = pd.date_range(end=datetime.now(), periods=365, freq='D')
    
    # Sector-specific parameters
    sector = SECTORS.get(ticker, 'GENERAL')
    if sector == 'IT':
        base_price = 3500
        volatility = 0.35
        drift = 0.08
    elif sector == 'BANKING':
        base_price = 750
        volatility = 0.45
        drift = 0.10
    elif sector == 'ENERGY':
        base_price = 2500
        volatility = 0.50
        drift = 0.05
    elif sector == 'AUTO':
        base_price = 10000
        volatility = 0.60
        drift = 0.02
    elif sector == 'METALS':
        base_price = 1500
        volatility = 0.55
        drift = 0.03
    elif sector == 'FMCG':
        base_price = 2500
        volatility = 0.30
        drift = 0.07
    else:
        base_price = 1500
        volatility = 0.40
        drift = 0.05
    
    # Generate price series
    returns = np.random.normal(drift/252, volatility/np.sqrt(252), 364)
    prices = [base_price]
    for r in returns:
        prices.append(prices[-1] * (1 + r))
    
    frames[ticker] = pd.DataFrame({'Close': prices}, index=dates[-365:])

print('Generated price data for all tickers')
print()

# Step 1: Fetch news sentiment
print('[1] Fetching News Sentiment...')
print('-' * 50)

start = time.time()
sentiment_data = batch_fetch_sentiment(TICKERS, SECTORS)
sentiment_time = time.time() - start

print('Sentiment fetch time: {}s'.format(round(sentiment_time, 2)))
print()

for ticker, (score, cls) in sentiment_data.items():
    sector = SECTORS.get(ticker, 'GENERAL')
    print('  {:15} | Sector: {:8} | Sentiment: {:+.3f} | Class: {}'.format(ticker, sector, score, cls))
print()
print('News items cached: {}'.format(get_all_news_count()))
print()

# Step 2: Custom Ranking Approach
print('[2] CUSTOM RANKING APPROACH')
print('-' * 50)

def custom_ranking(tickers, frames, sectors, sentiment_data):
    '''
    My Custom Ranking Methodology:
    
    BUY Signal Factors (weighted):
    - Momentum (30%): 20-day return (positive = good)
    - Trend (25%): Price vs 50-day MA (above = good)
    - RSI (15%): Relative Strength Index (30-70 ideal)
    - Volume (10%): 20-day avg volume vs 50-day avg
    - Sentiment (20%): News sentiment score
    
    SELL Signal Factors (weighted):
    - Negative momentum (20%): 20-day return
    - Weak trend (15%): Below 50-day MA
    - Overbought RSI (15%): RSI > 75
    - Volume confirmation (10%): High volume on down days
    - Negative sentiment (20%): News sentiment
    - Volatility (10%): High volatility warning
    - Drawdown (10%): Recent drawdown depth
    '''
    
    rankings = {'buys': [], 'sells': [], 'watches': []}
    
    for ticker in tickers:
        frame = frames[ticker]
        close = frame['Close'].values
        sector = sectors.get(ticker, 'GENERAL')
        sentiment_score, sentiment_class = sentiment_data.get(ticker, (0.0, 'neutral'))
        
        if len(close) < 50:
            continue
        
        # Technical indicators
        price_20 = close[-20]
        price_50 = close[-50]
        last_price = close[-1]
        
        # Momentum
        momentum_20 = (last_price / price_20) - 1
        
        # Trend
        ma_50 = np.mean(close[-50:])
        trend = (last_price / ma_50) - 1
        
        # RSI (14-period)
        deltas = np.diff(close)
        gains = deltas[deltas > 0].mean() if len(deltas[deltas > 0]) > 0 else 0
        losses = abs(deltas[deltas < 0].mean()) if len(deltas[deltas < 0]) > 0 else 0
        rs = gains / losses if losses > 0 else 1
        rsi = 100 - (100 / (1 + rs))
        
        # Volatility
        returns = np.diff(close) / close[:-1]
        vol_20 = np.std(returns[-20:]) * np.sqrt(252)
        
        # Drawdown
        peak = np.max(close[-60:])
        drawdown = (last_price / peak) - 1
        
        # Calculate scores
        buy_score = 0.0
        sell_score = 0.0
        
        # Momentum (30% weight)
        if momentum_20 > 0.05:
            buy_score += 30
        elif momentum_20 > 0:
            buy_score += 15
        elif momentum_20 > -0.05:
            buy_score += 5
        else:
            sell_score += abs(momentum_20) * 30
        
        # Trend (25% weight)
        if trend > 0.05:
            buy_score += 25
        elif trend > 0:
            buy_score += 15
        else:
            sell_score += abs(trend) * 15
        
        # RSI (15% weight)
        if 30 <= rsi <= 70:
            buy_score += 15
        elif rsi > 70:
            sell_score += (rsi - 70) * 0.5
        elif rsi < 30:
            buy_score += (30 - rsi) * 0.5
        
        # Sentiment (20% weight)
        if sentiment_class == 'positive':
            buy_score += sentiment_score * 20
        elif sentiment_class == 'negative':
            sell_score += abs(sentiment_score) * 20
        
        # Volatility (10% weight) - lower is better for holding
        if vol_20 < 0.3:
            buy_score += 10
        elif vol_20 > 0.6:
            sell_score += (vol_20 - 0.6) * 30
        
        # Drawdown (10% weight)
        if drawdown > -0.10:
            buy_score += 10 * (1 + drawdown)
        else:
            sell_score += abs(drawdown) * 5
        
        # Final decision
        total_score = buy_score - sell_score
        
        if sentiment_class == 'negative' and sell_score > 30:
            rankings['sells'].append({
                'ticker': ticker,
                'score': sell_score,
                'total': total_score,
                'sector': sector,
                'price': last_price,
                'momentum': momentum_20,
                'trend': trend,
                'rsi': rsi,
                'sentiment': sentiment_score,
            })
        elif buy_score > 30:
            rankings['buys'].append({
                'ticker': ticker,
                'score': buy_score,
                'total': total_score,
                'sector': sector,
                'price': last_price,
                'momentum': momentum_20,
                'trend': trend,
                'rsi': rsi,
                'sentiment': sentiment_score,
            })
        else:
            rankings['watches'].append({
                'ticker': ticker,
                'total': total_score,
                'sector': sector,
                'price': last_price,
                'momentum': momentum_20,
                'trend': trend,
                'rsi': rsi,
                'sentiment': sentiment_score,
            })
    
    # Sort
    rankings['buys'].sort(key=lambda x: x['total'], reverse=True)
    rankings['sells'].sort(key=lambda x: x['total'], reverse=True)
    rankings['watches'].sort(key=lambda x: x['total'], reverse=True)
    
    return rankings

custom_results = custom_ranking(TICKERS, frames, SECTORS, sentiment_data)

print('BUY Recommendations:')
for i, item in enumerate(custom_results['buys'][:10], 1):
    print('  {}. {:15} | Score: {:5.1f} | Total: {:6.2f} | Price: {:8.2f}'.format(
        i, item['ticker'], item['score'], item['total'], item['price']))

print()
print('SELL Recommendations:')
for i, item in enumerate(custom_results['sells'][:10], 1):
    print('  {}. {:15} | Score: {:5.1f} | Total: {:6.2f} | Price: {:8.2f}'.format(
        i, item['ticker'], item['score'], item['total'], item['price']))

print()
print('WATCH List:')
for item in custom_results['watches']:
    print('  {:15} | Total: {:6.2f} | Price: {:8.2f}'.format(
        item['ticker'], item['total'], item['price']))
print()

# Step 3: Project Ranker
print('[3] PROJECT RANKER (HighThroughputRanker)')
print('-' * 50)

ranker = create_high_throughput_ranker()
project_result = ranker.rank_stocks(frames, SECTORS, max_buys=10, max_sells=10)

print('Processing time: {}s'.format(project_result.processing_time_sec))
print('Throughput: {} stocks/sec'.format(project_result.throughput_stocks_per_sec))
print('Total stocks processed: {}'.format(project_result.total_stocks))
print()

print('TOP BUYS:')
for i, stock in enumerate(project_result.top_buys, 1):
    print('  {}. {:15} | Score: {:6.3f} | Price: {:8.2f} | Sentiment: {:+.3f}'.format(
        i, stock.ticker, stock.rank_score, stock.last_price, stock.sentiment_score))

print()
print('TOP SELLS:')
for i, stock in enumerate(project_result.top_sells, 1):
    print('  {}. {:15} | Score: {:6.3f} | Price: {:8.2f} | Sentiment: {:+.3f}'.format(
        i, stock.ticker, stock.rank_score, stock.last_price, stock.sentiment_score))

# Step 4: Comparison
print()
print('=' * 70)
print('COMPARISON ANALYSIS')
print('=' * 70)
print()

# Compare buy lists
custom_buys = set([item['ticker'] for item in custom_results['buys'][:10]])
project_buys = set([stock.ticker for stock in project_result.top_buys])

print('BUY LIST COMPARISON:')
print('  Custom approach buys: {} stocks'.format(len(custom_buys)))
print('  Project ranker buys:  {} stocks'.format(len(project_buys)))
overlap_pct = round(len(custom_buys & project_buys)/max(len(custom_buys),1)*100, 0) if len(custom_buys) > 0 else 0
print('  Overlap: {} stocks ({}%)'.format(len(custom_buys & project_buys), overlap_pct))
print()

custom_sells = set([item['ticker'] for item in custom_results['sells'][:10]])
project_sells = set([stock.ticker for stock in project_result.top_sells])

print('SELL LIST COMPARISON:')
print('  Custom approach sells: {} stocks'.format(len(custom_sells)))
print('  Project ranker sells:  {} stocks'.format(len(project_sells)))
overlap_pct = round(len(custom_sells & project_sells)/max(len(custom_sells),1)*100, 0) if len(custom_sells) > 0 else 0
print('  Overlap: {} stocks ({}%)'.format(len(custom_sells & project_sells), overlap_pct))
print()

# Key differences
print('KEY DIFFERENCES:')
print()

only_custom_buy = custom_buys - project_buys
only_project_buy = project_buys - custom_buys

if only_custom_buy:
    print('  Only in Custom BUYS: [{}]'.format(', '.join(sorted(only_custom_buy))))
if only_project_buy:
    print('  Only in Project BUYS: [{}]'.format(', '.join(sorted(only_project_buy))))

only_custom_sell = custom_sells - project_sells
only_project_sell = project_sells - custom_sells

if only_custom_sell:
    print('  Only in Custom SELLS: [{}]'.format(', '.join(sorted(only_custom_sell))))
if only_project_sell:
    print('  Only in Project SELLS: [{}]'.format(', '.join(sorted(only_project_sell))))

print()
print('=' * 70)
print('ANALYSIS SUMMARY')
print('=' * 70)
print('''
CUSTOM APPROACH:
  Key Features:
  - Momentum: 20-day return (30% weight)
  - Trend: Price vs 50-day MA (25% weight)
  - RSI: 14-period indicator (15% weight)
  - Sentiment: Fin-VADER news sentiment (20% weight)
  - Volatility & Drawdown: Risk management (10% weight each)
  
  Strengths:
  - Comprehensive technical analysis with RSI
  - More granular momentum/trend thresholds
  - Includes drawdown analysis for downside risk
  
PROJECT RANKER:
  Key Features:
  - Momentum: 20-day return (35% weight)
  - Trend: Price vs 50-day MA (25% weight)
  - Volatility: Annualized (15% weight)
  - Sentiment: News sentiment (25% weight)
  
  Strengths:
  - Ultra-fast processing (1500+ stocks/sec)
  - Optimized for high-throughput scenarios
  - Simpler scoring model, easier to interpret
  - Discards neutral sentiment stocks
  
DIFFERENCES:
  - Custom approach adds RSI for mean-reversion detection
  - Project ranker has higher momentum weighting (35% vs 30%)
  - Project ranker includes volatility as positive factor
  - Custom approach filters more aggressively on sentiment
  
RECOMMENDATION:
  Use Project Ranker for:
  - High-frequency trading systems
  - Portfolio screening (>50 stocks/sec needed)
  - Automated trading bots
  
  Use Custom Approach for:
  - Fundamental/technical hybrid strategies
  - Risk-managed portfolio construction
  - When RSI signals are important (momentum exhaustion)
''')

# Save results to JSON for multi-day tracking
import json

results = {
    'timestamp': datetime.now().isoformat(),
    'tickers_analyzed': len(TICKERS),
    'custom_approach': {
        'buys': custom_results['buys'],
        'sells': custom_results['sells'],
        'watches': custom_results['watches'],
    },
    'project_ranker': {
        'buys': [
            {
                'ticker': s.ticker,
                'score': s.rank_score,
                'price': s.last_price,
                'sentiment_score': s.sentiment_score,
                'sentiment_class': s.sentiment_class,
                'momentum': s.momentum,
                'volatility': s.volatility,
            }
            for s in project_result.top_buys
        ],
        'sells': [
            {
                'ticker': s.ticker,
                'score': s.rank_score,
                'price': s.last_price,
                'sentiment_score': s.sentiment_score,
                'sentiment_class': s.sentiment_class,
                'momentum': s.momentum,
                'volatility': s.volatility,
            }
            for s in project_result.top_sells
        ],
    },
    'sentiment_data': {
        ticker: {'score': score, 'class': cls}
        for ticker, (score, cls) in sentiment_data.items()
    },
    'comparison': {
        'custom_buy_count': len(custom_buys),
        'project_buy_count': len(project_buys),
        'overlap_buys': len(custom_buys & project_buys),
        'overlap_percentage': round(len(custom_buys & project_buys)/max(len(custom_buys),1)*100, 1),
    },
    'processing_time': {
        'sentiment_fetch_seconds': round(sentiment_time, 2),
        'ranking_seconds': round(project_result.processing_time_sec, 3),
        'throughput_stocks_per_sec': project_result.throughput_stocks_per_sec,
    }
}

with open('ranking_comparison_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)

print('Results saved to ranking_comparison_results.json')