import sys
sys.path.insert(0, 'Z:\\Sham_5\\SmartTrader-X')
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

tickers = ['TCS.NS', 'RELIANCE.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'SBIN.NS', 'ITC.NS', 'HINDUNILVR.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS', 'HCLTECH.NS', 'WIPRO.NS', 'MARUTI.NS', 'SUNPHARMA.NS', 'TATASTEEL.NS']
end = datetime.now()
start = end - timedelta(days=14)

frames = {}
for t in tickers:
    hist = yf.Ticker(t).history(start=start, end=end, auto_adjust=True)
    if len(hist) >= 5:
        frames[t] = hist

# Get sentiment scores
from recommender.ranking.news.sentiment import analyze_sentiment
sentiment_scores = {}
for t in frames:
    score = analyze_sentiment('Today news about ' + t + ' stock')
    sentiment_scores[t] = score

# Test strategies
from strategies.indian_momentum import IndianMomentumStrategy
from strategies.algorithms import IndianMomentumAlgorithm, BullsAIStyleAlgorithm, MeanReversionBBAlgorithm, BuffettValueAlgorithm
from strategies.stocks import MomentumBreakoutStrategy, SectorRotationStrategy

print('\n--- IndianMomentumStrategy ---')
s1 = IndianMomentumStrategy()
for t, df in frames.items():
    r = s1.analyze_ticker(t, df, None, sentiment_scores.get(t, 0.0))
    sig = r['signal']
    conf = r['confidence']
    print('  ' + t + ': ' + sig + ' (' + str(round(conf * 100)) + '%)')

print('\n--- IndianMomentumAlgorithm ---')
s2 = IndianMomentumAlgorithm()
s2._is_backtesting = True
for t, df in frames.items():
    r = s2.analyze(t, df, sentiment_scores.get(t, 0.0), 0.0)
    if 'error' in r:
        print('  ' + t + ': ERROR - ' + str(r['error']))
    else:
        sig = r['signal']
        conf = r['confidence']
        score = r['score']
        print('  ' + t + ': ' + sig + ' (' + str(round(conf * 100)) + '%, score=' + str(score) + ')')

print('\n--- BullsAIStyleAlgorithm ---')
s3 = BullsAIStyleAlgorithm()
for t, df in frames.items():
    r = s3.analyze(t, df)
    if 'error' in r:
        print('  ' + t + ': ERROR - ' + str(r['error']))
    else:
        sig = r['signal']
        conf = r['confidence']
        score = r['score']
        print('  ' + t + ': ' + sig + ' (' + str(round(conf * 100)) + '%, score=' + str(score) + ')')

print('\n--- MeanReversionBBAlgorithm ---')
s4 = MeanReversionBBAlgorithm()
for t, df in frames.items():
    r = s4.analyze(t, df)
    if 'error' in r:
        print('  ' + t + ': ERROR - ' + str(r['error']))
    else:
        sig = r['signal']
        conf = r['confidence']
        print('  ' + t + ': ' + sig + ' (' + str(round(conf * 100)) + '%)')

print('\n--- MomentumBreakoutStrategy ---')
s5 = MomentumBreakoutStrategy()
r5 = s5.find_breakouts(list(frames.keys()))
for r in r5:
    print('  ' + r['ticker'] + ': ' + r['signal'] + ' (' + str(round(r['confidence'] * 100)) + '%)')

print('\n--- SectorRotationStrategy ---')
s6 = SectorRotationStrategy()
perf = s6.get_sector_performance()
print('  Sectors: ' + str(perf))
print('  Top: ' + str(s6.recommend_sectors()))