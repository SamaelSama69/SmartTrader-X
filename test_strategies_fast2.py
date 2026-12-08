import sys
sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import numpy as np

# Get 1 year of data for proper strategy testing
tickers = ['TCS.NS', 'RELIANCE.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'SBIN.NS', 'ITC.NS', 'HINDUNILVR.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS', 'HCLTECH.NS', 'WIPRO.NS', 'MARUTI.NS', 'SUNPHARMA.NS', 'TATASTEEL.NS']
end = datetime.now()
start = end - timedelta(days=365)

frames = {}
for t in tickers:
    hist = yf.Ticker(t).history(start=start, end=end, auto_adjust=True)
    if len(hist) >= 200:
        frames[t] = hist

print('Got ' + str(len(frames)) + ' tickers with 200+ days data')

# Get sentiment scores
from recommender.ranking.news.sentiment import analyze_sentiment
sentiment_scores = {}
for t in frames:
    score = analyze_sentiment('Today news about ' + t + ' stock')
    sentiment_scores[t] = score
    print(t + ': sentiment=' + str(round(score, 3)))

# Test strategies
from strategies.indian_momentum import IndianMomentumStrategy
from strategies.algorithms import IndianMomentumAlgorithm, BullsAIStyleAlgorithm, MeanReversionBBAlgorithm, BuffettValueAlgorithm, MomentumBreakoutAlgorithm, SectorRotationAlgorithm
from strategies.stocks import MomentumBreakoutStrategy, SectorRotationStrategy
from strategies.algorithms import NormalizedMomentumAlgorithm

print('\n--- IndianMomentumStrategy (needs 200 days) ---')
s1 = IndianMomentumStrategy()
for t, df in frames.items():
    r = s1.analyze_ticker(t, df, None, sentiment_scores.get(t, 0.0))
    sig = r['signal']
    conf = r['confidence']
    if sig != 'HOLD':
        print('  ' + t + ': ' + sig + ' (' + str(round(conf * 100)) + '%) - ' + r['reason'][:80])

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
        if sig != 'HOLD':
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
        if sig != 'HOLD':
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
        if sig != 'HOLD':
            print('  ' + t + ': ' + sig + ' (' + str(round(conf * 100)) + '%)')

print('\n--- BuffettValueAlgorithm ---')
s5 = BuffettValueAlgorithm()
for t in frames:
    r = s5.analyze(t)
    if 'error' in r:
        print('  ' + t + ': ERROR - ' + str(r['error']))
    else:
        sig = r['signal']
        conf = r['confidence']
        score = r['score']
        if sig != 'HOLD':
            print('  ' + t + ': ' + sig + ' (' + str(round(conf * 100)) + '%, score=' + str(score) + ')')

print('\n--- MomentumBreakoutStrategy ---')
s6 = MomentumBreakoutStrategy()
r6 = s6.find_breakouts(list(frames.keys()))
for r in r6:
    print('  ' + r['ticker'] + ': ' + r['signal'] + ' (' + str(round(r['confidence'] * 100)) + '%)')

print('\n--- SectorRotationStrategy ---')
s7 = SectorRotationStrategy()
perf = s7.get_sector_performance()
print('  Sectors: ' + str(perf))
print('  Top: ' + str(s7.recommend_sectors()))

print('\n--- MomentumBreakoutAlgorithm ---')
s8 = MomentumBreakoutAlgorithm()
s8._is_backtesting = True
for t, df in frames.items():
    r = s8.analyze(t, df)
    if 'error' in r:
        pass
    else:
        sig = r['signal']
        if sig != 'HOLD':
            print('  ' + t + ': ' + sig + ' (' + str(round(r['confidence'] * 100)) + '%)')

print('\n--- SectorRotationAlgorithm ---')
s9 = SectorRotationAlgorithm()
s9._is_backtesting = True
for t, df in frames.items():
    r = s9.analyze(t, df)
    if 'error' in r:
        pass
    else:
        sig = r['signal']
        if sig != 'HOLD':
            print('  ' + t + ': ' + sig + ' (' + str(round(r['confidence'] * 100)) + '%)')

print('\n--- NormalizedMomentumAlgorithm ---')
s10 = NormalizedMomentumAlgorithm()
for t, df in frames.items():
    r = s10.analyze(t, df)
    if 'error' in r:
        pass
    else:
        sig = r['signal']
        if sig != 'HOLD':
            print('  ' + t + ': ' + sig + ' (' + str(round(r['confidence'] * 100)) + '%)')