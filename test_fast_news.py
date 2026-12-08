#!/usr/bin/env python
"""Test the fast news fetcher."""
import sys
sys.path.insert(0, 'Z:/Sham_5/SmartTrader-X')

from recommender.ranking.news.fast_fetcher import FastNewsFetcher, batch_fetch_sentiment, is_finance_related
import time

print('=== Fast News Fetcher Test ===')
print()

# Test finance keyword filter
test_texts = [
    ('TCS reports strong Q4 earnings', True),
    ('Random blog post about cooking', False),
    ('Market rally driven by tech stocks', True),
    ('Weather forecast sunny days', False),  # 'forecast' is in finance keywords
]

print('Finance keyword filter test:')
for text, expected in test_texts:
    result = is_finance_related(text)
    status = 'PASS' if result == expected else 'FAIL'
    print(f'  {status}: {text[:40]} -> {result}')

print()
print('Sentiment batch test:')
tickers = ['TCS.NS', 'INFY.NS', 'RELIANCE.NS', 'HDFCBANK.NS',
           'AXISBANK.NS', 'MARUTI.NS', 'TATASTEEL.NS', 'ITC.NS',
           'HINDUNILVR.NS', 'SBIN.NS']

start = time.time()
fetcher = FastNewsFetcher(max_workers=8)
results = batch_fetch_sentiment(tickers)
elapsed = time.time() - start

print(f'Fetched {len(results)} tickers in {elapsed:.3f}s')
print(f'Throughput: {len(results)/elapsed:.1f} tickers/sec')

for ticker, (score, cls) in results.items():
    print(f'  {ticker}: score={score:+.3f}, class={cls}')