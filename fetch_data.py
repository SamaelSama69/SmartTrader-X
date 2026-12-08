import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

tickers = [
    'TCS.NS', 'RELIANCE.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS',
    'SBIN.NS', 'ITC.NS', 'HINDUNILVR.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS',
    'LT.NS', 'ASIANPAINT.NS', 'MARUTI.NS', 'SUNPHARMA.NS', 'TATASTEEL.NS',
    'WIPRO.NS', 'AXISBANK.NS', 'BAJFINANCE.NS', 'NESTLEIND.NS', 'ULTRACEMCO.NS'
]

end = datetime.now()
start = end - timedelta(days=14)

frames = {}
for t in tickers:
    try:
        hist = yf.Ticker(t).history(start=start, end=end, auto_adjust=True)
        if len(hist) >= 5:
            frames[t] = hist
            change = (hist['Close'].iloc[-1] / hist['Close'].iloc[0] - 1) * 100
            print(f'{t}: {len(hist)} bars, Close: {hist["Close"].iloc[-1]:.2f}, Change: {change:.2f}%')
    except Exception as e:
        print(f'{t}: ERROR - {e}')

print(f'Total tickers: {len(frames)}')