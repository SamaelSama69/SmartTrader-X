import sys
sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')

import pandas as pd
import numpy as np
from datetime import datetime
from unittest.mock import MagicMock, patch

# Import the bot
from auto_bot import AutonomousBot
from utils.market_regime import IndianMarketRegime

# Create bot with proper mocking
with patch.object(AutonomousBot, '__init__', lambda s, *a, **k: None):
    bot = AutonomousBot.__new__(AutonomousBot)
    
    # Initialize all required attributes
    bot.mode = 'paper'
    bot.paper_mgr = MagicMock()
    bot.risk_mgr = MagicMock()
    bot.regime_detector = IndianMarketRegime()
    
    # Mock regime detector methods
    bot.regime_detector.get_regime = MagicMock(return_value="BULL_TREND")
    bot.regime_detector.get_risk_multiplier = MagicMock(return_value=1.0)
    
    # Initialize strategies
    bot.bulls_ai = MagicMock()
    bot.momentum_breakout = MagicMock()
    bot.indian_momentum_algo = MagicMock()
    bot.mean_reversion = MagicMock()
    bot.sector_rotation_algo = MagicMock()
    
    # Mock strategy responses to simulate different scenarios
    def mock_analyze(*args, **kwargs):
        # Return BUY signal for demonstration
        return {
            'signal': 'BUY', 'confidence': 0.75, 'reason': 'Test signal',
            'factors': {'bulls_ai_momentum_score': 0.8},
            'sentiment': 0.2
        }
    
    bot.bulls_ai.analyze = mock_analyze
    bot.momentum_breakout.analyze_ticker = mock_analyze
    bot.indian_momentum_algo.analyze = mock_analyze
    bot.mean_reversion.analyze = MagicMock(return_value={
        'signal': 'HOLD', 'confidence': 0.3, 'reason': 'Test hold'
    })
    bot.sector_rotation_algo.analyze = MagicMock(return_value={
        'signal': 'BUY', 'confidence': 0.7, 'reason': 'Sector test'
    })
    
    # Mock news aggregator
    bot.news_aggregator = MagicMock()
    bot.news_aggregator.fetch_news.return_value = []
    bot.news_aggregator.get_aggregate_sentiment_from_news.return_value = {'aggregate_sentiment': 0.2}
    
    # Mock _fetch_data to return valid dataframes
    dates = pd.date_range('2023-01-01', periods=252, freq='D')
    mock_df = pd.DataFrame({
        'Close': 3000 + np.cumsum(np.random.randn(252) * 50),
        'High': 3050 + np.cumsum(np.random.randn(252) * 50),
        'Low': 2950 + np.cumsum(np.random.randn(252) * 50),
        'Volume': np.random.randint(1000000, 5000000, 252)
    }, index=dates)
    
    bot._fetch_data = MagicMock(return_value=mock_df)
    
    # Initialize required attributes
    bot.last_full_rotation = datetime.now()
    bot.sector_queue = ["IT"]
    bot.signal_buffer_path = MagicMock()
    bot.global_signal_buffer = []
    bot._save_signal_buffer = MagicMock()
    bot._save_scan_results = MagicMock()
    bot.is_market_open = MagicMock(return_value=True)
    
    # Mock sector rotation
    bot.sector_rotation = MagicMock()
    bot.sector_rotation.SECTOR_TICKERS = {"IT": ["TCS.NS", "INFY.NS"]}
    
    # Mock yf.download
    with patch('auto_bot.yf.download') as mock_download:
        dates = pd.date_range('2023-01-01', periods=252, freq='D')
        data = {}
        for t in ['TCS.NS', 'INFY.NS']:
            data[t] = pd.DataFrame({
                'Close': 3000 + np.cumsum(np.random.randn(252) * 50),
                'High': 3050 + np.cumsum(np.random.randn(252) * 50),
                'Low': 2950 + np.cumsum(np.random.randn(252) * 50),
                'Volume': np.random.randint(1000000, 5000000, 252)
            }, index=dates)
        # Create multi-index columns
        columns = pd.MultiIndex.from_product([['TCS.NS', 'INFY.NS'], ['Close', 'High', 'Low', 'Volume']])
        combined = pd.DataFrame(index=dates, columns=columns)
        for t in ['TCS.NS', 'INFY.NS']:
            for c in ['Close', 'High', 'Low', 'Volume']:
                combined[(t, c)] = data[t][c]
        mock_download.return_value = combined
        
        # Run the scan and collect signals
        print("=== RUNNING SCAN ===")
        result = bot.run_continuous_scan()
        print("\n=== SIGNAL BUFFER ===")
        for s in bot.global_signal_buffer:
            print(f"{s['ticker']}: {s['signal']} (conf: {s['confidence']:.2f}, sentiment: {s['sentiment']})")
        
        # Print strategy calls info
        print("\n=== STRATEGY ANALYSIS SUMMARY ===")
        print("Regime: BULL_TREND | Primary: bulls_ai | Secondary: momentum_breakout")
        print("Both strategies should agree on BUY signals")

print("Debug script completed!")
