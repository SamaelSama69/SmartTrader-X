import sys
sys.path.insert(0, 'Z:\\Sham_5\\SmartTrader-X')

import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from datetime import datetime

# Import the bot
from auto_bot import AutonomousBot

# Create bot with mocked __init__ to avoid API calls
with patch.object(AutonomousBot, '__init__', lambda s, *a, **k: None):
    bot = AutonomousBot.__new__(AutonomousBot)
    
    # Initialize all required attributes
    bot.mode = 'paper'
    bot.paper_mgr = MagicMock()
    bot.risk_mgr = MagicMock()
    bot.notifier = MagicMock()
    bot.shoonya = None
    bot.momentum_strategy = MagicMock()
    bot.sector_rotation = MagicMock()
    bot.momentum_breakout = MagicMock()
    bot.bulls_ai = MagicMock()
    bot.indian_momentum_algo = MagicMock()
    bot.mean_reversion = MagicMock()
    bot.sector_rotation_algo = MagicMock()
    bot.news_aggregator = MagicMock()
    bot.sentiment_db = MagicMock()
    bot.compliance = MagicMock()
    bot.gatekeeper = MagicMock()
    bot.prediction_memory = MagicMock()
    bot.perf_tracker = MagicMock()
    bot.regime_detector = MagicMock()
    bot.regime_detector.get_regime.return_value = "BULL_TREND"
    bot.regime_detector.get_risk_multiplier.return_value = 1.0
    bot.algo_id = "TEST_ALGO"
    
    # Mock sector rotation
    bot.sector_rotation.SECTOR_TICKERS = {"IT": ["TCS.NS", "INFY.NS"]}
    bot.sector_rotation.get_sector_performance.return_value = {"IT": 5.0, "Banking": 3.0}
    
    # Mock strategies to return BUY signals
    bot.bulls_ai.analyze.return_value = {
        'signal': 'BUY', 'confidence': 0.75, 'reason': 'Strong uptrend',
        'factors': {}, 'current_price': 3500.0, 'stop_loss': 3400.0, 'price_target': 3800.0
    }
    bot.momentum_breakout.analyze_ticker.return_value = {
        'signal': 'BUY', 'confidence': 0.70, 'reason': '52W breakout',
        'entry_price': 3500.0, 'stop_loss': 3400.0, 'target': 3800.0
    }
    bot.indian_momentum_algo.analyze.return_value = {
        'signal': 'BUY', 'confidence': 0.65, 'reason': 'VWAP breakout',
        'score': 5, 'current_price': 3500.0, 'stop_loss': 3400.0, 'price_target': 3800.0
    }
    bot.mean_reversion.analyze.return_value = {
        'signal': 'HOLD', 'confidence': 0.3, 'reason': 'Not oversold',
        'metrics': {}
    }
    bot.sector_rotation_algo.analyze.return_value = {
        'signal': 'BUY', 'confidence': 0.70, 'reason': 'Sector in top 2',
    }
    
    # Mock risk manager
    bot.risk_mgr.check_trade.return_value = {'allowed': True, 'adjusted_shares': 10}
    bot.risk_mgr.size_position_kelly.return_value = 10
    bot.risk_mgr.size_position_dynamic.return_value = 10
    
    # Mock compliance
    bot.compliance.validate_order.return_value = (True, "Valid")
    
    # Mock paper trade manager
    bot.paper_mgr.get_open_positions.return_value = []
    bot.paper_mgr.open_trade.return_value = "trade_123"
    
    # Mock news aggregator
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
    
    # Mock yf.download
    with patch('auto_bot.yf.download') as mock_download:
        # Return multi-index dataframe for 2 stocks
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
        
        # Run the scan
        print("Running continuous scan...")
        bot.run_continuous_scan()
        print("Scan completed!")
        
        # Check if trades were opened
        print(f"Open trade calls: {bot.paper_mgr.open_trade.call_count}")
        if bot.paper_mgr.open_trade.call_count > 0:
            for call in bot.paper_mgr.open_trade.call_args_list:
                print(f"  Opened: {call}")
        
        # Check signal buffer
        print(f"Global signal buffer size: {len(bot.global_signal_buffer)}")
        for s in bot.global_signal_buffer:
            print(f"  {s['ticker']}: {s['signal']} ({s['confidence']:.2f})")

print("Test completed successfully!")