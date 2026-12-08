import sys
sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')

import pandas as pd
import numpy as np
from datetime import datetime
from unittest.mock import MagicMock, patch

# Import the bot
from auto_bot import AutonomousBot
from utils.market_regime import IndianMarketRegime

print("Starting test signal generation...")

# Create bot with minimal mocking
with patch.object(AutonomousBot, '__init__', lambda s, *a, **k: None):
    bot = AutonomousBot.__new__(AutonomousBot)
    
    # Set essential attributes
    bot.mode = 'paper'
    bot.paper_mgr = MagicMock()
    bot.risk_mgr = MagicMock()
    bot.regime_detector = IndianMarketRegime()
    
    # Mock regime detector methods
    bot.regime_detector.get_regime = MagicMock(return_value="BULL_TREND")
    bot.regime_detector.get_risk_multiplier = MagicMock(return_value=1.0)
    
    # Mock strategies
    def mock_analyze(*args, **kwargs):
        return {'signal': 'BUY', 'confidence': 0.75, 'reason': 'Test signal', 'factors': {}, 'sentiment': 0.2}
    
    bot.bulls_ai = MagicMock()
    bot.bulls_ai.analyze = mock_analyze
    bot.momentum_breakout = MagicMock()
    bot.momentum_breakout.analyze_ticker = mock_analyze
    bot.indian_momentum_algo = MagicMock()
    bot.indian_momentum_algo.analyze = mock_analyze
    bot.mean_reversion = MagicMock()
    bot.mean_reversion.analyze = MagicMock(return_value={'signal': 'HOLD', 'confidence': 0.3, 'reason': 'Hold test'})
    bot.sector_rotation_algo = MagicMock()
    bot.sector_rotation_algo.analyze = MagicMock(return_value={'signal': 'BUY', 'confidence': 0.7, 'reason': 'Sector test'})
    
    # Mock news aggregator
    bot.news_aggregator = MagicMock()
    bot.news_aggregator.fetch_news.return_value = []
    bot.news_aggregator.get_aggregate_sentiment_from_news.return_value = {'aggregate_sentiment': 0.2}
    
    # Mock sentiment_db
    bot.sentiment_db = MagicMock()
    bot.sentiment_db.get_all_active_signals.return_value = []
    
    # Mock _fetch_data
    dates = pd.date_range('2023-01-01', periods=252, freq='D')
    mock_df = pd.DataFrame({
        'Close': 3000 + np.cumsum(np.random.randn(252) * 50),
        'High': 3050 + np.cumsum(np.random.randn(252) * 50),
        'Low': 2950 + np.cumsum(np.random.randn(252) * 50),
        'Volume': np.random.randint(1000000, 5000000, 252)
    }, index=dates)
    bot._fetch_data = MagicMock(return_value=mock_df)
    
    # Set other required attributes
    bot.last_full_rotation = datetime.now()
    bot.sector_queue = ["IT"]
    bot.signal_buffer_path = MagicMock()
    bot.global_signal_buffer = []
    bot._save_signal_buffer = MagicMock()
    bot._save_scan_results = MagicMock()
    bot.is_market_open = MagicMock(return_value=True)
    bot.sector_rotation = MagicMock()
    bot.sector_rotation.SECTOR_TICKERS = {"IT": ["TCS.NS", "INFY.NS"]}
    
    # Initialize regime weights with all configurations
    bot.regime_strategy_weights = {
        'BULL_TREND': {'primary': 'bulls_ai', 'secondary': 'momentum_breakout', 'weights': {'bulls_ai': 0.6, 'momentum_breakout': 0.4}, 'position_size_mult': 1.0},
        'BULL_VOLATILE': {'primary': 'bulls_ai', 'secondary': 'momentum_breakout', 'weights': {'bulls_ai': 0.5, 'momentum_breakout': 0.5}, 'position_size_mult': 0.8},
        'BEAR_TREND': {'primary': 'indian_momentum', 'secondary': 'mean_reversion', 'weights': {'indian_momentum': 0.7, 'mean_reversion': 0.3}, 'position_size_mult': 0.5},
        'BEAR_VOLATILE': {'primary': 'indian_momentum', 'secondary': 'sector_rotation', 'weights': {'indian_momentum': 0.6, 'sector_rotation': 0.4}, 'position_size_mult': 0.4},
        'SIDEWAYS_LOW_VOL': {'primary': 'mean_reversion', 'secondary': 'sector_rotation', 'weights': {'mean_reversion': 0.6, 'sector_rotation': 0.4}, 'position_size_mult': 0.7},
        'SIDEWAYS_HIGH_VOL': {'primary': 'sector_rotation', 'secondary': 'mean_reversion', 'weights': {'sector_rotation': 0.7, 'mean_reversion': 0.3}, 'position_size_mult': 0.6},
        'CRISIS': {'primary': 'sector_rotation', 'secondary': None, 'weights': {'sector_rotation': 1.0}, 'position_size_mult': 0.3}
    }
    
    # Initialize sentiment thresholds
    bot._POSITIVE_THRESHOLD = 0.15
    bot._NEGATIVE_THRESHOLD = -0.15
    
    # Run scan
    print("Running continuous scan...")
    result = bot.run_continuous_scan()
    print("Scan completed")
    print("\nSignal buffer contents:")
    for s in bot.global_signal_buffer:
        print(f"  Ticker: {s['ticker']}")
        print(f"    Signal: {s['signal']}")
        print(f"    Confidence: {s['confidence']:.3f}")
        print(f"    Reason: {s['reason']}")
        print(f"    Sentiment: {s['sentiment']}")
        print(f"    Momentum: {s.get('momentum', 'N/A')}")
        print("")

print("Test completed!")
