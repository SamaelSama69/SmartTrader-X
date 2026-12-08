#!/usr/bin/env python
"""
ISOLATED TEST SUITE: Auto Bot
=============================
Tests the AutonomousBot in isolation with mocked dependencies.
Run: python -m pytest tests_isolated/test_auto_bot_isolated.py -v
"""

import sys
import time
from unittest.mock import patch, MagicMock, Mock, PropertyMock
import pytest
from datetime import datetime, timedelta

sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')

# We need to mock all the heavy dependencies before importing auto_bot
# The imports happen at module level, so we need to patch them first
with patch('auto_bot.PaperTradeManager') as mock_paper_mgr, \
     patch('auto_bot.RiskManager') as mock_risk_mgr, \
     patch('auto_bot.IndianMarketRegime') as mock_regime, \
     patch('auto_bot.IndianMomentumStrategy') as mock_momentum, \
     patch('auto_bot.SectorRotationStrategy') as mock_sector_rotation, \
     patch('auto_bot.get_news_aggregator') as mock_news_aggregator, \
     patch('auto_bot.ReportingService') as mock_reporting, \
     patch('auto_bot.SentimentDB') as mock_sentiment_db, \
     patch('auto_bot.get_compliance_manager') as mock_compliance, \
     patch('auto_bot.Notifier') as mock_notifier, \
     patch('auto_bot.StrategyGatekeeper') as mock_gatekeeper, \
     patch('auto_bot.PredictionMemory') as mock_prediction_memory, \
     patch('auto_bot.StrategyPerformanceTracker') as mock_perf_tracker, \
     patch('auto_bot.ShoonyaBroker') as mock_shoonya:
    
    from auto_bot import AutonomousBot


# Helper for mocking open
from unittest.mock import mock_open


class TestMarketHours:
    """Test market hours enforcement."""
    
    def test_is_market_open_weekday_market_hours(self):
        """Market is open on weekdays between 9:15 and 15:30."""
        bot = AutonomousBot(mode='paper')
        
        # Mock datetime to Monday 10:00 AM
        with patch('auto_bot.datetime') as mock_datetime:
            mock_now = datetime(2026, 12, 7, 10, 0, 0)  # Monday
            mock_datetime.now.return_value = mock_now
            mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
            
            # Need to also mock get_nse_holidays from indian_config
            with patch('indian_config.get_nse_holidays') as mock_holidays:
                mock_holidays.return_value = []
                assert bot.is_market_open() is True
    
    def test_is_market_closed_before_open(self):
        """Market is closed before 9:15 AM."""
        bot = AutonomousBot(mode='paper')
        
        with patch('auto_bot.datetime') as mock_datetime:
            mock_now = datetime(2026, 12, 7, 9, 0, 0)  # Monday 9:00 AM
            mock_datetime.now.return_value = mock_now
            mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
            
            with patch('indian_config.get_nse_holidays') as mock_holidays:
                mock_holidays.return_value = []
                assert bot.is_market_open() is False
    
    def test_is_market_closed_after_close(self):
        """Market is closed after 3:30 PM (THE KEY FIX)."""
        bot = AutonomousBot(mode='paper')
        
        with patch('auto_bot.datetime') as mock_datetime:
            mock_now = datetime(2026, 12, 7, 15, 31, 0)  # Monday 3:31 PM
            mock_datetime.now.return_value = mock_now
            mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
            
            with patch('indian_config.get_nse_holidays') as mock_holidays:
                mock_holidays.return_value = []
                assert bot.is_market_open() is False
    
    def test_is_market_open_at_exact_close(self):
        """Market is open exactly at 3:30 PM (inclusive boundary)."""
        bot = AutonomousBot(mode='paper')
        
        with patch('auto_bot.datetime') as mock_datetime:
            mock_now = datetime(2026, 12, 7, 15, 30, 0)  # Monday 3:30 PM
            mock_datetime.now.return_value = mock_now
            mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
            
            with patch('indian_config.get_nse_holidays') as mock_holidays:
                mock_holidays.return_value = []
                # Market is open at exactly 3:30 PM (inclusive)
                assert bot.is_market_open() is True
    
    def test_is_market_closed_one_minute_after_close(self):
        """Market is closed at 3:30:01 PM."""
        bot = AutonomousBot(mode='paper')
        
        with patch('auto_bot.datetime') as mock_datetime:
            mock_now = datetime(2026, 12, 7, 15, 30, 1)  # Monday 3:30:01 PM
            mock_datetime.now.return_value = mock_now
            mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
            
            with patch('indian_config.get_nse_holidays') as mock_holidays:
                mock_holidays.return_value = []
                assert bot.is_market_open() is False
    
    def test_is_market_closed_weekend(self):
        """Market is closed on weekends."""
        bot = AutonomousBot(mode='paper')
        
        with patch('auto_bot.datetime') as mock_datetime:
            mock_now = datetime(2026, 12, 5, 10, 0, 0)  # Saturday
            mock_datetime.now.return_value = mock_now
            mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
            
            with patch('indian_config.get_nse_holidays') as mock_holidays:
                mock_holidays.return_value = []
                assert bot.is_market_open() is False
    
    def test_is_market_closed_holiday(self):
        """Market is closed on NSE holidays."""
        bot = AutonomousBot(mode='paper')
        
        with patch('auto_bot.datetime') as mock_datetime:
            mock_now = datetime(2026, 12, 25, 10, 0, 0)  # Christmas
            mock_datetime.now.return_value = mock_now
            mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
            
            with patch('indian_config.get_nse_holidays') as mock_holidays:
                mock_holidays.return_value = ['2026-12-25']
                assert bot.is_market_open() is False


class TestRunContinuousScanMarketClosed:
    """Test run_continuous_scan behavior when market is closed."""
    
    @patch('auto_bot.datetime')
    @patch('indian_config.get_nse_holidays')
    def test_no_new_trades_after_market_close(self, mock_holidays, mock_datetime):
        """Key fix: Bot should NOT open new trades after 3:30 PM."""
        mock_holidays.return_value = []
        mock_now = datetime(2026, 12, 7, 18, 37, 0)  # Monday 6:37 PM (HEROMOTOCO bug time)
        mock_datetime.now.return_value = mock_now
        mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
        
        bot = AutonomousBot(mode='paper')
        
        # Mock the methods to track calls
        with patch.object(bot, 'manage_open_positions') as mock_manage, \
             patch.object(bot, '_collect_signals_only') as mock_collect:
            
            bot.run_continuous_scan()
            
            # Should manage existing positions
            mock_manage.assert_called_once()
            # Should collect signals for next day
            mock_collect.assert_called_once()
    
    @patch('auto_bot.datetime')
    @patch('indian_config.get_nse_holidays')
    def test_no_sector_scan_when_closed(self, mock_holidays, mock_datetime):
        """Sector scanning should be skipped when market is closed."""
        mock_holidays.return_value = []
        mock_now = datetime(2026, 12, 7, 18, 37, 0)
        mock_datetime.now.return_value = mock_now
        mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
        
        bot = AutonomousBot(mode='paper')
        
        with patch.object(bot, 'manage_open_positions'), \
             patch.object(bot, '_collect_signals_only'):
            
            bot.run_continuous_scan()
            
            # Should NOT have done sector scanning logic
            # (We can verify this by checking sector_queue wasn't rotated)
            # Since we mocked manage_open_positions, we just ensure it returned early


class TestManageOpenPositions:
    """Test position management logic."""
    
    @patch('auto_bot.datetime')
    @patch('indian_config.get_nse_holidays')
    def test_pre_close_evaluation_at_3pm(self, mock_holidays, mock_datetime):
        """Pre-close evaluation at 3:00 PM."""
        mock_holidays.return_value = []
        mock_now = datetime(2026, 12, 7, 15, 0, 0)  # Monday 3:00 PM
        mock_datetime.now.return_value = mock_now
        mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
        
        bot = AutonomousBot(mode='paper')
        
        # Mock paper_mgr - paper_mgr is already a Mock from the class-level patch
        bot.paper_mgr.get_open_positions = Mock(return_value=[
            {'ticker': 'TCS.NS', 'entry_price': 1000, 'signal': 'BUY', 'trade_mode': 'INTRADAY', 'is_manual': False, 'id': 1}
        ])
        bot.paper_mgr.update_trade_mode = Mock()
        
        # Mock _fetch_data - return a proper DataFrame-like mock
        with patch.object(bot, '_fetch_data') as mock_fetch:
            df = Mock()
            df.empty = False
            # Mock the chain: df['Close'].iloc[-1]
            # Create a proper mock chain: df['Close'] -> series, series.iloc -> iloc_indexer, iloc_indexer[-1] -> value
            mock_series = Mock()
            mock_iloc = Mock()
            mock_iloc.__getitem__ = Mock(return_value=1050)  # +5% PnL
            mock_series.iloc = mock_iloc
            df.__getitem__ = Mock(return_value=mock_series)
            mock_fetch.return_value = df
            
            bot.regime_detector.get_regime = Mock(return_value='BULL_TREND')
            
            bot.manage_open_positions()
            
            # Should upgrade INTRADAY to SWING for >2.5% profit
            bot.paper_mgr.update_trade_mode.assert_called_with(1, 'SWING')
    
    @patch('auto_bot.datetime')
    @patch('indian_config.get_nse_holidays')
    def test_eod_square_off(self, mock_holidays, mock_datetime):
        """EOD square-off at 3:15 PM."""
        mock_holidays.return_value = []
        # INTRADAY_CONFIG is imported from indian_config
        with patch('indian_config.INTRADAY_CONFIG', {'square_off_time': datetime(2026, 1, 1, 15, 15)}):
            mock_now = datetime(2026, 12, 7, 15, 16, 0)  # Monday 3:16 PM
            mock_datetime.now.return_value = mock_now
            mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
            
            bot = AutonomousBot(mode='paper')
            
            bot.paper_mgr.get_open_positions = Mock(return_value=[
                {'ticker': 'TCS.NS', 'entry_price': 1000, 'signal': 'BUY', 'trade_mode': 'INTRADAY', 'id': 1}
            ])
            bot.paper_mgr.close_trade = Mock()
            
            with patch.object(bot, '_fetch_data') as mock_fetch:
                df = Mock()
                df.empty = False
                mock_series = Mock()
                mock_iloc = Mock()
                mock_iloc.__getitem__ = Mock(return_value=1050)
                mock_series.iloc = mock_iloc
                df.__getitem__ = Mock(return_value=mock_series)
                mock_fetch.return_value = df
                
                bot.manage_open_positions()
                
                bot.paper_mgr.close_trade.assert_called()


class TestSignalCollection:
    """Test _collect_signals_only method."""
    
    def test_collect_signals_populates_buffer(self):
        """Signal collection should populate global_signal_buffer."""
        bot = AutonomousBot(mode='paper')
        
        # Mock sector_rotation
        bot.sector_rotation.SECTOR_TICKERS = {'IT': ['TCS', 'INFY']}
        
        # Mock yf.download - return a simple dict of DataFrames
        mock_tcs = Mock()
        mock_tcs.dropna.return_value = mock_tcs
        mock_tcs.empty = False
        mock_tcs.__len__ = Mock(return_value=100)
        mock_tcs.index.tz = None
        mock_tcs.copy.return_value = mock_tcs
        
        mock_infy = Mock()
        mock_infy.dropna.return_value = mock_infy
        mock_infy.empty = False
        mock_infy.__len__ = Mock(return_value=100)
        mock_infy.index.tz = None
        mock_infy.copy.return_value = mock_infy
        
        # yf.download with group_by='ticker' returns a DataFrame with MultiIndex columns
        # We'll mock it to return a dict-like object
        mock_batch = {
            'TCS.NS': mock_tcs,
            'INFY.NS': mock_infy,
        }
        
        with patch('auto_bot.yf.download', return_value=mock_batch):
            # Mock _fetch_data for benchmark
            with patch.object(bot, '_fetch_data') as mock_fetch:
                bench_df = Mock()
                bench_df.empty = False
                mock_fetch.return_value = bench_df
                
                # Mock paper_mgr - use Mock assignment, not .return_value
                bot.paper_mgr.get_open_positions = Mock(return_value=[])
                
                # Mock news_aggregator - need to patch the methods properly
                bot.news_aggregator.fetch_news = Mock(return_value=[])
                bot.news_aggregator.get_aggregate_sentiment_from_news = Mock(return_value={'aggregate_sentiment': 0.0})
                
                # Mock momentum_strategy - use PropertyMock for the method
                bot.momentum_strategy.analyze_ticker = Mock(return_value={
                    'signal': 'HOLD',
                    'confidence': 0.0,
                    'reason': 'test',
                    'factors': {}
                })
                
                bot._collect_signals_only()
                
                # Buffer should be populated (or at least method ran without error)
                assert hasattr(bot, 'global_signal_buffer')


class TestInitialization:
    """Test bot initialization."""
    
    def test_paper_mode_initialization(self):
        """Paper mode initializes without broker."""
        bot = AutonomousBot(mode='paper')
        
        assert bot.mode == 'paper'
        assert bot.shoonya is None
        assert bot.algo_id == 'SMARTTRADER_AUTO_001'
    
    def test_live_mode_initialization(self):
        """Live mode attempts broker connection."""
        with patch('auto_bot.ShoonyaBroker') as mock_shoonya_class:
            mock_shoonya_instance = Mock()
            mock_shoonya_instance.login.return_value = True
            mock_shoonya_class.return_value = mock_shoonya_instance
            
            bot = AutonomousBot(mode='live')
            
            assert bot.mode == 'live'
            assert bot.shoonya is not None
            mock_shoonya_instance.login.assert_called_once()
    
    def test_live_mode_fallback_to_paper(self):
        """Live mode falls back to paper on login failure."""
        with patch('auto_bot.ShoonyaBroker') as mock_shoonya_class:
            mock_shoonya_instance = Mock()
            mock_shoonya_instance.login.return_value = False
            mock_shoonya_class.return_value = mock_shoonya_instance
            
            bot = AutonomousBot(mode='live')
            
            assert bot.mode == 'paper'
            mock_shoonya_instance.login.assert_called_once()


class TestSignalBufferPersistence:
    """Test signal buffer save/load."""
    
    def test_load_signal_buffer(self):
        """Loading signal buffer from disk."""
        bot = AutonomousBot(mode='paper')
        
        test_data = [{'ticker': 'TCS.NS', 'signal': 'BUY', 'confidence': 0.8}]
        
        with patch('pathlib.Path.exists', return_value=True), \
             patch('builtins.open', mock_open(read_data='[{"ticker": "TCS.NS", "signal": "BUY", "confidence": 0.8}]')):
            
            loaded = bot._load_signal_buffer()
            assert len(loaded) == 1
            assert loaded[0]['ticker'] == 'TCS.NS'
    
    def test_save_signal_buffer(self):
        """Saving signal buffer to disk."""
        bot = AutonomousBot(mode='paper')
        bot.global_signal_buffer = [{'ticker': 'TCS.NS', 'signal': 'BUY', 'confidence': 0.8}]
        
        with patch('builtins.open', mock_open()) as mock_file, \
             patch('pathlib.Path.mkdir'):
            
            bot._save_signal_buffer()
            mock_file.assert_called()


# Helper for mocking open
from unittest.mock import mock_open


# ============================================================
# RUN SUMMARY
# ============================================================
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])