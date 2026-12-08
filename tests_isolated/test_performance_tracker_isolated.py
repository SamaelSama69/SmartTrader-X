#!/usr/bin/env python
"""
ISOLATED TEST SUITE: Performance Tracker
========================================
Tests StrategyPerformanceTracker class in isolation.
Run: python -m pytest tests_isolated/test_performance_tracker_isolated.py -v
"""

import sys
import pytest
from unittest.mock import patch, Mock, MagicMock, PropertyMock
from datetime import datetime, timedelta

sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')


# Create a mock database instance that will be used by all tests
mock_db_instance = MagicMock()


@pytest.fixture(autouse=True)
def patch_database():
    """Patch Database globally for all tests."""
    with patch('utils.database.Database', return_value=mock_db_instance):
        yield


# Import after patch is set up
from utils.performance_tracker import StrategyPerformanceTracker


class TestStrategyPerformanceTrackerInitialization:
    """Test StrategyPerformanceTracker initialization."""
    
    def test_initialization(self):
        """Tracker initializes with correct algorithms list."""
        tracker = StrategyPerformanceTracker()
        
        assert 'IndianMomentum' in tracker.ALGORITHMS
        assert 'indian_momentum' in tracker.ALGORITHMS
        assert 'momentum_breakout' in tracker.ALGORITHMS
        assert 'sector_rotation' in tracker.ALGORITHMS
        assert 'nifty_options_writer' in tracker.ALGORITHMS
        assert 'buffett_value' in tracker.ALGORITHMS
        assert 'bulls_ai_momentum' in tracker.ALGORITHMS
        assert 'mean_reversion' in tracker.ALGORITHMS
        assert len(tracker.ALGORITHMS) == 13  # Actual count


class TestRecordTradeHistory:
    """Test record_trade_history method."""
    
    def setup_method(self):
        self.tracker = StrategyPerformanceTracker()
        self.mock_db = mock_db_instance
        self.mock_db.reset_mock()
    
    def test_records_win(self):
        """Records WIN for positive PnL."""
        self.tracker.record_trade_history('indian_momentum', 'BUY', 5.5)
        
        self.mock_db.record_strategy_trade.assert_called_once_with(
            'indian_momentum', 'BUY', 5.5, 'WIN'
        )
    
    def test_records_loss(self):
        """Records LOSS for negative PnL."""
        self.tracker.record_trade_history('indian_momentum', 'BUY', -3.2)
        
        self.mock_db.record_strategy_trade.assert_called_once_with(
            'indian_momentum', 'BUY', -3.2, 'LOSS'
        )
    
    def test_records_loss_for_zero(self):
        """Records LOSS for zero PnL (not > 0)."""
        self.tracker.record_trade_history('indian_momentum', 'BUY', 0.0)
        
        self.mock_db.record_strategy_trade.assert_called_once_with(
            'indian_momentum', 'BUY', 0.0, 'LOSS'
        )
    
    def test_invalidates_cache(self):
        """Invalidates cached stats after recording."""
        self.tracker._stats_cache['indian_momentum'] = {'some': 'data'}
        
        self.tracker.record_trade_history('indian_momentum', 'BUY', 5.5)
        
        assert 'indian_momentum' not in self.tracker._stats_cache


class TestGetStrategyStats:
    """Test get_strategy_stats method."""
    
    def setup_method(self):
        self.tracker = StrategyPerformanceTracker()
        self.mock_db = mock_db_instance
        self.mock_db.reset_mock()
    
    def test_returns_empty_for_no_signals(self):
        """Returns empty dict when no signals."""
        self.mock_db.get_strategy_signals.return_value = []
        
        result = self.tracker.get_strategy_stats('indian_momentum')
        
        assert result == {}
    
    def test_computes_stats_correctly(self):
        """Computes win rate and avg return correctly."""
        self.mock_db.get_strategy_signals.return_value = [
            {'pnl_pct': 5.0, 'signal': 'BUY'},
            {'pnl_pct': -2.0, 'signal': 'SELL'},
            {'pnl_pct': 3.0, 'signal': 'BUY'},
            {'pnl_pct': -1.0, 'signal': 'SHORT'},
            {'pnl_pct': 4.0, 'signal': 'BUY'},
        ]
        
        result = self.tracker.get_strategy_stats('indian_momentum')
        
        assert result['total_signals'] == 5
        assert result['win_rate'] == 0.6  # 3 wins out of 5
        assert result['avg_return'] == 1.8  # (5-2+3-1+4)/5 = 9/5 = 1.8
        assert len(result['returns']) == 5
    
    def test_handles_none_pnl(self):
        """Ignores None PnL values."""
        self.mock_db.get_strategy_signals.return_value = [
            {'pnl_pct': 5.0},
            {'pnl_pct': None},
            {'pnl_pct': -2.0},
        ]
        
        result = self.tracker.get_strategy_stats('indian_momentum')
        
        assert result['total_signals'] == 3
        assert len(result['returns']) == 2
        assert result['win_rate'] == 0.5


class TestComputeStats:
    """Test _compute_stats method."""
    
    def setup_method(self):
        self.tracker = StrategyPerformanceTracker()
        self.mock_db = mock_db_instance
        self.mock_db.reset_mock()
    
    def test_returns_empty_for_no_closed_trades(self):
        """Returns empty dict when no closed trades."""
        self.mock_db.get_strategy_signals.return_value = [
            {'pnl_pct': None, 'outcome': None},
            {'pnl_pct': None, 'outcome': None},
        ]
        
        result = self.tracker._compute_stats('indian_momentum')
        
        assert result == {}
    
    def test_computes_all_metrics(self):
        """Computes all metrics correctly."""
        self.mock_db.get_strategy_signals.return_value = [
            {'pnl_pct': 5.0, 'outcome': 'WIN'},
            {'pnl_pct': -2.0, 'outcome': 'LOSS'},
            {'pnl_pct': 3.0, 'outcome': 'WIN'},
            {'pnl_pct': -1.0, 'outcome': 'LOSS'},
            {'pnl_pct': 4.0, 'outcome': 'WIN'},
        ]
        
        result = self.tracker._compute_stats('indian_momentum')
        
        assert result['total_signals'] == 5
        assert result['win_rate'] == 0.6
        assert result['avg_return_pct'] == 1.8
        assert result['avg_win_pct'] == 4.0  # (5+3+4)/3
        assert result['avg_loss_pct'] == -1.5  # (-2-1)/2
        assert 'sharpe_ratio' in result
        assert 'profit_factor' in result
        assert 'last_updated' in result


class TestGetAlgorithmWeights:
    """Test get_algorithm_weights method."""
    
    def setup_method(self):
        self.tracker = StrategyPerformanceTracker()
        self.mock_db = mock_db_instance
        self.mock_db.reset_mock()
    
    def test_returns_default_weight_for_no_data(self):
        """Returns 1.0 weight when no stats."""
        self.mock_db.get_strategy_signals.return_value = []
        
        weights = self.tracker.get_algorithm_weights()
        
        assert weights['indian_momentum'] == 1.0
        assert weights['momentum_breakout'] == 1.0
    
    def test_weights_based_on_sharpe(self):
        """Weights are based on Sharpe ratio."""
        # Mock _compute_stats to return different Sharpe ratios
        def mock_compute(algo):
            if algo == 'indian_momentum':
                return {'sharpe_ratio': 2.0}
            elif algo == 'momentum_breakout':
                return {'sharpe_ratio': 1.0}
            elif algo == 'buffett_value':
                return {'sharpe_ratio': 0.0}
            return {}
        
        self.tracker._compute_stats = mock_compute
        
        weights = self.tracker.get_algorithm_weights()
        
        # Weight = 1.0 + sharpe * 0.5, capped at [0.1, 2.0]
        assert weights['indian_momentum'] == 2.0  # 1.0 + 2.0*0.5 = 2.0 (max)
        assert weights['momentum_breakout'] == 1.5  # 1.0 + 1.0*0.5 = 1.5
        assert weights['buffett_value'] == 1.0  # 1.0 + 0.0*0.5 = 1.0
    
    def test_weight_capped_at_min(self):
        """Weight is capped at minimum 0.1."""
        def mock_compute(algo):
            if algo == 'indian_momentum':
                return {'sharpe_ratio': -10.0}
            return {}
        
        self.tracker._compute_stats = mock_compute
        
        weights = self.tracker.get_algorithm_weights()
        
        assert weights['indian_momentum'] == 0.1  # max(0.1, 1.0 - 5.0) = 0.1


class TestGetDecayedAlgorithmWeights:
    """Test get_decayed_algorithm_weights method."""
    
    def setup_method(self):
        self.tracker = StrategyPerformanceTracker()
        self.mock_db = mock_db_instance
        self.mock_db.reset_mock()
    
    def test_returns_default_for_insufficient_data(self):
        """Returns 1.0 when not enough closed trades."""
        self.mock_db.get_strategy_signals.return_value = [
            {'outcome': 'WIN', 'pnl_pct': 5.0, 'timestamp': datetime.now().isoformat()},
            {'outcome': 'LOSS', 'pnl_pct': -2.0, 'timestamp': datetime.now().isoformat()},
        ]  # Only 2 trades, need min_closed=5
        
        weights = self.tracker.get_decayed_algorithm_weights()
        
        assert weights['indian_momentum'] == 1.0
    
    def test_applies_time_decay(self):
        """Applies exponential time decay to older trades."""
        now = datetime.now()
        old_time = (now - timedelta(days=60)).isoformat()  # 60 days ago = 1 half-life
        recent_time = (now - timedelta(days=1)).isoformat()
        
        self.mock_db.get_strategy_signals.return_value = [
            {'outcome': 'WIN', 'pnl_pct': 10.0, 'timestamp': old_time},  # Old win
            {'outcome': 'WIN', 'pnl_pct': 5.0, 'timestamp': recent_time},  # Recent win
        ] * 3  # 6 trades total (>= 5 min_closed)
        
        weights = self.tracker.get_decayed_algorithm_weights(half_life_days=60)
        
        assert weights['indian_momentum'] != 1.0  # Should be different from default
    
    def test_computes_weighted_metrics(self):
        """Correctly computes weighted avg return, win rate, profit factor."""
        now = datetime.now()
        recent = (now - timedelta(days=1)).isoformat()
        
        # 5 recent trades: 4 wins, 1 loss
        self.mock_db.get_strategy_signals.return_value = [
            {'outcome': 'WIN', 'pnl_pct': 5.0, 'timestamp': recent},
            {'outcome': 'WIN', 'pnl_pct': 3.0, 'timestamp': recent},
            {'outcome': 'WIN', 'pnl_pct': 2.0, 'timestamp': recent},
            {'outcome': 'WIN', 'pnl_pct': 1.0, 'timestamp': recent},
            {'outcome': 'LOSS', 'pnl_pct': -2.0, 'timestamp': recent},
        ]
        
        weights = self.tracker.get_decayed_algorithm_weights(half_life_days=60)
        
        # Should have higher weight due to good recent performance
        assert weights['indian_momentum'] > 1.0
        assert weights['indian_momentum'] <= 2.0


class TestGetAlgorithmStats:
    """Test get_algorithm_stats method."""
    
    def setup_method(self):
        self.tracker = StrategyPerformanceTracker()
        self.mock_db = mock_db_instance
        self.mock_db.reset_mock()
    
    def test_returns_empty_for_insufficient_signals(self):
        """Returns empty dict when less than 10 signals."""
        self.mock_db.get_strategy_signals.return_value = [
            {'pnl_pct': 5.0} for _ in range(5)
        ]
        
        result = self.tracker.get_algorithm_stats('indian_momentum')
        
        assert result == {}
    
    def test_returns_stats_for_sufficient_signals(self):
        """Returns stats when >= 10 signals."""
        self.mock_db.get_strategy_signals.return_value = [
            {'pnl_pct': 5.0}, {'pnl_pct': -2.0}, {'pnl_pct': 3.0},
            {'pnl_pct': -1.0}, {'pnl_pct': 4.0}, {'pnl_pct': 2.0},
            {'pnl_pct': -3.0}, {'pnl_pct': 6.0}, {'pnl_pct': 1.0},
            {'pnl_pct': -1.0},  # 10 trades
        ]
        
        result = self.tracker.get_algorithm_stats('indian_momentum')
        
        assert 'win_rate' in result
        assert 'avg_return' in result
        assert 'avg_loss' in result
        assert result['win_rate'] == 0.6  # 6 wins out of 10
    
    def test_handles_no_losses(self):
        """Handles case with no losses (all wins)."""
        self.mock_db.get_strategy_signals.return_value = [
            {'pnl_pct': 5.0} for _ in range(15)
        ]
        
        result = self.tracker.get_algorithm_stats('indian_momentum')
        
        assert result['win_rate'] == 1.0
        assert result['avg_loss'] == 0.05  # Default fallback


# ============================================================
# RUN SUMMARY
# ============================================================
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])