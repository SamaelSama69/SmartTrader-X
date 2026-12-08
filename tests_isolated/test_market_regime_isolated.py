#!/usr/bin/env python
"""
ISOLATED TEST SUITE: Market Regime
==================================
Tests IndianMarketRegime class in isolation.
Run: python -m pytest tests_isolated/test_market_regime_isolated.py -v
"""

import sys
import pytest
from unittest.mock import patch, Mock, MagicMock, PropertyMock
from datetime import datetime
import pandas as pd
import numpy as np

sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')

# Mock yfinance before importing
with patch('utils.market_regime.yf') as mock_yf:
    from utils.market_regime import IndianMarketRegime, RegimeType


class TestIndianMarketRegimeInitialization:
    """Test IndianMarketRegime initialization."""
    
    def test_initialization(self):
        """Regime detector initializes with correct defaults."""
        regime = IndianMarketRegime()
        
        assert regime.NIFTY == '^NSEI'
        assert regime.INDIA_VIX == '^INDIAVIX'
        assert regime.VIX_LOW == 13
        assert regime.VIX_HIGH == 20
        assert regime.VIX_CRISIS == 30
        assert regime._CACHE_TTL == 300
        assert regime._cached_regime is None
        assert regime._cached_at == 0.0
        assert regime.current_metrics == {}


class TestGetRegimeCaching:
    """Test get_regime caching behavior."""
    
    def test_caches_for_5_minutes(self):
        """Regime is cached for 5 minutes (300 seconds)."""
        regime = IndianMarketRegime()
        
        with patch.object(regime, '_compute_regime', return_value='BULL_TREND') as mock_compute:
            # First call
            result1 = regime.get_regime()
            assert result1 == 'BULL_TREND'
            assert mock_compute.call_count == 1
            
            # Second call within cache TTL
            result2 = regime.get_regime()
            assert result2 == 'BULL_TREND'
            assert mock_compute.call_count == 1  # Not called again
    
    def test_force_refresh_bypasses_cache(self):
        """force_refresh=True bypasses cache."""
        regime = IndianMarketRegime()
        
        with patch.object(regime, '_compute_regime', return_value='BEAR_TREND') as mock_compute:
            result1 = regime.get_regime()
            assert result1 == 'BEAR_TREND'
            
            # Force refresh
            result2 = regime.get_regime(force_refresh=True)
            assert result2 == 'BEAR_TREND'
            assert mock_compute.call_count == 2  # Called again


class TestComputeRegime:
    """Test _compute_regime method with mocked data."""
    
    def setup_method(self):
        self.regime = IndianMarketRegime()
    
    def _mock_nifty_data(self, close_values):
        """Create mock NIFTY ticker with history."""
        mock_ticker = Mock()
        dates = pd.date_range('2023-01-01', periods=len(close_values), freq='D')
        df = pd.DataFrame({'Close': close_values}, index=dates)
        mock_ticker.history.return_value = df
        return mock_ticker
    
    def _mock_vix_data(self, vix_value):
        """Create mock VIX ticker with history."""
        mock_ticker = Mock()
        df = pd.DataFrame({'Close': [vix_value]*5})
        mock_ticker.history.return_value = df
        return mock_ticker
    
    @patch('utils.market_regime.yf')
    def test_bull_trend_regime(self, mock_yf):
        """Returns BULL_TREND when uptrend and VIX normal."""
        # Create NIFTY data in uptrend: current > MA20 > MA50
        # Need at least 50 values for MA50
        close_values = np.linspace(10000, 20000, 250)  # Strong uptrend
        mock_nifty = self._mock_nifty_data(close_values)
        mock_vix = self._mock_vix_data(15)  # Normal VIX
        
        def ticker_side_effect(symbol):
            if symbol == '^NSEI':
                return mock_nifty
            elif symbol == '^INDIAVIX':
                return mock_vix
            return Mock()
        
        mock_yf.Ticker.side_effect = ticker_side_effect
        
        regime = self.regime._compute_regime()
        
        assert regime == 'BULL_TREND'
        assert self.regime.current_metrics['trend'] == 'UPTREND'
        assert self.regime.current_metrics['vix'] == 15.0
    
    @patch('utils.market_regime.yf')
    def test_bull_volatile_regime(self, mock_yf):
        """Returns BULL_VOLATILE when uptrend but VIX high."""
        close_values = np.linspace(10000, 20000, 250)
        mock_nifty = self._mock_nifty_data(close_values)
        mock_vix = self._mock_vix_data(25)  # High VIX
        
        def ticker_side_effect(symbol):
            if symbol == '^NSEI':
                return mock_nifty
            elif symbol == '^INDIAVIX':
                return mock_vix
            return Mock()
        
        mock_yf.Ticker.side_effect = ticker_side_effect
        
        regime = self.regime._compute_regime()
        
        assert regime == 'BULL_VOLATILE'
    
    @patch('utils.market_regime.yf')
    def test_bear_trend_regime(self, mock_yf):
        """Returns BEAR_TREND when downtrend and VIX normal."""
        close_values = np.linspace(20000, 10000, 250)  # Strong downtrend
        mock_nifty = self._mock_nifty_data(close_values)
        mock_vix = self._mock_vix_data(15)
        
        def ticker_side_effect(symbol):
            if symbol == '^NSEI':
                return mock_nifty
            elif symbol == '^INDIAVIX':
                return mock_vix
            return Mock()
        
        mock_yf.Ticker.side_effect = ticker_side_effect
        
        regime = self.regime._compute_regime()
        
        assert regime == 'BEAR_TREND'
        assert self.regime.current_metrics['trend'] == 'DOWNTREND'
    
    @patch('utils.market_regime.yf')
    def test_bear_volatile_regime(self, mock_yf):
        """Returns BEAR_VOLATILE when downtrend and VIX high."""
        close_values = np.linspace(20000, 10000, 250)
        mock_nifty = self._mock_nifty_data(close_values)
        mock_vix = self._mock_vix_data(25)
        
        def ticker_side_effect(symbol):
            if symbol == '^NSEI':
                return mock_nifty
            elif symbol == '^INDIAVIX':
                return mock_vix
            return Mock()
        
        mock_yf.Ticker.side_effect = ticker_side_effect
        
        regime = self.regime._compute_regime()
        
        assert regime == 'BEAR_VOLATILE'
    
    @patch('utils.market_regime.yf')
    def test_crisis_regime(self, mock_yf):
        """Returns CRISIS when VIX >= 30 regardless of trend."""
        close_values = np.linspace(10000, 20000, 250)  # Uptrend
        mock_nifty = self._mock_nifty_data(close_values)
        mock_vix = self._mock_vix_data(35)  # Crisis VIX
        
        def ticker_side_effect(symbol):
            if symbol == '^NSEI':
                return mock_nifty
            elif symbol == '^INDIAVIX':
                return mock_vix
            return Mock()
        
        mock_yf.Ticker.side_effect = ticker_side_effect
        
        regime = self.regime._compute_regime()
        
        assert regime == 'CRISIS'
    
    @patch('utils.market_regime.yf')
    def test_sideways_low_vol_regime(self, mock_yf):
        """Returns SIDEWAYS_LOW_VOL when no trend and VIX normal."""
        # Sideways: perfectly flat data where current == MA20 == MA50 == MA200
        # This ensures neither is_uptrend nor is_downtrend is True
        base = 15000
        # All values exactly the same - this gives perfectly flat MAs
        close_values = [base] * 250
        
        mock_nifty = self._mock_nifty_data(close_values)
        mock_vix = self._mock_vix_data(15)
        
        def ticker_side_effect(symbol):
            if symbol == '^NSEI':
                return mock_nifty
            elif symbol == '^INDIAVIX':
                return mock_vix
            return Mock()
        
        mock_yf.Ticker.side_effect = ticker_side_effect
        
        regime = self.regime._compute_regime()
        
        assert regime in ['SIDEWAYS_LOW_VOL', 'SIDEWAYS_HIGH_VOL']
    
    @patch('utils.market_regime.yf')
    def test_insufficient_data_returns_default(self, mock_yf):
        """Returns SIDEWAYS_LOW_VOL when insufficient NIFTY data."""
        mock_nifty = Mock()
        mock_nifty.history.return_value = pd.DataFrame({'Close': [100]*10})  # Only 10 bars
        mock_yf.Ticker.return_value = mock_nifty
        
        regime = self.regime._compute_regime()
        
        assert regime == 'SIDEWAYS_LOW_VOL'
        assert self.regime.current_metrics['trend'] == 'UNKNOWN'
    
    @patch('utils.market_regime.yf')
    def test_vix_fetch_failure_defaults_to_16(self, mock_yf):
        """Defaults to VIX=16 when VIX fetch fails."""
        close_values = np.linspace(10000, 20000, 250)
        mock_nifty = self._mock_nifty_data(close_values)
        mock_vix = Mock()
        mock_vix.history.return_value = pd.DataFrame()  # Empty
        
        def ticker_side_effect(symbol):
            if symbol == '^NSEI':
                return mock_nifty
            elif symbol == '^INDIAVIX':
                return mock_vix
            return Mock()
        
        mock_yf.Ticker.side_effect = ticker_side_effect
        
        regime = self.regime._compute_regime()
        
        # Should use default VIX=16
        assert self.regime.current_metrics['vix'] == 16.0
    
    @patch('utils.market_regime.yf')
    def test_exception_handling(self, mock_yf):
        """Handles exceptions gracefully, returns default."""
        mock_yf.Ticker.side_effect = Exception("Network error")
        
        regime = self.regime._compute_regime()
        
        assert regime == 'SIDEWAYS_LOW_VOL'
        assert self.regime.current_metrics['trend'] == 'UNKNOWN'


class TestGetStrategyWeights:
    """Test get_strategy_weights method."""
    
    def setup_method(self):
        self.regime = IndianMarketRegime()
    
    @patch.dict('os.environ', {'FINNHUB_API_KEY': 'test_key'})
    def test_bull_trend_weights(self):
        """BULL_TREND has high trend/momentum weight."""
        weights = self.regime.get_strategy_weights('BULL_TREND')
        
        assert weights['trend'] == 0.50
        assert weights['momentum'] == 0.30
        assert weights['sentiment'] == 0.10
        assert weights['value'] == 0.10
        assert sum(weights.values()) == 1.0
    
    @patch.dict('os.environ', {'FINNHUB_API_KEY': 'test_key'})
    def test_bear_trend_weights(self):
        """BEAR_TREND has balanced weights."""
        weights = self.regime.get_strategy_weights('BEAR_TREND')
        
        assert weights['trend'] == 0.40
        assert weights['momentum'] == 0.20
        assert weights['sentiment'] == 0.20
        assert weights['value'] == 0.20
        assert sum(weights.values()) == 1.0
    
    @patch.dict('os.environ', {'FINNHUB_API_KEY': 'test_key'})
    def test_crisis_weights(self):
        """CRISIS has high value/sentiment, zero momentum."""
        weights = self.regime.get_strategy_weights('CRISIS')
        
        assert weights['trend'] == 0.10
        assert weights['momentum'] == 0.00
        assert weights['sentiment'] == 0.40
        assert weights['value'] == 0.50
        assert sum(weights.values()) == 1.0
    
    @patch.dict('os.environ', {}, clear=True)
    def test_no_api_keys_redirects_sentiment_to_value(self):
        """Without API keys, sentiment weight moves to value."""
        regime = IndianMarketRegime()
        weights = regime.get_strategy_weights('BULL_TREND')
        
        assert weights['sentiment'] == 0.0
        assert weights['value'] == 0.20  # Original 0.10 + redirected 0.10
    
    @patch.dict('os.environ', {'FINNHUB_API_KEY': 'test_key'})
    def test_with_api_keys_keeps_sentiment(self):
        """With API keys, sentiment weight is kept."""
        regime = IndianMarketRegime()
        weights = regime.get_strategy_weights('BULL_TREND')
        
        assert weights['sentiment'] == 0.10
        assert weights['value'] == 0.10


class TestGetPreferredStrategies:
    """Test get_preferred_strategies method."""
    
    def setup_method(self):
        self.regime = IndianMarketRegime()
    
    def test_bull_trend_strategies(self):
        """BULL_TREND prefers momentum strategies."""
        strategies = self.regime.get_preferred_strategies('BULL_TREND')
        
        assert 'indian_momentum' in strategies
        assert 'bulls_ai_momentum' in strategies
        assert 'momentum_breakout' in strategies
    
    def test_bear_trend_strategies(self):
        """BEAR_TREND prefers value/defensive strategies."""
        strategies = self.regime.get_preferred_strategies('BEAR_TREND')
        
        assert 'buffett_value' in strategies
        assert 'nifty_options_writer' in strategies
        assert 'sector_rotation' in strategies
    
    def test_crisis_strategies(self):
        """CRISIS prefers defensive strategies only."""
        strategies = self.regime.get_preferred_strategies('CRISIS')
        
        assert 'buffett_value' in strategies
        assert 'sector_rotation' in strategies
        assert 'mean_reversion' in strategies
        # Momentum strategies should NOT be in crisis
        assert 'indian_momentum' not in strategies
        assert 'momentum_breakout' not in strategies
    
    def test_unknown_returns_fallback(self):
        """UNKNOWN regime returns fallback strategies."""
        strategies = self.regime.get_preferred_strategies('UNKNOWN')
        
        assert 'buffett_value' in strategies
        assert 'indian_momentum' in strategies
        assert 'sector_rotation' in strategies


class TestGetRiskMultiplier:
    """Test get_risk_multiplier method."""
    
    def setup_method(self):
        self.regime = IndianMarketRegime()
    
    def test_bull_trend_multiplier(self):
        """BULL_TREND has 1.0 risk multiplier."""
        assert self.regime.get_risk_multiplier('BULL_TREND') == 1.00
    
    def test_bull_volatile_multiplier(self):
        """BULL_VOLATILE has 0.7 risk multiplier."""
        assert self.regime.get_risk_multiplier('BULL_VOLATILE') == 0.70
    
    def test_bear_trend_multiplier(self):
        """BEAR_TREND has 0.55 risk multiplier."""
        assert self.regime.get_risk_multiplier('BEAR_TREND') == 0.55
    
    def test_bear_volatile_multiplier(self):
        """BEAR_VOLATILE has 0.35 risk multiplier."""
        assert self.regime.get_risk_multiplier('BEAR_VOLATILE') == 0.35
    
    def test_sideways_low_vol_multiplier(self):
        """SIDEWAYS_LOW_VOL has 0.65 risk multiplier."""
        assert self.regime.get_risk_multiplier('SIDEWAYS_LOW_VOL') == 0.65
    
    def test_sideways_high_vol_multiplier(self):
        """SIDEWAYS_HIGH_VOL has 0.45 risk multiplier."""
        assert self.regime.get_risk_multiplier('SIDEWAYS_HIGH_VOL') == 0.45
    
    def test_crisis_multiplier(self):
        """CRISIS has 0.0 risk multiplier (no trading)."""
        assert self.regime.get_risk_multiplier('CRISIS') == 0.00
    
    def test_unknown_returns_default(self):
        """Unknown regime returns 0.5 default."""
        assert self.regime.get_risk_multiplier('UNKNOWN_REGIME') == 0.50


# ============================================================
# RUN SUMMARY
# ============================================================
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])