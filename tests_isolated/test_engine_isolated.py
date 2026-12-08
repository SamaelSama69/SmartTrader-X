#!/usr/bin/env python
"""
ISOLATED TEST SUITE: Recommendation Engine
==========================================
Tests the recommender engine in isolation with mocked data.
Run: python -m pytest tests_isolated/test_engine_isolated.py -v
"""

import sys
import time
from unittest.mock import patch, MagicMock, Mock
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')

from recommender.engine import (
    score_frame,
    recommend,
    _trade_score,
    _invest_score,
    _infer_regime,
    _select,
    _preferred,
    _size,
    _allocate,
    _avoids,
    _bare,
    POLICIES,
)
from recommender.models import (
    InvestorProfile,
    NameScore,
    Recommendation,
    RecommendationBook,
    LeftOut,
)


class TestScoreFrame:
    """Test the score_frame function."""
    
    def test_score_frame_valid(self):
        """Test scoring with valid data."""
        np.random.seed(42)
        base = 1000
        prices = base + np.cumsum(np.random.randn(100) * 5 + 1)
        frame = pd.DataFrame({'Close': prices})
        
        result = score_frame('TCS.NS', frame, 'IT', news_sentiment=0.5)
        
        assert result is not None
        assert result.ticker == 'TCS.NS'
        assert result.sector == 'IT'
        assert result.last_price > 0
        assert -1 <= result.ret_20 <= 1
        assert -1 <= result.ret_60 <= 1
        assert result.vol_20 >= 0
        assert -1 <= result.trend <= 1
        assert -1 <= result.drawdown <= 0
        assert -1 <= result.trade_score <= 1
        assert -1 <= result.invest_score <= 1
        assert -1 <= result.news_sentiment <= 1
        assert result.sentiment_class in ['positive', 'neutral', 'negative']
    
    def test_score_frame_insufficient_data(self):
        """Test scoring with < 61 closes returns None."""
        frame = pd.DataFrame({'Close': [100 + i for i in range(10)]})
        result = score_frame('TCS.NS', frame, 'IT')
        assert result is None
    
    def test_score_frame_empty(self):
        """Test scoring with empty frame returns None."""
        frame = pd.DataFrame()
        result = score_frame('TCS.NS', frame, 'IT')
        assert result is None
    
    def test_score_frame_missing_close(self):
        """Test scoring with missing Close column returns None."""
        frame = pd.DataFrame({'Open': [100, 101, 102]})
        result = score_frame('TCS.NS', frame, 'IT')
        assert result is None
    
    def test_score_frame_non_positive_price(self):
        """Test scoring with non-positive price returns None."""
        frame = pd.DataFrame({'Close': [0, 0, 0] * 20})
        result = score_frame('TCS.NS', frame, 'IT')
        assert result is None
    
    def test_score_frame_negative_sentiment(self):
        """Test negative sentiment classification."""
        np.random.seed(42)
        prices = 1000 + np.cumsum(np.random.randn(100) * 5)
        frame = pd.DataFrame({'Close': prices})
        
        result = score_frame('TCS.NS', frame, 'IT', news_sentiment=-0.5)
        
        assert result is not None
        assert result.sentiment_class == 'negative'
        assert result.news_sentiment == -0.5
    
    def test_score_frame_neutral_sentiment(self):
        """Test neutral sentiment classification."""
        np.random.seed(42)
        prices = 1000 + np.cumsum(np.random.randn(100) * 5)
        frame = pd.DataFrame({'Close': prices})
        
        result = score_frame('TCS.NS', frame, 'IT', news_sentiment=0.05)
        
        assert result is not None
        assert result.sentiment_class == 'neutral'
        assert result.news_sentiment == 0.05


class TestTradeScore:
    """Test the _trade_score function."""
    
    def test_strong_bullish(self):
        """All bullish factors -> high score."""
        score = _trade_score(ret_20=0.10, vol_20=0.20, trend=0.08, news_sentiment=0.5)
        assert score > 0.5, f"Expected high score, got {score}"
    
    def test_strong_bearish(self):
        """All bearish factors -> low score."""
        score = _trade_score(ret_20=-0.10, vol_20=0.60, trend=-0.08, news_sentiment=-0.5)
        assert score < -0.3, f"Expected low score, got {score}"
    
    def test_momentum_weight(self):
        """Momentum (ret_20) has 35% weight."""
        base = _trade_score(0.0, 0.30, 0.0, 0.0)
        positive = _trade_score(0.05, 0.30, 0.0, 0.0)  # > 2% ret
        negative = _trade_score(-0.05, 0.30, 0.0, 0.0)  # < -2% ret
        
        assert positive > base
        assert base > negative
    
    def test_sentiment_weight(self):
        """News sentiment nudges the score up or down within its bounded band."""
        base = _trade_score(0.01, 0.30, 0.0, 0.0)
        positive = _trade_score(0.01, 0.30, 0.0, 0.3)  # > 0.15
        negative = _trade_score(0.01, 0.30, 0.0, -0.3)  # < -0.15

        assert positive > base > negative
    
    def test_swing_volatility_band(self):
        """A trade sleeve rewards the 12-50% swing band, not dead-flat names."""
        base = _trade_score(0.05, 0.30, 0.05, 0.0)      # inside the band
        low_vol = _trade_score(0.05, 0.05, 0.05, 0.0)   # too quiet to trade
        high_vol = _trade_score(0.05, 0.60, 0.05, 0.0)  # too chaotic
        
        assert base > low_vol > high_vol


class TestInvestScore:
    """Test the _invest_score function."""
    
    def test_strong_investment(self):
        """Strong investment factors -> high score."""
        score = _invest_score(ret_60=0.15, vol_20=0.20, drawdown=-0.05, trend=0.05)
        assert score > 0.5, f"Expected high score, got {score}"
    
    def test_weak_investment(self):
        """Weak investment factors -> low score."""
        score = _invest_score(ret_60=-0.10, vol_20=0.60, drawdown=-0.30, trend=-0.10)
        assert score < 0.3, f"Expected low score, got {score}"
    
    def test_drawdown_penalty(self):
        """Large drawdown penalized."""
        base = _invest_score(0.10, 0.30, -0.05, 0.0)
        deep_drawdown = _invest_score(0.10, 0.30, -0.30, 0.0)
        
        assert base > deep_drawdown


class TestInferRegime:
    """Test the _infer_regime function."""
    
    def test_bull_trend(self):
        """Median ret_20 > 3% -> BULL_TREND."""
        scored = [
            Mock(ret_20=0.05),
            Mock(ret_20=0.04),
            Mock(ret_20=0.06),
        ]
        regime = _infer_regime(scored)
        assert regime == "BULL_TREND"
    
    def test_bear_trend(self):
        """Median ret_20 < -3% -> BEAR_TREND."""
        scored = [
            Mock(ret_20=-0.05),
            Mock(ret_20=-0.04),
            Mock(ret_20=-0.06),
        ]
        regime = _infer_regime(scored)
        assert regime == "BEAR_TREND"
    
    def test_sideways(self):
        """Median ret_20 between -3% and 3% -> SIDEWAYS."""
        scored = [
            Mock(ret_20=0.01),
            Mock(ret_20=-0.01),
            Mock(ret_20=0.005),
        ]
        regime = _infer_regime(scored)
        assert regime == "SIDEWAYS"


class TestPreferred:
    """Test the _preferred function."""
    
    def test_trading_horizon(self):
        """Trading horizon always prefers trade."""
        row = Mock(trade_score=0.5, invest_score=0.8)
        assert _preferred(row, "trading") == "trade"
    
    def test_investment_horizon(self):
        """Investment horizon always prefers invest."""
        row = Mock(trade_score=0.8, invest_score=0.5)
        assert _preferred(row, "investment") == "invest"
    
    def test_both_horizon_trade_better(self):
        """Both horizon prefers higher score."""
        row = Mock(trade_score=0.7, invest_score=0.5)
        assert _preferred(row, "both") == "trade"
    
    def test_both_horizon_invest_better(self):
        """Both horizon prefers higher score."""
        row = Mock(trade_score=0.5, invest_score=0.7)
        assert _preferred(row, "both") == "invest"


class TestSelect:
    """Test the _select function."""
    
    def test_select_basic(self):
        """Basic selection with sector diversification."""
        np.random.seed(42)
        
        # Create mock scored items
        scored = []
        for i in range(10):
            row = Mock()
            row.ticker = f'STOCK{i:02d}.NS'
            row.sector = ['IT', 'BANKING', 'ENERGY', 'AUTO', 'PHARMA'][i % 5]
            row.trade_score = 0.7 - i * 0.05
            row.invest_score = 0.6 - i * 0.05
            scored.append(row)
        
        profile = InvestorProfile(
            capital=1000000,
            risk='balanced',
            horizon='both',
            max_names=10,
        )
        policy = dict(POLICIES['balanced'])
        
        chosen = _select(scored, profile, policy)
        
        assert len(chosen) <= profile.max_names
        # Check sector diversification
        sectors = [row.sector for row, _ in chosen]
        assert len(set(sectors)) == len(sectors)  # All unique
    
    def test_select_respects_min_score(self):
        """Selection respects minimum score threshold."""
        scored = [
            Mock(ticker='HIGH.NS', sector='IT', trade_score=0.8, invest_score=0.6),
            Mock(ticker='LOW.NS', sector='BANKING', trade_score=0.2, invest_score=0.1),  # Below min
        ]
        
        profile = InvestorProfile(
            capital=1000000,
            risk='balanced',
            horizon='both',
            max_names=10,
        )
        policy = dict(POLICIES['balanced'])  # min_score = 0.50
        
        chosen = _select(scored, profile, policy)
        
        assert len(chosen) == 1
        assert chosen[0][0].ticker == 'HIGH.NS'


class TestAvoids:
    """Test the _avoids function."""
    
    def test_avoids_weak_performers(self):
        """Stocks with poor 60-day return and drawdown should be in avoids."""
        # Create mock objects with proper attributes
        class MockRow:
            def __init__(self, ticker, sector, ret_60, drawdown, trade_score=0.5, invest_score=0.5, last_price=1000):
                self.ticker = ticker
                self.sector = sector
                self.ret_60 = ret_60
                self.drawdown = drawdown
                self.trade_score = trade_score
                self.invest_score = invest_score
                self.last_price = last_price
        
        scored = [
            MockRow('WEAK.NS', 'IT', ret_60=-0.15, drawdown=-0.20),  # Meets criteria
            MockRow('STRONG.NS', 'IT', ret_60=0.10, drawdown=-0.05),  # Doesn't meet criteria
            MockRow('HELD.NS', 'IT', ret_60=-0.15, drawdown=-0.20),   # Already held
        ]
        
        chosen_tickers = {'HELD.NS'}
        regime = 'BEAR_TREND'
        
        avoids = _avoids(scored, chosen_tickers, regime)
        
        assert len(avoids) >= 1
        assert any(r.ticker == 'WEAK.NS' for r in avoids)
        # HELD.NS should not be in avoids
        assert not any(r.ticker == 'HELD.NS' for r in avoids)
        # STRONG.NS should not be in avoids
        assert not any(r.ticker == 'STRONG.NS' for r in avoids)


class TestRecommend:
    """Test the main recommend function."""
    
    def test_recommend_basic(self):
        """Basic recommendation with multiple stocks."""
        np.random.seed(42)
        
        frames = {}
        for ticker in ['TCS.NS', 'INFY.NS', 'RELIANCE.NS', 'HDFCBANK.NS', 'ICICIBANK.NS']:
            base = 1000 + hash(ticker) % 1000
            prices = base + np.cumsum(np.random.randn(100) * 5 + 1)
            frames[ticker] = pd.DataFrame({'Close': prices})
        
        sectors = {
            'TCS.NS': 'IT',
            'INFY.NS': 'IT',
            'RELIANCE.NS': 'ENERGY',
            'HDFCBANK.NS': 'BANKING',
            'ICICIBANK.NS': 'BANKING',
        }
        
        sentiment_scores = {
            'TCS.NS': 0.5,
            'INFY.NS': -0.3,
            'RELIANCE.NS': 0.2,
            'HDFCBANK.NS': 0.1,
            'ICICIBANK.NS': -0.1,
        }
        
        profile = InvestorProfile(
            capital=1000000,
            risk='balanced',
            horizon='both',
            max_names=10,
        )
        
        result = recommend(frames, profile, sectors=sectors, sentiment_scores=sentiment_scores)
        
        assert isinstance(result, RecommendationBook)
        assert result.regime in ['BULL_TREND', 'BEAR_TREND', 'SIDEWAYS']
        assert 0 <= result.cash_weight <= 1
        assert len(result.recommendations) > 0
        assert result.profile == profile
        assert len(result.notes) > 0
    
    def test_recommend_trading_horizon(self):
        """A steady swing-band uptrend produces tradeable buys."""
        rng = np.random.default_rng(42)

        frames = {}
        for ticker in ['TCS.NS', 'INFY.NS']:
            # Deterministic daily returns with ~1.2% noise and a small upward
            # drift keep annualized volatility inside the 12-50% swing band.
            daily = 0.0015 + rng.normal(0.0, 0.012, 100)
            prices = 1000 * np.cumprod(1.0 + daily)
            frames[ticker] = pd.DataFrame({'Close': prices})

        profile = InvestorProfile(
            capital=1000000,
            risk='growth',
            horizon='trading',
            max_names=10,
        )

        result = recommend(frames, profile)

        assert result.profile.horizon == 'trading'
        # Trading horizon deploys 85% of the trade budget into buys.
        assert any(r.action == 'buy' for r in result.recommendations)
    
    def test_recommend_investment_horizon(self):
        """Recommendation with investment horizon."""
        np.random.seed(42)
        
        frames = {}
        for ticker in ['TCS.NS', 'INFY.NS']:
            base = 1000 + hash(ticker) % 1000
            prices = base + np.cumsum(np.random.randn(100) * 5 + 1)
            frames[ticker] = pd.DataFrame({'Close': prices})
        
        profile = InvestorProfile(
            capital=1000000,
            risk='conservative',
            horizon='investment',
            max_names=10,
        )
        
        result = recommend(frames, profile)
        
        assert result.profile.horizon == 'investment'
        # Investment horizon should have trade_budget = 0
        # All recommendations should be 'buy' (invest) or 'watch'
        for r in result.recommendations:
            assert r.action in ['buy', 'watch']
    
    def test_recommend_bear_regime_adjusts_policy(self):
        """Bear regime increases cash and cuts trade budget."""
        np.random.seed(42)
        
        # Create bearish data
        frames = {}
        for ticker in ['TCS.NS', 'INFY.NS', 'RELIANCE.NS']:
            base = 1000
            prices = base + np.cumsum(np.random.randn(100) * 5 - 3)  # Strong downtrend
            frames[ticker] = pd.DataFrame({'Close': prices})
        
        profile = InvestorProfile(
            capital=1000000,
            risk='balanced',
            horizon='both',
            max_names=10,
        )
        
        result = recommend(frames, profile)
        
        # Should detect bear regime
        assert result.regime == 'BEAR_TREND'
        # Cash should be higher (min 0.70 or base + 0.15)
        assert result.cash_weight >= 0.40  # Base is 0.25, +0.15 = 0.40 minimum
    
    def test_recommend_empty_frames_raises(self):
        """Empty frames raises ValueError."""
        profile = InvestorProfile(
            capital=1000000,
            risk='balanced',
            horizon='both',
            max_names=10,
        )
        
        with pytest.raises(ValueError, match="no symbol had 60 closes"):
            recommend({}, profile)
    
    def test_recommend_insufficient_data_raises(self):
        """Insufficient data raises ValueError."""
        frames = {'TCS.NS': pd.DataFrame({'Close': [100]*10})}
        profile = InvestorProfile(
            capital=1000000,
            risk='balanced',
            horizon='both',
            max_names=10,
        )
        
        with pytest.raises(ValueError, match="no symbol had 60 closes"):
            recommend(frames, profile)


class TestBare:
    """Test the _bare function."""
    
    def test_bare_strips_suffix(self):
        assert _bare('TCS.NS') == 'TCS'
        assert _bare('RELIANCE.BO') == 'RELIANCE'
        assert _bare('HDFCBANK') == 'HDFCBANK'


# ============================================================
# RUN SUMMARY
# ============================================================
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])