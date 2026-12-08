#!/usr/bin/env python
"""
ISOLATED TEST SUITE: High-Throughput Ranker
============================================
Tests the HighThroughputRanker in isolation.
Run: python -m pytest tests_isolated/test_high_throughput_ranker_isolated.py -v
"""

import sys
import time
from unittest.mock import patch, MagicMock, Mock
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, 'Z:\\Sham_5\\SmartTrader-X')

from recommender.ranking.high_throughput_ranker import (
    HighThroughputRanker,
    StockScore,
    RankingResult,
    rank_for_recommendations,
    create_high_throughput_ranker,
)


class TestStockScoreDataclass:
    """Test StockScore dataclass behavior."""
    
    def test_signal_buy_positive(self):
        stock = StockScore(
            ticker='TCS.NS', sector='IT', last_price=1000,
            sentiment_score=0.5, sentiment_class='positive',
            momentum=0.1, volatility=0.2, rank_score=0.5, is_buy=True
        )
        assert stock.signal == 'buy'
    
    def test_signal_sell_negative(self):
        stock = StockScore(
            ticker='TCS.NS', sector='IT', last_price=1000,
            sentiment_score=-0.5, sentiment_class='negative',
            momentum=-0.1, volatility=0.2, rank_score=-0.3, is_buy=False
        )
        assert stock.signal == 'sell'
    
    def test_signal_watch_neutral(self):
        # is_buy=True takes precedence over neutral sentiment -> 'buy'
        stock = StockScore(
            ticker='TCS.NS', sector='IT', last_price=1000,
            sentiment_score=0.0, sentiment_class='neutral',
            momentum=0.1, volatility=0.2, rank_score=0.5, is_buy=True
        )
        assert stock.signal == 'buy'
    
    def test_signal_watch_not_buy(self):
        stock = StockScore(
            ticker='TCS.NS', sector='IT', last_price=1000,
            sentiment_score=0.0, sentiment_class='neutral',
            momentum=-0.1, volatility=0.2, rank_score=-0.1, is_buy=False
        )
        assert stock.signal == 'watch'


class TestHighThroughputRanker:
    """Test HighThroughputRanker class."""
    
    def test_initialization(self):
        ranker = HighThroughputRanker()
        assert ranker is not None
        assert hasattr(ranker, 'news_fetcher')
        assert hasattr(ranker, 'max_workers')
    
    @patch('recommender.ranking.high_throughput_ranker.FastNewsFetcher.fetch_sentiment')
    def test_score_stock_valid(self, mock_fetch_sentiment):
        """Test scoring a valid stock."""
        mock_fetch_sentiment.return_value = (0.5, 'positive')
        
        ranker = HighThroughputRanker()
        
        # Create mock price frame with 61+ closes
        np.random.seed(42)
        base = 1000
        prices = base + np.cumsum(np.random.randn(100) * 5 + 2)
        frame = pd.DataFrame({'Close': prices})
        
        ticker_data = {'ticker': 'TCS.NS', 'frame': frame, 'sector': 'IT'}
        result = ranker._score_stock(ticker_data)
        
        assert result is not None
        assert result.ticker == 'TCS.NS'
        assert result.sector == 'IT'
        assert -1 <= result.rank_score <= 1
    
    @patch('recommender.ranking.high_throughput_ranker.FastNewsFetcher.fetch_sentiment')
    def test_score_stock_insufficient_data(self, mock_fetch_sentiment):
        """Test scoring with insufficient data returns None."""
        mock_fetch_sentiment.return_value = (0.0, 'neutral')
        
        ranker = HighThroughputRanker()
        
        # Only 10 days of data
        frame = pd.DataFrame({'Close': [100 + i for i in range(10)]})
        
        ticker_data = {'ticker': 'TCS.NS', 'frame': frame, 'sector': 'IT'}
        result = ranker._score_stock(ticker_data)
        
        assert result is None
    
    @patch('recommender.ranking.high_throughput_ranker.FastNewsFetcher.fetch_sentiment')
    def test_score_stock_empty_frame(self, mock_fetch_sentiment):
        """Test scoring with empty frame returns None."""
        mock_fetch_sentiment.return_value = (0.0, 'neutral')
        
        ranker = HighThroughputRanker()
        
        frame = pd.DataFrame()
        ticker_data = {'ticker': 'TCS.NS', 'frame': frame, 'sector': 'IT'}
        result = ranker._score_stock(ticker_data)
        
        assert result is None


class TestRankScoreCalculation:
    """Test rank score calculation logic."""
    
    def test_rank_score_strong_bullish(self):
        """Strong bullish factors -> high score."""
        ranker = HighThroughputRanker()
        score = ranker._calculate_rank_score(
            ret_20=0.10,      # +10% 20-day return
            trend=0.08,       # 8% above 50-day avg
            vol_20=0.20,      # Low volatility
            sentiment_score=0.5  # Positive sentiment
        )
        assert score > 0.5, f"Expected high score, got {score}"
    
    def test_rank_score_strong_bearish(self):
        """Strong bearish factors -> low score."""
        ranker = HighThroughputRanker()
        score = ranker._calculate_rank_score(
            ret_20=-0.10,     # -10% 20-day return
            trend=-0.08,      # 8% below 50-day avg
            vol_20=0.60,      # High volatility
            sentiment_score=-0.5  # Negative sentiment
        )
        assert score < -0.3, f"Expected low score, got {score}"
    
    def test_rank_score_neutral(self):
        """Neutral factors -> near zero score."""
        ranker = HighThroughputRanker()
        score = ranker._calculate_rank_score(
            ret_20=0.0,
            trend=0.0,
            vol_20=0.35,
            sentiment_score=0.0
        )
        assert -0.3 <= score <= 0.3, f"Expected neutral score, got {score}"
    
    def test_rank_score_sentiment_weight(self):
        """Sentiment significantly affects score."""
        ranker = HighThroughputRanker()
        
        base = ranker._calculate_rank_score(0.05, 0.03, 0.30, 0.0)
        positive = ranker._calculate_rank_score(0.05, 0.03, 0.30, 0.5)
        negative = ranker._calculate_rank_score(0.05, 0.03, 0.30, -0.5)
        
        assert positive > base > negative


class TestRankingResult:
    """Test RankingResult output structure."""
    
    @patch('recommender.ranking.high_throughput_ranker.FastNewsFetcher.fetch_sentiment')
    def test_rank_stocks_output_structure(self, mock_fetch_sentiment):
        """Test rank_stocks returns proper RankingResult."""
        mock_fetch_sentiment.return_value = (0.2, 'positive')
        
        ranker = HighThroughputRanker()
        
        # Create mock data for 3 stocks
        np.random.seed(42)
        ticker_frames = {}
        for ticker in ['TCS.NS', 'INFY.NS', 'RELIANCE.NS']:
            base = 1000 + hash(ticker) % 1000
            prices = base + np.cumsum(np.random.randn(100) * 5 + 1)
            ticker_frames[ticker] = pd.DataFrame({'Close': prices})
        
        result = ranker.rank_stocks(ticker_frames, max_buys=10, max_sells=10)
        
        assert isinstance(result, RankingResult)
        assert result.total_stocks == 3
        assert isinstance(result.top_buys, list)
        assert isinstance(result.top_sells, list)
        assert result.processing_time_sec > 0
        assert result.throughput_stocks_per_sec > 0
        assert len(result.timestamp) > 0
    
    @patch('recommender.ranking.high_throughput_ranker.FastNewsFetcher.fetch_sentiment')
    def test_top_buys_limit(self, mock_fetch_sentiment):
        """Top buys limited to max_buys."""
        mock_fetch_sentiment.return_value = (0.5, 'positive')
        
        ranker = HighThroughputRanker()
        
        np.random.seed(42)
        ticker_frames = {}
        for i in range(20):
            ticker = f'STOCK{i:02d}.NS'
            prices = 1000 + np.cumsum(np.random.randn(100) * 5 + 2)
            ticker_frames[ticker] = pd.DataFrame({'Close': prices})
        
        result = ranker.rank_stocks(ticker_frames, max_buys=10)
        assert len(result.top_buys) <= 10
    
    @patch('recommender.ranking.high_throughput_ranker.FastNewsFetcher.fetch_sentiment')
    def test_top_sells_strong_only(self, mock_fetch_sentiment):
        """Only strong sells (rank_score < -0.10) included."""
        mock_fetch_sentiment.return_value = (-0.5, 'negative')
        
        ranker = HighThroughputRanker()
        
        np.random.seed(42)
        ticker_frames = {}
        for i in range(10):
            ticker = f'STOCK{i:02d}.NS'
            prices = 1000 + np.cumsum(np.random.randn(100) * 5 - 3)
            ticker_frames[ticker] = pd.DataFrame({'Close': prices})
        
        result = ranker.rank_stocks(ticker_frames, max_sells=10)
        
        for sell in result.top_sells:
            assert sell.rank_score < -0.10
            assert sell.sentiment_class == 'negative'


class TestThroughput:
    """Test throughput meets requirements."""
    
    @patch('recommender.ranking.high_throughput_ranker.FastNewsFetcher.fetch_sentiment')
    def test_throughput_50_per_sec(self, mock_fetch_sentiment):
        """Verify >= 50 stocks/sec throughput."""
        mock_fetch_sentiment.return_value = (0.0, 'neutral')
        
        np.random.seed(42)
        ticker_frames = {}
        for i in range(100):
            ticker = f'TICK{i:03d}.NS'
            prices = 1000 + np.cumsum(np.random.randn(100) * 5)
            ticker_frames[ticker] = pd.DataFrame({'Close': prices})
        
        ranker = HighThroughputRanker()
        
        start = time.time()
        result = ranker.rank_stocks(ticker_frames, max_buys=10, max_sells=10)
        elapsed = time.time() - start
        
        throughput = result.throughput_stocks_per_sec
        assert throughput >= 50, f"Throughput {throughput:.1f} < 50 stocks/sec"
        print(f"  Throughput: {throughput:.1f} stocks/sec")


class TestRankingConsistency:
    """Test ranking consistency and determinism."""
    
    @patch('recommender.ranking.high_throughput_ranker.FastNewsFetcher.fetch_sentiment')
    def test_deterministic_scores(self, mock_fetch_sentiment):
        """Same input should produce same scores (order may vary due to parallel processing)."""
        mock_fetch_sentiment.return_value = (0.2, 'positive')
        
        np.random.seed(42)
        ticker_frames = {}
        for ticker in ['TCS.NS', 'INFY.NS', 'RELIANCE.NS']:
            base = 1000 + hash(ticker) % 1000
            prices = base + np.cumsum(np.random.randn(100) * 5)
            ticker_frames[ticker] = pd.DataFrame({'Close': prices})
        
        ranker = HighThroughputRanker()
        result1 = ranker.rank_stocks(ticker_frames)
        result2 = ranker.rank_stocks(ticker_frames)
        
        # Should have same tickers with same scores
        assert len(result1.top_buys) == len(result2.top_buys)
        
        # Create dict for easier comparison
        scores1 = {s.ticker: s.rank_score for s in result1.top_buys}
        scores2 = {s.ticker: s.rank_score for s in result2.top_buys}
        
        assert set(scores1.keys()) == set(scores2.keys())
        for ticker in scores1:
            assert scores1[ticker] == scores2[ticker], f"Score mismatch for {ticker}: {scores1[ticker]} != {scores2[ticker]}"


class TestConvenienceFunctions:
    """Test module-level convenience functions."""
    
    @patch('recommender.ranking.high_throughput_ranker.FastNewsFetcher.fetch_sentiment')
    def test_rank_for_recommendations(self, mock_fetch_sentiment):
        """Test rank_for_recommendations output format."""
        mock_fetch_sentiment.return_value = (0.3, 'positive')
        
        np.random.seed(42)
        ticker_frames = {}
        for ticker in ['TCS.NS', 'INFY.NS']:
            prices = 1000 + np.cumsum(np.random.randn(100) * 5 + 1)
            ticker_frames[ticker] = pd.DataFrame({'Close': prices})
        
        results = rank_for_recommendations(ticker_frames)
        
        assert isinstance(results, list)
        for r in results:
            assert 'ticker' in r
            assert 'signal' in r
            assert r['signal'] in ['buy', 'sell']
            assert 'price' in r
            assert 'sentiment_score' in r
            assert 'rank_score' in r
    
    def test_create_high_throughput_ranker(self):
        """Test factory function."""
        ranker = create_high_throughput_ranker(max_workers=5)
        assert isinstance(ranker, HighThroughputRanker)
        assert ranker.max_workers == 5


# ============================================================
# RUN SUMMARY
# ============================================================
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])