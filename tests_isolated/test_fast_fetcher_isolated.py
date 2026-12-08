#!/usr/bin/env python
"""
ISOLATED TEST SUITE: Fast News Fetcher
=======================================
Tests the FastNewsFetcher in isolation with mocked network calls.
Run: python -m pytest tests_isolated/test_fast_fetcher_isolated.py -v
"""

import sys
import time
from unittest.mock import patch, MagicMock, Mock
import pytest

sys.path.insert(0, 'Z:\\Sham_5\\SmartTrader-X')

from recommender.ranking.news.fast_fetcher import (
    FastNewsFetcher,
    get_fast_news_fetcher,
    fetch_sentiment,
    batch_fetch_sentiment,
    get_all_news_count,
    get_news_last_update,
    is_finance_related,
    _fetch_rss_feed,
    _find_news_for_ticker,
    _generate_cache_key,
    _get_cached_news,
    _cache_news,
    RSS_FEEDS,
    FINANCE_KEYWORDS,
    SECTOR_MAPPINGS,
    CACHE_DIR,
    CACHE_TTL,
)


class TestSectorClassification:
    """Test sector classification logic."""
    
    def test_known_tickers(self):
        # Test with the internal _classify_sector if it exists, or sector mapping
        # The current implementation uses ticker name matching in news
        assert 'tcs' in SECTOR_MAPPINGS.get('IT', [])
        assert 'hdfcbank' in SECTOR_MAPPINGS.get('BANKING', [])
        assert 'maruti' in SECTOR_MAPPINGS.get('AUTO', [])
        assert 'reliance' in SECTOR_MAPPINGS.get('ENERGY', [])
    
    def test_sector_mappings_complete(self):
        """Verify all major sectors have mappings."""
        required_sectors = ['IT', 'BANKING', 'ENERGY', 'AUTO', 'PHARMA', 'FMCG', 'METALS']
        for sector in required_sectors:
            assert sector in SECTOR_MAPPINGS
            assert len(SECTOR_MAPPINGS[sector]) > 0


class TestFinanceKeywordFiltering:
    """Test finance keyword filtering."""
    
    def test_positive_finance_keywords(self):
        assert is_finance_related('Company beats earnings expectations')
        assert is_finance_related('Stock surges on strong revenue growth')
        assert is_finance_related('Dividend announced for shareholders')
        assert is_finance_related('Quarterly results beat estimates')
    
    def test_negative_finance_keywords(self):
        assert is_finance_related('Stock plunges on downgrade')
        assert is_finance_related('Losses mount as bear market continues')
        assert is_finance_related('Credit rating downgraded')
    
    def test_non_finance_text(self):
        assert not is_finance_related('Weather forecast for tomorrow')
        assert not is_finance_related('Sports team wins championship')
        assert not is_finance_related('Movie review: latest blockbuster')


class TestCacheOperations:
    """Test cache save/load operations."""
    
    def test_cache_key_generation(self):
        key1 = _generate_cache_key('TCS.NS', 10)
        key2 = _generate_cache_key('TCS.NS', 10)
        key3 = _generate_cache_key('TCS.NS', 11)
        assert key1 == key2  # Same ticker and hour
        assert key1 != key3  # Different hour
        assert len(key1) == 32  # MD5 hash
    
    def test_cache_roundtrip(self):
        import os
        # Clean up any existing cache
        cache_key = _generate_cache_key('TEST.NS', 99)
        cache_file = CACHE_DIR / f"{cache_key}.json"
        if cache_file.exists():
            os.remove(cache_file)
        
        # Test caching
        _cache_news('TEST.NS', 0.5, 'positive')
        cached = _get_cached_news('TEST.NS')
        
        assert cached is not None
        assert cached['sentiment_score'] == 0.5
        assert cached['sentiment_class'] == 'positive'
        
        # Cleanup
        if cache_file.exists():
            os.remove(cache_file)
    
    def test_cache_expiry(self):
        import os
        cache_key = _generate_cache_key('EXPIRY.NS', 99)
        cache_file = CACHE_DIR / f"{cache_key}.json"
        if cache_file.exists():
            os.remove(cache_file)
        
        # Manually create expired cache
        import json
        old_data = {
            'timestamp': time.time() - CACHE_TTL - 100,
            'ticker': 'EXPIRY.NS',
            'sentiment_score': 0.5,
            'sentiment_class': 'positive'
        }
        with open(cache_file, 'w') as f:
            json.dump(old_data, f)
        
        loaded = _get_cached_news('EXPIRY.NS')
        assert loaded is None  # Should be expired
        
        os.remove(cache_file)


class TestRSSFeedFetching:
    """Test RSS feed fetching with mocked responses."""
    
    @patch('feedparser.parse')
    def test_fetch_rss_feed_success(self, mock_parse):
        """Test successful RSS feed parsing."""
        # Mock feedparser response - use dict-like objects since code uses .get()
        mock_entry1 = {
            'title': 'TCS beats earnings expectations',
            'link': 'https://example.com/1',
            'summary': 'TCS reported strong quarterly results',
            'description': ''
        }
        mock_entry2 = {
            'title': 'Stock market rally continues',
            'link': 'https://example.com/2',
            'summary': 'Nifty hits new high',
            'description': ''
        }
        
        mock_feed = Mock()
        mock_feed.entries = [mock_entry1, mock_entry2]
        mock_parse.return_value = mock_feed
        
        results = _fetch_rss_feed('https://news.google.com/rss/test', limit=10)
        
        assert len(results) == 2
        assert results[0]['title'] == 'TCS beats earnings expectations'
        assert 'TCS reported strong' in results[0]['description']
    
    @patch('feedparser.parse')
    def test_fetch_rss_feed_empty(self, mock_parse):
        """Test empty RSS feed."""
        mock_feed = Mock()
        mock_feed.entries = []
        mock_parse.return_value = mock_feed
        
        results = _fetch_rss_feed('https://news.google.com/rss/empty')
        assert results == []
    
    @patch('feedparser.parse')
    def test_fetch_rss_feed_error(self, mock_parse):
        """Test RSS feed fetch error handling."""
        mock_parse.side_effect = Exception("Network error")
        
        results = _fetch_rss_feed('https://news.google.com/rss/error')
        assert results == []


class TestNewsMatching:
    """Test ticker news matching."""
    
    def test_find_news_for_ticker(self):
        news_items = [
            {'title': 'TCS beats earnings', 'description': 'Tata Consultancy Services reports strong Q3'},
            {'title': 'INFY announces buyback', 'description': 'Infosys to buyback shares'},
            {'title': 'Market rally continues', 'description': 'Nifty hits new high'},
            {'title': 'TCS stock surges', 'description': 'TCS shares up 5% today'},
        ]
        
        tcs_news = _find_news_for_ticker(news_items, 'TCS.NS')
        assert len(tcs_news) == 2
        assert all('TCS' in n['title'] or 'tcs' in n['title'].lower() for n in tcs_news)
    
    def test_find_news_no_match(self):
        news_items = [
            {'title': 'INFY announces buyback', 'description': 'Infosys to buyback shares'},
        ]
        tcs_news = _find_news_for_ticker(news_items, 'TCS.NS')
        assert len(tcs_news) == 0


class TestFastNewsFetcher:
    """Test FastNewsFetcher class."""
    
    def test_initialization(self):
        fetcher = FastNewsFetcher()
        assert fetcher is not None
        assert hasattr(fetcher, '_session')
        assert hasattr(fetcher, '_rss_cache')
        assert hasattr(fetcher, '_rss_cache_lock')
    
    @patch('recommender.ranking.news.fast_fetcher._fetch_rss_feed')
    def test_fetch_sentiment_cached(self, mock_fetch_rss):
        """Test cached sentiment fetch."""
        # Pre-populate cache
        _cache_news('TCS.NS', 0.5, 'positive')
        
        fetcher = FastNewsFetcher()
        score, cls = fetcher.fetch_sentiment('TCS.NS')
        
        assert score == 0.5
        assert cls == 'positive'
        # RSS should not be called when cached
        mock_fetch_rss.assert_not_called()
    
    @patch('recommender.ranking.news.fast_fetcher._fetch_rss_feed')
    def test_fetch_sentiment_rss(self, mock_fetch_rss):
        """Test RSS-based sentiment fetch."""
        mock_fetch_rss.return_value = [
            {'title': 'TCS beats earnings', 'link': 'http://example.com/1', 'source': 'ET', 'description': 'Strong quarterly results'},
            {'title': 'TCS announces dividend', 'link': 'http://example.com/2', 'source': 'BS', 'description': 'Dividend declared'},
        ]
        
        fetcher = FastNewsFetcher()
        score, cls = fetcher.fetch_sentiment('TCS.NS')
        
        # Should get some sentiment
        assert -1 <= score <= 1
        assert cls in ['positive', 'neutral', 'negative']
    
    def test_get_current_news_count(self):
        fetcher = FastNewsFetcher()
        count = fetcher.get_current_news_count()
        assert isinstance(count, int)
        assert count >= 0


class TestConvenienceFunctions:
    """Test module-level convenience functions."""
    
    @patch('recommender.ranking.news.fast_fetcher._fetch_rss_feed')
    def test_fetch_sentiment_function(self, mock_fetch_rss):
        """Test fetch_sentiment convenience function."""
        mock_fetch_rss.return_value = [
            {'title': 'Test news', 'link': 'http://example.com', 'source': 'Test', 'description': 'Test description'},
        ]
        
        score, cls = fetch_sentiment('TCS.NS')
        assert -1 <= score <= 1
        assert cls in ['positive', 'neutral', 'negative']
    
    @patch('recommender.ranking.news.fast_fetcher._fetch_rss_feed')
    def test_batch_fetch_sentiment(self, mock_fetch_rss):
        """Test batch sentiment fetching."""
        mock_fetch_rss.return_value = [
            {'title': 'Test news', 'link': 'http://example.com', 'source': 'Test', 'description': 'Test'},
        ]
        
        tickers = ['TCS.NS', 'INFY.NS', 'RELIANCE.NS']
        results = batch_fetch_sentiment(tickers)
        
        assert len(results) == 3
        for ticker in tickers:
            assert ticker in results
            score, cls = results[ticker]
            assert -1 <= score <= 1
            assert cls in ['positive', 'neutral', 'negative']
    
    def test_get_all_news_count_function(self):
        count = get_all_news_count()
        assert isinstance(count, int)
        assert count >= 0
    
    def test_get_news_last_update_function(self):
        last_update = get_news_last_update()
        assert last_update is None or isinstance(last_update, float)


class TestThroughput:
    """Test throughput meets requirements."""
    
    @patch('recommender.ranking.news.fast_fetcher._fetch_rss_feed')
    def test_throughput_50_per_sec(self, mock_fetch_rss):
        """Verify >= 50 tickers/sec throughput."""
        mock_fetch_rss.return_value = [
            {'title': 'Test news', 'link': 'http://example.com', 'source': 'Test', 'description': 'Test'},
        ]
        
        tickers = [f'TICK{i:03d}.NS' for i in range(100)]
        
        start = time.time()
        results = batch_fetch_sentiment(tickers)
        elapsed = time.time() - start
        
        throughput = len(tickers) / elapsed
        assert throughput >= 50, f"Throughput {throughput:.1f} < 50 tickers/sec"
        print(f"  Throughput: {throughput:.1f} tickers/sec")


class TestFeedConfiguration:
    """Test RSS feed configuration."""
    
    def test_rss_feeds_defined(self):
        assert len(RSS_FEEDS) > 0
        for url in RSS_FEEDS:
            assert url.startswith('http')
            assert 'rss' in url or 'news' in url


# ============================================================
# RUN SUMMARY
# ============================================================
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])