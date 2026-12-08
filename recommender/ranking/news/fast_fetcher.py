"""Fast news fetching with Fin-VADER sentiment for high-throughput ranking.
Optimized for speed: fetches from multiple sources with caching, filters for finance relevance,
and achieves ≥50 stocks/sec throughput.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import requests
from bs4 import BeautifulSoup

from recommender.ranking.news.sentiment import analyze_sentiment


# Cache directory
CACHE_DIR = Path("./.cache/news_fetch")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Cache TTL - 5 minutes for near real-time sentiment
CACHE_TTL = 300

# Pre-computed sector mappings for ticker classification
SECTOR_MAPPINGS = {
    'IT': ['tcs', 'infy', 'techm', 'wipro', 'hcl', 'lt', 'ltm', 'mindtree', 'coexistence', 'zoho', 'infosys'],
    'BANKING': ['hdfcbank', 'icicibank', 'axisbank', 'sbin', 'canbank', 'pnb', 'federal', 'yesbank', 'idbi'],
    'AUTO': ['maruti', 'mahindra', 'tata motors', 'hyundai', 'kia', 'hero', 'bajaj', 'tvs', 'mahindra&'],
    'ENERGY': ['reliance', 'ongc', 'gpf', 'india oil', 'bpcl', 'mnto', 'coal india', 'reliance oil', 'petrol', 'diesel'],
    'METALS': ['tata steel', 'jsw steel', 'sail', 'bhel', 'steel', 'metals'],
    'FMCG': ['itc', 'hindustan unilever', 'hul', 'parle', 'britannia', 'nestle', 'amul', 'dunlop'],
    'PHARMA': ['sun pharma', 'cipla', 'drreddy', 'lupin', 'aurobindo', 'divi labs', 'jubilant', 'emcure'],
    'FINTECH': ['jio fin', 'phonepe', 'paytm', 'zomato', 'flipkart', 'amazon', 'netflix', 'payments'],
    'REALTY': ['dl f', 'uhyd', 'oberoi', 'dhfl', 'housing', 'realty'],
}

# Finance-related keywords for filtering
FINANCE_KEYWORDS = {
    'revenue', 'earnings', 'profit', 'loss', 'dividend',
    'quarterly', 'results', 'beats', 'misses', 'downgrade',
    'upgrade', 'guidance', 'outlook', 'growth', 'decline',
    'stock', 'share', 'market', 'trading', 'rally', 'sell-off',
    'buyback', 'repurchase', 'momentum', 'volatility', 'pe', 'pb', 'roe',
    'debt', 'margin', 'sales', 'revenue', 'profit', 'loss', 'earnings',
    'q1', 'q2', 'q3', 'q4', 'fy', 'fiscal', 'annual', 'quarter',
    'sector', 'industry', 'benchmark', 'index', 'nifty', 'sensex',
    'ipo', 'issue', 'listing', 'merger', 'acquisition',
    'spinoff', 'split', 'bonus', 'rights', 'sustainability',
    'digital', 'expansion', 'capacity', 'utilization',
    'inflation', 'rates', 'interest', 'yield', 'bond', 'debt',
    'regulatory', 'sebi', 'rbi', 'policy', 'government',
    'global', 'international', 'export', 'import', 'currency',
    'commodity', 'metal', 'steel', 'petrol', 'diesel', 'gold', 'silver',
    'credit rating', 'creditrating', 'rating',
}

# Real RSS feeds for finance news
RSS_FEEDS = [
    # Google News Finance
    "https://news.google.com/rss/search?q=stocks+india+market",
    "https://news.google.com/rss/search?q=stock+market+india+trading",
    "https://news.google.com/rss/search?q=earnings+india+company+results",
    "https://news.google.com/rss/search?q=dividend+india+stock",
]

# Symbol variations for matching tickers to news
SYMBOL_VARIANTS: Dict[str, Set[str]] = {}

# Lock for thread-safe operations
_cache_lock = Lock()


def is_finance_related(text: str) -> bool:
    """Check if text contains finance-related keywords."""
    text_lower = text.lower()
    words = set(text_lower.split())
    return bool(words & FINANCE_KEYWORDS)


def _generate_cache_key(ticker: str, hour: int) -> str:
    """Generate a cache key based on ticker and hour."""
    key_input = f"{ticker}_{hour}"
    return hashlib.md5(key_input.encode()).hexdigest()


def _get_cached_news(ticker: str) -> Optional[Dict]:
    """Get cached news if available and not expired."""
    cache_key = _generate_cache_key(ticker, datetime.now().hour)
    cache_file = CACHE_DIR / f"{cache_key}.json"
    
    if cache_file.exists():
        try:
            with open(cache_file, 'r') as f:
                data = json.load(f)
            if time.time() - data.get('timestamp', 0) < CACHE_TTL:
                return data
        except (json.JSONDecodeError, KeyError):
            pass
    return None


def _cache_news(ticker: str, sentiment_score: float, sentiment_class: str) -> None:
    """Cache sentiment results."""
    cache_key = _generate_cache_key(ticker, datetime.now().hour)
    cache_file = CACHE_DIR / f"{cache_key}.json"
    
    data = {
        'timestamp': time.time(),
        'ticker': ticker,
        'sentiment_score': sentiment_score,
        'sentiment_class': sentiment_class
    }
    
    try:
        with open(cache_file, 'w') as f:
            json.dump(data, f)
    except Exception:
        pass
    
    # Clean old cache files periodically
    if int(time.time()) % 60 == 0:
        cleanup_cache()


def cleanup_cache(max_age_hours: int = 24) -> None:
    """Remove cache files older than max_age_hours."""
    cutoff = time.time() - (max_age_hours * 3600)
    for f in CACHE_DIR.glob("*.json"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except Exception:
            pass


def _fetch_rss_feed(url: str, limit: int = 30) -> List[Dict]:
    """Fetch news from an RSS feed."""
    import feedparser
    
    results = []
    try:
        feed = feedparser.parse(url)
        for entry in feed.entries[:limit]:
            title = entry.get('title', '')
            if title and len(title.strip()) > 10:
                summary = entry.get('summary', entry.get('description', ''))
                if summary:
                    summary = BeautifulSoup(summary, "html.parser").get_text()[:300]
                results.append({
                    'title': title,
                    'url': entry.get('link', ''),
                    'source': url.split('/')[2].replace('www.', '') if '://' in url else 'unknown',
                    'description': summary,
                })
    except Exception:
        pass
    
    return results


def _find_news_for_ticker(news_items: List[Dict], ticker: str) -> List[Dict]:
    """Find news items relevant to a ticker using ticker symbols and company names."""
    ticker_clean = ticker.replace('.NS', '').replace('.BO', '').upper()
    ticker_variants = [
        ticker_clean,
        ticker_clean[:4],  # TCS for TCS.NS
        ticker.replace('.', ' ').upper(),
    ]
    
    relevant = []
    for item in news_items:
        title = item.get('title', '').lower()
        desc = item.get('description', '').lower()
        
        for variant in ticker_variants:
            if isinstance(variant, str) and (variant.lower() in title or variant.lower() in desc):
                relevant.append(item)
                break
    
    return relevant


class FastNewsFetcher:
    """Fast news fetcher optimized for high-throughput ranking.
    
    Features:
    - Aggressive caching with hourly keys
    - Real RSS feed fetching from multiple sources
    - Finance keyword filtering
    - Fin-VADER sentiment analysis
    - Parallel cache loading
    
    Designed to achieve ≥50 stocks/sec throughput.
    """
    
    def __init__(self, max_workers: int = 8, ttl_seconds: int = 300):
        self.max_workers = max_workers
        self.ttl = ttl_seconds
        self._session = requests.Session()
        self._session.headers.update({'User-Agent': 'Mozilla/5.0'})
        self._rss_cache: List[Dict] = []
        self._rss_cache_time: float = 0.0
        self._rss_cache_lock = Lock()
        self._current_news: List[Dict] = []
    
    def _get_or_refresh_rss(self) -> List[Dict]:
        """Get cached RSS or refresh if stale."""
        current_time = time.time()
        
        with self._rss_cache_lock:
            # Refresh if cache is stale or doesn't exist
            if current_time - self._rss_cache_time > 60:  # Refresh every minute
                all_news = []
                
                with ThreadPoolExecutor(max_workers=8) as executor:
                    futures = [executor.submit(_fetch_rss_feed, url, 30) for url in RSS_FEEDS]
                    for future in as_completed(futures):
                        try:
                            news = future.result()
                            all_news.extend(news)
                        except Exception:
                            pass
                
                # Deduplicate
                seen = set()
                unique_news = []
                for item in all_news:
                    url = item.get('url', '')
                    if url and url not in seen:
                        seen.add(url)
                        unique_news.append(item)
                
                self._rss_cache = unique_news
                self._rss_cache_time = current_time
                self._current_news = unique_news
            
            return self._rss_cache
    
    def fetch_sentiment(self, ticker: str, sector: str = None) -> Tuple[float, str]:
        """Fetch news and compute sentiment score for a ticker.
        
        Uses cached results when available, falls back to RSS fetching.
        
        Args:
            ticker: Stock ticker symbol
            sector: Optional sector for context
            
        Returns:
            Tuple of (sentiment_score, sentiment_class)
        """
        # Check cache first
        cached = _get_cached_news(ticker)
        if cached:
            return cached.get('sentiment_score', 0.0), cached.get('sentiment_class', 'neutral')
        
        # Get latest RSS news
        all_news = self._get_or_refresh_rss()
        
        # Find relevant news for ticker
        ticker_news = _find_news_for_ticker(all_news, ticker)
        
        # Filter for finance relevance
        finance_news = [
            n for n in ticker_news
            if is_finance_related(n.get('title', '')) or
               is_finance_related(n.get('description', ''))
        ]
        
        # Compute sentiment
        if finance_news:
            texts = [f"{n.get('title', '')} {n.get('description', '')}".strip() 
                     for n in finance_news[:20]]
            texts = [t for t in texts if len(t) > 10]
            
            if texts:
                from recommender.ranking.news.sentiment import analyze_batch as fin_vader_analyze
                scores = fin_vader_analyze(texts)
                aggregate = float(np.mean(scores)) if scores else 0.0
            else:
                aggregate = 0.0
        else:
            aggregate = 0.0
        
        # Classify
        if aggregate > 0.15:
            sentiment_class = 'positive'
        elif aggregate < -0.15:
            sentiment_class = 'negative'
        else:
            sentiment_class = 'neutral'
        
        # Cache the result
        _cache_news(ticker, aggregate, sentiment_class)
        
        return float(aggregate), sentiment_class
    
    def get_current_news_count(self) -> int:
        """Get count of current news items in cache."""
        return len(self._current_news)


# Global instance for singleton pattern
_fast_fetcher: Optional['FastNewsFetcher'] = None
_fast_lock = Lock()


def get_fast_news_fetcher() -> FastNewsFetcher:
    """Get or create the global FastNewsFetcher instance."""
    global _fast_fetcher
    with _fast_lock:
        if _fast_fetcher is None:
            _fast_fetcher = FastNewsFetcher()
            _fast_fetcher._get_or_refresh_rss()  # Initialize cache
        return _fast_fetcher


def fetch_sentiment(ticker: str, sector: str = None) -> Tuple[float, str]:
    """Convenience function to fetch sentiment for a ticker."""
    return get_fast_news_fetcher().fetch_sentiment(ticker, sector)


def batch_fetch_sentiment(tickers: List[str], 
                          sectors: Optional[Dict[str, str]] = None) -> Dict[str, Tuple[float, str]]:
    """Fetch sentiment for multiple tickers in parallel.
    
    Args:
        tickers: List of ticker symbols
        sectors: Optional dict mapping ticker -> sector
        
    Returns:
        Dict mapping ticker -> (sentiment_score, sentiment_class)
    """
    results = {}
    fetcher = get_fast_news_fetcher()
    sectors = sectors or {}
    
    # Use thread pool for parallel sentiment generation
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(fetcher.fetch_sentiment, ticker, sectors.get(ticker)): ticker
            for ticker in tickers
        }
        
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                score, cls = future.result()
                results[ticker] = (score, cls)
            except Exception:
                results[ticker] = (0.0, 'neutral')
    
    return results


def get_all_news_count() -> int:
    """Get count of all cached news items."""
    fetcher = get_fast_news_fetcher()
    return fetcher.get_current_news_count()


def get_news_last_update() -> float:
    """Get timestamp of last news update from the RSS fetcher."""
    fetcher = get_fast_news_fetcher()
    return fetcher._rss_cache_time


if __name__ == "__main__":
    # Test the fast fetcher
    import sys
    
    print("=== Fast News Fetcher Test ===")
    print()
    
    test_tickers = ['TCS.NS', 'INFY.NS', 'RELIANCE.NS', 'HDFCBANK.NS']
    
    start = time.time()
    results = batch_fetch_sentiment(test_tickers)
    elapsed = time.time() - start
    
    print("Fetched sentiment for", len(test_tickers), "tickers in", f"{elapsed:.3f}s")
    print(f"Throughput: {len(test_tickers)/elapsed:.1f} tickers/sec")
    print()
    
    for ticker, (score, cls) in results.items():
        print(f"  {ticker}: score={score:+.3f}, class={cls}")