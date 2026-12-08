"""Financial sentiment analysis module using Fin-VADER.

Provides fast cached sentiment for high-throughput ranking with real RSS feed fetching.
"""

from recommender.ranking.news.sentiment import (
    analyze_sentiment,
    analyze_batch,
    classify,
    preprocess_financial_text,
    finance_lexicon,
)

from recommender.ranking.news.fast_fetcher import (
    FastNewsFetcher,
    fetch_sentiment,
    batch_fetch_sentiment,
    get_fast_news_fetcher,
    get_all_news_count,
    get_news_last_update,
)

__all__ = [
    # Core sentiment analysis
    'analyze_sentiment',
    'analyze_batch',
    'classify',
    'preprocess_financial_text',
    'finance_lexicon',
    # Fast news fetching (real RSS feeds with caching)
    'FastNewsFetcher',
    'fetch_sentiment',
    'batch_fetch_sentiment',
    'get_fast_news_fetcher',
    'get_all_news_count',
    'get_news_last_update',
]