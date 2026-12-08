from __future__ import annotations

from datetime import datetime, timedelta, timezone

from utils.multilingual_sentiment import (
    select_recent_market_news,
)


NOW = datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc)


def _item(title: str, published) -> dict:
    return {"title": title, "published": published, "link": title}


def test_market_news_drops_articles_older_than_yesterday():
    items = [
        _item("old", "Tue, 23 Apr 2024 10:00:00 GMT"),
        _item("yesterday", "Mon, 30 Nov 2026 09:00:00 GMT"),
        _item("today", "Tue, 01 Dec 2026 13:00:00 GMT"),
    ]

    titles = [item["title"] for item in select_recent_market_news(items, now=NOW)]

    assert titles == ["today", "yesterday"]


def test_market_news_drops_undated_or_unparsable_entries():
    items = [
        _item("no date", ""),
        _item("garbage", "not-a-date"),
        _item("valid", "2026-12-01T12:30:00+00:00"),
    ]

    assert [item["title"] for item in select_recent_market_news(items, now=NOW)] == [
        "valid"
    ]


def test_market_news_reserves_a_share_of_last_hour_headlines():
    older = [
        _item(f"older-{i}", NOW - timedelta(hours=2 + i)) for i in range(10)
    ]
    fresh = [
        _item(f"fresh-{i}", NOW - timedelta(minutes=10 + i)) for i in range(2)
    ]

    selected = select_recent_market_news(
        [*older, *fresh], now=NOW, limit=6, last_hour_share=0.30
    )
    titles = [item["title"] for item in selected]

    # ceil(6 * 0.30) == 2 slots reserved for the last hour.
    assert {"fresh-0", "fresh-1"} <= set(titles)
    assert len(titles) == 6


def test_market_news_is_newest_first_and_respects_limit():
    items = [
        _item("a", "2026-12-01T08:00:00+00:00"),
        _item("b", "2026-12-01T13:40:00+00:00"),
        _item("c", "2026-11-30T22:00:00+00:00"),
    ]

    selected = select_recent_market_news(items, now=NOW, limit=2)

    assert [item["title"] for item in selected] == ["b", "a"]


def test_market_news_quota_falls_back_when_last_hour_is_empty():
    items = [_item(f"yesterday-{i}", NOW - timedelta(hours=6 + i)) for i in range(5)]

    selected = select_recent_market_news(items, now=NOW, limit=3)

    assert len(selected) == 3
    assert all(item["title"].startswith("yesterday") for item in selected)
