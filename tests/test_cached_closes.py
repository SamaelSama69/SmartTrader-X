"""The build-path read must serve stale-free frames and stay fast on rebuilds."""
from __future__ import annotations

import pandas as pd
import pytest

from recommender import data
from recommender.price_store import PriceStore


@pytest.fixture()
def store(tmp_path, monkeypatch):
    path = tmp_path / "prices.sqlite3"
    monkeypatch.setenv("SMARTTRADER_PRICE_DB", str(path))
    return PriceStore(path)


def _frame(values):
    return pd.DataFrame(
        {"Close": values},
        index=pd.date_range("2026-06-01", periods=len(values), freq="D"),
    )


def test_fetch_cached_closes_reads_the_window(store):
    store.merge_many({"AAA.NS": _frame([1.0] * 70)})
    frames = data.fetch_cached_closes(["AAA"])
    assert "AAA.NS" in frames
    assert frames["AAA.NS"]["Close"].iloc[-1] == 1.0


def test_fetch_cached_closes_invalidates_after_a_merge(store):
    store.merge_many({"AAA.NS": _frame([1.0] * 70)})
    first = data.fetch_cached_closes(["AAA"])
    assert first["AAA.NS"]["Close"].iloc[-1] == 1.0

    store.merge_many({"AAA.NS": _frame([2.0] * 70)})
    second = data.fetch_cached_closes(["AAA"])
    assert second["AAA.NS"]["Close"].iloc[-1] == 2.0, "stale memo survived a merge"


def test_fetch_cached_closes_returns_a_private_dict(store):
    store.merge_many({"AAA.NS": _frame([1.0] * 70)})
    frames = data.fetch_cached_closes(["AAA"])
    frames.pop("AAA.NS")
    assert "AAA.NS" in data.fetch_cached_closes(["AAA"]), "caller mutated the memo"
