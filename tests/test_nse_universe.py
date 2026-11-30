from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from recommender.data import (
    NSE_EQUITY_MASTER_URL,
    fetch_closes,
    fetch_incremental_closes,
    load_nse_equity_universe,
    recommendation_tickers,
)


class _Response:
    status_code = 200

    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self):
        return None


class _Session:
    def __init__(self, text: str | None = None, error: Exception | None = None):
        self.text = text
        self.error = error
        self.urls: list[str] = []

    def get(self, url: str, **kwargs):
        self.urls.append(url)
        if self.error:
            raise self.error
        return _Response(self.text or "")


def test_nse_master_loads_current_cash_equity_symbols_and_caches_them(tmp_path):
    csv = (
        "SYMBOL,NAME OF COMPANY, SERIES, ISIN NUMBER\n"
        "ALPHA,Alpha Ltd,EQ,INE000A01000\n"
        "BETA,Beta Ltd,BE,INE000B01000\n"
        "GAMMA,Gamma Ltd,BZ,INE000C01000\n"
        "FUND,Fund ETF,MF,INF000D01000\n"
        "ALPHA,Alpha Ltd,EQ,INE000A01000\n"
    )
    session = _Session(csv)
    cache_path = tmp_path / "universe.json"

    result = load_nse_equity_universe(
        cache_path=cache_path,
        session=session,
        now=datetime(2026, 11, 26, tzinfo=timezone.utc),
    )

    assert result.symbols == ("ALPHA.NS", "BETA.NS", "GAMMA.NS")
    assert result.listed_equity_count == 3
    assert result.series_counts == {"BE": 1, "BZ": 1, "EQ": 1}
    assert result.stale is False
    assert session.urls == [NSE_EQUITY_MASTER_URL]
    assert json.loads(cache_path.read_text(encoding="utf-8"))["symbols"] == list(result.symbols)

    cached = load_nse_equity_universe(
        cache_path=cache_path,
        session=_Session(error=AssertionError("fresh cache should avoid a request")),
        now=datetime(2026, 11, 26, 1, tzinfo=timezone.utc),
    )
    assert cached.symbols == result.symbols
    assert cached.fetched_at == result.fetched_at


def test_nse_master_falls_back_to_stale_cache_when_source_is_unavailable(tmp_path):
    csv = "SYMBOL,NAME OF COMPANY, SERIES\nALPHA,Alpha Ltd,EQ\n"
    cache_path = tmp_path / "universe.json"
    first = load_nse_equity_universe(
        cache_path=cache_path,
        session=_Session(csv),
        now=datetime(2026, 11, 20, tzinfo=timezone.utc),
    )
    stale = load_nse_equity_universe(
        cache_path=cache_path,
        session=_Session(error=OSError("offline")),
        now=datetime(2026, 11, 26, tzinfo=timezone.utc),
    )
    assert stale.symbols == first.symbols
    assert stale.stale is True
    assert stale.fetched_at == first.fetched_at


def test_default_recommendation_universe_is_curated_and_full_option_uses_all_listings():
    listed = ("RELIANCE.NS", "TCS.NS", "RARECO.NS")

    assert recommendation_tickers(listed) == [
        "RELIANCE.NS",
        "TCS.NS",
    ]
    assert recommendation_tickers(listed, full_market=True) == list(listed)


def test_yahoo_price_download_is_batched_and_reports_progress(monkeypatch):
    import yfinance as yf

    requested_batches = []

    def download(symbols, **kwargs):
        requested_batches.append(list(symbols))
        dates = pd.date_range("2026-01-01", periods=2)
        return pd.concat(
            {
                symbol: pd.DataFrame({"Close": [100.0, 101.0]}, index=dates)
                for symbol in symbols
            },
            axis=1,
        )

    monkeypatch.setattr(yf, "download", download)
    progress = []
    frames = fetch_closes(
        ["AAA", "BBB", "CCC", "DDD", "EEE"],
        batch_size=2,
        on_progress=lambda done, total: progress.append((done, total)),
    )

    assert sorted(requested_batches) == sorted([
        ["AAA.NS", "BBB.NS"],
        ["CCC.NS", "DDD.NS"],
        ["EEE.NS"],
    ], key=lambda batch: batch[0])
    assert sorted(frames) == ["AAA.NS", "BBB.NS", "CCC.NS", "DDD.NS", "EEE.NS"]
    assert progress == [(1, 3), (2, 3), (3, 3)]


def test_incremental_history_starts_two_years_then_resumes_from_cached_last_date(tmp_path, monkeypatch):
    from recommender import price_store as price_store_module

    monkeypatch.setattr(
        price_store_module, "DEFAULT_DB_PATH", tmp_path / "temp-prices.sqlite3"
    )
    calls = []
    dates = pd.date_range("2024-01-01", periods=3, freq="B")

    def downloader(tickers, start, end):
        calls.append((tuple(tickers), start, end))
        if len(calls) == 1:
            index = dates[:2]
        else:
            index = dates[1:]
        return {
            ticker: pd.DataFrame({"Close": range(10, 10 + len(index))}, index=index)
            for ticker in tickers
        }

    first = fetch_incremental_closes(
        ["AAA.NS"], downloader=downloader,
        today=pd.Timestamp("2024-01-03").date(),
    )
    second = fetch_incremental_closes(
        ["AAA.NS"], downloader=downloader,
        today=pd.Timestamp("2024-01-03").date(),
    )

    assert calls[0][1] == "2022-01-03"
    assert calls[1][1] == "2024-01-02"
    assert len(first["AAA.NS"]) == 2
    assert len(second["AAA.NS"]) == 3
    assert not second["AAA.NS"].index.has_duplicates
    assert len(calls) == 2
