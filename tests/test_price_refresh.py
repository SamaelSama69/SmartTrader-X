from __future__ import annotations

import os
import threading
import time
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from recommender import refresh
from recommender.data import (
    IST,
    fetch_closes,
    fetch_incremental_closes,
    latest_completed_session,
)
from recommender.price_store import PriceStore


def _write_cache(path, last_day: date, closes=(10.0, 11.0, 12.0)) -> None:
    index = pd.bdate_range(end=pd.Timestamp(last_day), periods=len(closes))
    pd.DataFrame({"Close": closes}, index=index).to_csv(path)


def _updates(tickers, start, end):
    index = pd.bdate_range(end=pd.Timestamp("2024-01-03"), periods=2)
    return {
        ticker: pd.DataFrame({"Close": [100.0, 101.0]}, index=index)
        for ticker in tickers
    }


def test_latest_completed_session_waits_for_the_close_and_skips_weekends():
    assert latest_completed_session(datetime(2024, 1, 3, 8, 0, tzinfo=IST)) == date(2024, 1, 2)
    assert latest_completed_session(datetime(2024, 1, 3, 9, 30, tzinfo=IST)) == date(2024, 1, 2)
    assert latest_completed_session(datetime(2024, 1, 3, 10, 0, tzinfo=IST)) == date(2024, 1, 2)
    assert latest_completed_session(datetime(2024, 1, 3, 16, 30, tzinfo=IST)) == date(2024, 1, 3)
    assert latest_completed_session(datetime(2024, 1, 6, 12, 0, tzinfo=IST)) == date(2024, 1, 5)
    assert latest_completed_session(date(2024, 1, 3)) == date(2024, 1, 3)


def test_today_date_argument_means_session_is_completed_for_incremental_fetch(
    monkeypatch, tmp_path
):
    from recommender import price_store

    monkeypatch.setattr(
        price_store, "DEFAULT_DB_PATH", tmp_path / "today-session.sqlite3"
    )
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)
    store = PriceStore(tmp_path / "today-session.sqlite3")
    store.merge(
        "ABSLAMC.NS",
        pd.DataFrame(
            {"Close": [964.65]},
            index=pd.DatetimeIndex(["2026-11-30"]),
        ),
    )
    calls = []

    def downloader(tickers, start, end):
        calls.append((start, end))
        return {
            ticker: pd.DataFrame(
                {"Close": [945.0]},
                index=pd.DatetimeIndex(["2026-12-01"]),
            )
            for ticker in tickers
        }

    frames = fetch_incremental_closes(
        ["ABSLAMC.NS"], downloader=downloader, today=date(2026, 12, 1)
    )
    assert calls == [("2026-11-30", "2026-12-02")]
    assert frames["ABSLAMC.NS"]["Close"].iloc[-1] == pytest.approx(945.0)


def test_fresh_cache_is_returned_without_a_download(tmp_path, monkeypatch):
    from recommender import price_store

    monkeypatch.setattr(price_store, "DEFAULT_DB_PATH", tmp_path / "prices.sqlite3")
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)
    monkeypatch.setattr("recommender.data.PRICE_CACHE_RETRY_SECONDS", 0)
    store = PriceStore(tmp_path / "prices.sqlite3")
    store.merge("AAA.NS", pd.DataFrame(
        {"Close": [10.0, 11.0, 12.0]},
        index=pd.bdate_range(end="2024-01-03", periods=3),
    ))

    def must_not_run(*args, **kwargs):
        raise AssertionError("fresh cache should not hit the network")

    frames = fetch_incremental_closes(
        ["AAA"], downloader=must_not_run,
        today=date(2024, 1, 3),
    )

    assert list(frames) == ["AAA.NS"]
    assert len(frames["AAA.NS"]) == 3


def test_stale_cache_requests_only_the_missing_dates(tmp_path, monkeypatch):
    from recommender import price_store

    monkeypatch.setattr(price_store, "DEFAULT_DB_PATH", tmp_path / "prices.sqlite3")
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)
    PriceStore(tmp_path / "prices.sqlite3").merge(
        "AAA.NS",
        pd.DataFrame(
            {"Close": [10.0, 11.0]},
            index=pd.bdate_range(end="2024-01-02", periods=2),
        ),
    )
    calls = []

    def downloader(tickers, start, end):
        calls.append((tuple(tickers), start, end))
        return _updates(tickers, start, end)

    frames = fetch_incremental_closes(
        ["AAA"], downloader=downloader,
        today=date(2024, 1, 3),
    )

    assert calls == [(("AAA.NS",), "2024-01-02", "2024-01-04")]
    assert not frames["AAA.NS"].index.has_duplicates
    assert frames["AAA.NS"].index.max().date() == date(2024, 1, 3)


def test_retry_guard_throttles_a_just_attempted_stale_symbol(monkeypatch, tmp_path):
    from recommender import price_store

    monkeypatch.setattr(price_store, "DEFAULT_DB_PATH", tmp_path / "prices.sqlite3")
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)
    monkeypatch.setattr("recommender.data.PRICE_CACHE_RETRY_SECONDS", 0)
    store = PriceStore(tmp_path / "prices.sqlite3")
    store.merge("AAA.NS", pd.DataFrame(
        {"Close": [10.0, 11.0]},
        index=pd.bdate_range(end="2024-01-02", periods=2),
    ))
    store.mark_attempt("AAA.NS", error="rate limited")
    calls = []

    def downloader(tickers, start, end):
        calls.append(tickers)
        return _updates(tickers, start, end)

    fetch_incremental_closes(
        ["AAA"], downloader=downloader,
        today=date(2024, 1, 3), min_retry_seconds=600,
    )
    assert calls == []

    fetch_incremental_closes(
        ["AAA"], downloader=downloader,
        today=date(2024, 1, 3), min_retry_seconds=0,
    )
    assert calls == [["AAA.NS"]]


def test_new_symbol_attempt_is_also_throttled_after_empty_yahoo_response(monkeypatch, tmp_path):
    from recommender import price_store

    monkeypatch.setattr(price_store, "DEFAULT_DB_PATH", tmp_path / "prices.sqlite3")
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)
    monkeypatch.setattr("recommender.data.PRICE_CACHE_RETRY_SECONDS", 0)
    calls = []
    class EmptySecondUse:
        def __call__(self, tickers, start, end):
            calls.append(list(tickers))
            return {}

    empty_response = EmptySecondUse()

    fetch_incremental_closes(
        ["AAA"], downloader=empty_response, today=date(2024, 1, 3),
        min_retry_seconds=600,
    )
    fetch_incremental_closes(
        ["AAA"], downloader=empty_response, today=date(2024, 1, 3),
        min_retry_seconds=600,
    )

    assert calls == [["AAA.NS"]]


def test_price_history_download_requests_unadjusted_close(monkeypatch):
    import yfinance as yf
    from recommender.data import _download_history_batch

    observed = {}

    def download(tickers, **kwargs):
        observed.update(kwargs)
        return pd.DataFrame(
            {"Close": [964.65], "Adj Close": [951.0]},
            index=pd.DatetimeIndex(["2026-11-30"]),
        )

    monkeypatch.setattr(yf, "download", download)
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)

    frames = _download_history_batch(
        ["ABSLAMC.NS"], "2026-11-29", "2026-12-02"
    )

    assert observed["auto_adjust"] is False
    assert frames["ABSLAMC.NS"]["Close"].iloc[-1] == pytest.approx(951.0)


def test_incremental_history_download_defaults_to_unadjusted_ohlcv(
    monkeypatch, tmp_path
):
    from recommender import price_store

    monkeypatch.setattr(
        price_store, "DEFAULT_DB_PATH", tmp_path / "unadjusted.sqlite3"
    )
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)
    captured = {}

    def downloader(tickers, start, end):
        captured["start"] = start
        return {
            ticker: pd.DataFrame(
                {"Close": [100.0, 964.65]},
                index=pd.to_datetime(["2026-11-27", "2026-11-30"]),
            )
            for ticker in tickers
        }

    frames = fetch_incremental_closes(
        ["ABSLAMC.NS"],
        downloader=downloader,
        today=date(2026, 11, 30),
    )
    assert frames["ABSLAMC.NS"]["Close"].iloc[-1] == pytest.approx(964.65)


def test_sqlite_price_store_merges_history_and_exposes_refresh_metadata(tmp_path):
    store = PriceStore(tmp_path / "prices.sqlite3")
    dates = pd.date_range("2024-01-01", periods=3, freq="B")
    first = pd.DataFrame(
        {
            "Open": [9.0, 10.0, 11.0],
            "High": [11.0, 12.0, 13.0],
            "Low": [8.0, 9.0, 10.0],
            "Close": [10.0, 11.0, 12.0],
            "Volume": [100.0, 110.0, 120.0],
        },
        index=dates,
    )
    assert store.merge("AAA.NS", first) == 3

    correction = pd.DataFrame(
        {"Close": [12.5, 13.0], "Volume": [125.0, 130.0]},
        index=dates[-2:],
    )
    assert store.merge("AAA.NS", correction) == 2
    stored = store.get_many(["AAA.NS"])["AAA.NS"]
    assert len(stored) == 3
    assert stored.loc[dates[1], "Close"] == 12.5
    assert stored.loc[dates[2], "Close"] == 13.0
    metadata = store.refresh_metadata(["AAA.NS"])["AAA.NS"]
    assert metadata["last_session_date"] == dates[-1].date().isoformat()
    assert metadata["last_success_at"] is not None


def test_incremental_read_returns_all_persisted_history_but_queries_tail(tmp_path):
    store = PriceStore(tmp_path / "prices.sqlite3")
    dates = pd.bdate_range("2022-01-03", periods=400)
    store.merge(
        "AAA.NS",
        pd.DataFrame({"Close": range(1, len(dates) + 1)}, index=dates),
    )

    tail = store.read_since(
        ["AAA.NS"], {"AAA.NS": dates[-3].date().isoformat()}
    )
    assert len(tail["AAA.NS"]) == 3
    full = store.get_many(["AAA.NS"])
    assert len(full["AAA.NS"]) == 400


def test_incremental_fetch_uses_sqlite_and_skips_next_download(monkeypatch, tmp_path):
    db = tmp_path / "prices.sqlite3"
    from recommender import price_store

    monkeypatch.setattr(price_store, "DEFAULT_DB_PATH", db)
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)
    now = pd.Timestamp("2024-01-03").date()
    calls = []

    def downloader(tickers, start, end):
        calls.append((list(tickers), start, end))
        index = pd.bdate_range("2024-01-01", periods=3)
        return {
            ticker: pd.DataFrame(
                {
                    "Open": [9.0, 10.0, 11.0],
                    "High": [11.0, 12.0, 13.0],
                    "Low": [8.0, 9.0, 10.0],
                    "Close": [10.0, 11.0, 12.0],
                    "Volume": [100.0, 110.0, 120.0],
                },
                index=index,
            )
            for ticker in tickers
        }

    first = fetch_incremental_closes(
        ["AAA"], downloader=downloader, today=now,
    )
    # Test how many historical rows ranking needs. The DB still stores the full
    # two-year history; incremental reads remain complete for the caller.
    second = fetch_incremental_closes(
        ["AAA"], downloader=lambda *a: (_ for _ in ()).throw(AssertionError("downloaded")),
        today=now,
    )

    assert len(calls) == 1
    assert len(first["AAA.NS"]) == 3
    assert first["AAA.NS"].equals(second["AAA.NS"])


def test_chunks_are_downloaded_concurrently_and_all_symbols_return(tmp_path, monkeypatch):
    from recommender import price_store

    monkeypatch.setattr(price_store, "DEFAULT_DB_PATH", tmp_path / "prices.sqlite3")
    import recommender.data as data_module
    monkeypatch.setattr(data_module, "PRICE_CACHE_RETRY_SECONDS", 0)
    monkeypatch.setattr(data_module, "PRICE_REQUEST_GAP_SECONDS", 0)
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)
    calls = []
    lock = threading.Lock()
    barrier = threading.Barrier(3)

    def downloader(tickers, start, end):
        with lock:
            calls.append(tuple(tickers))
        barrier.wait(timeout=3)
        return _updates(tickers, start, end)

    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    frames = fetch_incremental_closes(
        tickers, downloader=downloader,
        today=date(2024, 1, 3), batch_size=2, max_workers=3,
        cache_dir=tmp_path / "csv",
    )

    assert sorted(frames) == [f"{ticker}.NS" for ticker in tickers]
    assert len(calls) == 3
    assert sorted(symbol for chunk in calls for symbol in chunk) == sorted(frames)
    assert all((tmp_path / "csv" / f"{symbol}.csv").exists() for symbol in frames)


def test_period_downloads_run_in_parallel_batches(monkeypatch):
    import yfinance as yf

    calls = []
    calls_lock = threading.Lock()

    def fake_download(symbols, **kwargs):
        with calls_lock:
            calls.append(tuple(symbols))
        index = pd.date_range("2024-01-01", periods=2)
        return pd.concat(
            {
                symbol: pd.DataFrame({"Close": [10.0, 11.0]}, index=index)
                for symbol in symbols
            },
            axis=1,
        )

    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr("recommender.data.DOWNLOAD_WORKERS", 3)
    monkeypatch.setattr("recommender.data.PRICE_REQUEST_GAP_SECONDS", 0)
    progress = []
    frames = fetch_closes(
        ["AAA", "BBB", "CCC", "DDD", "EEE"],
        batch_size=2,
        on_progress=lambda done, total: progress.append((done, total)),
    )

    assert sorted(calls, key=lambda batch: batch[0]) == [
        ("AAA.NS", "BBB.NS"),
        ("CCC.NS", "DDD.NS"),
        ("EEE.NS",),
    ]
    assert sorted(frames) == ["AAA.NS", "BBB.NS", "CCC.NS", "DDD.NS", "EEE.NS"]
    assert sorted(progress) == [(1, 3), (2, 3), (3, 3)]


def test_rolling_slice_wraps_around_the_universe():
    assert refresh._rolling_slice(["a", "b", "c", "d"], 0, 3) == (["a", "b", "c"], 3)
    assert refresh._rolling_slice(["a", "b", "c", "d"], 3, 3) == (["d", "a", "b"], 2)
    assert refresh._rolling_slice([], 0, 3) == ([], 0)


def test_refresh_once_warms_default_and_full_market_slices(monkeypatch, tmp_path):
    from recommender import price_store

    refresh.reset_for_tests()
    monkeypatch.setattr(price_store, "DEFAULT_DB_PATH", tmp_path / "refresh.sqlite3")
    monkeypatch.setattr(refresh, "_expected_session_day", lambda: date(2024, 1, 3))
    monkeypatch.setattr(refresh, "DOWNLOAD_BATCH_SIZE", 2)
    monkeypatch.setattr(refresh, "DOWNLOAD_WORKERS", 2)
    monkeypatch.setattr(
        refresh,
        "load_nse_equity_universe",
        lambda: SimpleNamespace(
            symbols=("RELIANCE.NS", "TCS.NS", "RARECO.NS"),
            listed_equity_count=3,
        ),
    )
    monkeypatch.setattr(refresh, "FULL_MARKET_SLICE", 3)
    requested = []

    def fake_fetch(tickers, **kwargs):
        requested.append(list(tickers))
        return {ticker: pd.DataFrame({"Close": [1.0]}) for ticker in tickers}

    monkeypatch.setattr(refresh, "fetch_incremental_closes", fake_fetch)

    info = refresh.refresh_once(full_market=True)

    assert requested and set(requested[0]) == {"RELIANCE.NS", "TCS.NS", "RARECO.NS"}
    assert info["cycles"] == 1
    assert info["last_symbols"] == 3
    assert info["last_error"] is None
    assert info["universe_count"] == 3
    assert info["full_cursor"] == 0
    refresh.reset_for_tests()


def test_refresher_is_disabled_under_pytest(monkeypatch):
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.delenv("SMARTTRADER_REFRESH_WORKER_PROCESS", raising=False)
    info = refresh.ensure_started()
    assert info["enabled"] is False
    assert info["running"] is False


def test_full_market_refresh_rotates_through_slices(monkeypatch, tmp_path):
    from recommender import price_store

    refresh.reset_for_tests()
    monkeypatch.setattr(price_store, "DEFAULT_DB_PATH", tmp_path / "full.sqlite3")
    monkeypatch.setattr(refresh, "_expected_session_day", lambda: date(2024, 1, 3))
    monkeypatch.setattr(refresh, "FULL_MARKET_SLICE", 1)
    monkeypatch.setattr(
        refresh,
        "load_nse_equity_universe",
        lambda: SimpleNamespace(
            symbols=("RELIANCE.NS", "TCS.NS", "RARECO.NS"),
            listed_equity_count=3,
        ),
    )
    calls = []

    def fill_slice(tickers, **kwargs):
        calls.append(list(tickers))
        index = pd.bdate_range(end=pd.Timestamp("2024-01-03"), periods=1)
        store = PriceStore(tmp_path / "full.sqlite3")
        for ticker in tickers:
            store.merge(ticker, pd.DataFrame({"Close": [100.0]}, index=index))
        return store.get_many(tickers)

    monkeypatch.setattr(refresh, "fetch_incremental_closes", fill_slice)
    first = refresh.refresh_once(full_market=True)
    second = refresh.refresh_once(full_market=True)
    third = refresh.refresh_once(full_market=True)

    assert len(calls) == 3
    assert "RELIANCE.NS" in calls[0]
    assert "TCS.NS" in calls[0]
    assert "RELIANCE.NS" in calls[1]
    assert "TCS.NS" in calls[1]
    assert first["full_ready"] is False
    assert second["full_ready"] is False
    assert third["full_ready"] is True
    refresh.reset_for_tests()


def test_refresh_worker_starts_only_once(monkeypatch):
    refresh.reset_for_tests()
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.delenv("SMARTTRADER_REFRESH_WORKER_PROCESS", raising=False)
    monkeypatch.setattr(refresh, "_disabled", lambda: False)
    spawned = []
    launched = []
    monkeypatch.setattr(
        refresh, "_launch_worker_process",
        lambda full_market=False: (
            spawned.append(full_market),
            launched.append(True),
        ),
    )
    one = refresh.ensure_started()
    two = refresh.ensure_started()
    assert spawned == [False, False]
    assert launched == [True, True]
    assert one["enabled"] is True
    assert two["enabled"] is True
    refresh.reset_for_tests()


def test_full_market_setting_is_opt_in(monkeypatch):
    monkeypatch.delenv("SMARTTRADER_REFRESH_FULL_MARKET", raising=False)
    assert refresh._full_market_default() is False
    monkeypatch.setenv("SMARTTRADER_REFRESH_FULL_MARKET", "true")
    assert refresh._full_market_default() is True
    monkeypatch.setenv("SMARTTRADER_REFRESH_FULL_MARKET", "false")
    assert refresh._full_market_default() is False


def test_refresh_schedule_is_three_minutes_during_market_and_stops_at_1615(
    monkeypatch,
):
    monkeypatch.setattr(refresh, "ACTIVE_INTERVAL", 180)
    monkeypatch.setattr(refresh, "IDLE_INTERVAL", 1800)

    before_open = datetime(2026, 12, 1, 9, 14, tzinfo=IST)
    market_open = datetime(2026, 12, 1, 9, 15, tzinfo=IST)
    before_cutoff = datetime(2026, 12, 1, 16, 14, tzinfo=IST)
    cutoff = datetime(2026, 12, 1, 16, 15, tzinfo=IST)
    weekend = datetime(2026, 12, 5, 11, 0, tzinfo=IST)

    assert refresh._market_open(before_open) is False
    assert refresh._market_open(market_open) is True
    assert refresh._market_open(before_cutoff) is True
    assert refresh._market_open(cutoff) is False
    assert refresh._market_open(weekend) is False
