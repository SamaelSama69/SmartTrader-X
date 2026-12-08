"""NSE security universe and price panels for the recommender.

Demo frames are deterministic so the CLI and tests can run without a network.
Live recommendation candidates come from NSE's equity security master; market
history is sourced from Yahoo Finance and may be unavailable for some symbols.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, time as clock_time, timedelta, timezone
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

import indian_config

DEFAULT_UNIVERSE = list(indian_config.POPULAR_INDIAN_STOCKS["large_cap"])
NSE_EQUITY_MASTER_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_EQUITY_SERIES = frozenset({"EQ", "BE", "BZ"})
NSE_UNIVERSE_CACHE = Path(".cache") / "nse_equity_universe.json"
NSE_UNIVERSE_TTL = timedelta(hours=24)
PRICE_HISTORY_CACHE = Path(".cache") / "price_history"

IST = ZoneInfo("Asia/Kolkata")
# Daily bars for the current session only become final after the close. A small
# buffer keeps the refresher from re-requesting a bar Yahoo has not published yet.
SESSION_SETTLE_TIME = clock_time(16, 0)
DOWNLOAD_BATCH_SIZE = max(1, int(os.getenv("SMARTTRADER_DOWNLOAD_BATCH_SIZE", "100")))
DOWNLOAD_WORKERS = max(1, int(os.getenv("SMARTTRADER_DOWNLOAD_WORKERS", "4")))
PRICE_CACHE_RETRY_SECONDS = 600
PRICE_REQUEST_GAP_SECONDS = max(
    0.0, float(os.getenv("SMARTTRADER_YAHOO_REQUEST_GAP_SECONDS", "0.0"))
)
_yahoo_request_lock = threading.Lock()
_yahoo_last_request_at = 0.0
_sqlite_price_lock = threading.RLock()
_worker_slot = threading.Semaphore(DOWNLOAD_WORKERS)
_worker_slot_capacity = DOWNLOAD_WORKERS


@dataclass(frozen=True)
class NSEUniverse:
    symbols: tuple[str, ...]
    fetched_at: str
    stale: bool
    listed_equity_count: int
    series_counts: dict[str, int]


def sector_map(tickers: list[str] | None = None) -> dict[str, str]:
    """Map a bare symbol or a .NS symbol to its configured sector."""
    lookup: dict[str, str] = {}
    for sector, names in indian_config.POPULAR_INDIAN_STOCKS["sectors"].items():
        for name in names:
            lookup[name] = sector
            lookup[f"{name}.NS"] = sector
    if tickers is None:
        return lookup
    return {ticker: lookup.get(ticker, lookup.get(_bare(ticker), "other")) for ticker in tickers}


def load_nse_equity_universe(
    cache_path: Path | None = None,
    force_refresh: bool = False,
    session=None,
    now: datetime | None = None,
) -> NSEUniverse:
    """Load current NSE-listed cash-equity symbols (EQ/BE/BZ), with a 24h cache.

    The official security master contains securities from multiple segments.
    Only equity share series are used here; ETFs, debt, preference units, and
    other non-common-equity series are excluded. A stale cache is returned only
    when the official source cannot be reached, and is marked stale for the UI.
    """
    path = cache_path or NSE_UNIVERSE_CACHE
    current = now or datetime.now(timezone.utc)
    cached = _read_universe_cache(path)
    if cached and not force_refresh:
        fetched = _parse_timestamp(cached["fetched_at"])
        if current - fetched < NSE_UNIVERSE_TTL:
            return _universe_from_cache(cached, stale=False)

    http = session or requests.Session()
    try:
        response = http.get(
            NSE_EQUITY_MASTER_URL,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; SmartTrader-X/1.0)",
                "Accept": "text/csv,*/*",
            },
            timeout=30,
        )
        response.raise_for_status()
        rows = pd.read_csv(StringIO(response.text))
        rows.columns = [str(column).strip().upper() for column in rows.columns]
        if not {"SYMBOL", "SERIES"}.issubset(rows.columns):
            raise ValueError("NSE equity master is missing SYMBOL or SERIES columns")
        rows["SYMBOL"] = rows["SYMBOL"].astype("string").str.strip().str.upper()
        rows["SERIES"] = rows["SERIES"].astype("string").str.strip().str.upper()
        rows = rows[
            rows["SERIES"].isin(NSE_EQUITY_SERIES)
            & rows["SYMBOL"].notna()
            & rows["SYMBOL"].str.fullmatch(r"[A-Z0-9&-]+", na=False)
        ].drop_duplicates(subset=["SYMBOL"])
        if rows.empty:
            raise ValueError("NSE equity master returned no eligible equity symbols")
        symbols = sorted(f"{symbol}.NS" for symbol in rows["SYMBOL"].tolist())
        series_counts = {
            str(series): int(count)
            for series, count in rows["SERIES"].value_counts().sort_index().items()
        }
        payload = {
            "fetched_at": current.isoformat(),
            "symbols": symbols,
            "listed_equity_count": len(symbols),
            "series_counts": series_counts,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return _universe_from_cache(payload, stale=False)
    except Exception:
        if cached:
            return _universe_from_cache(cached, stale=True)
        raise


def recommendation_tickers(listed_symbols: tuple[str, ...] | list[str], full_market: bool = False) -> list[str]:
    """Return a manageable liquid default, or all listed symbols on request."""
    if full_market:
        return list(listed_symbols)
    liquid = {
        _nse(symbol)
        for group in ("large_cap", "mid_cap")
        for symbol in indian_config.POPULAR_INDIAN_STOCKS.get(group, [])
    }
    return [symbol for symbol in listed_symbols if _nse(symbol) in liquid]


def _read_universe_cache(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload.get("symbols"), list)
            or not payload["symbols"]
            or not payload.get("fetched_at")
        ):
            return None
        _parse_timestamp(payload["fetched_at"])
        return payload
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _parse_timestamp(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def _universe_from_cache(payload: dict, stale: bool) -> NSEUniverse:
    return NSEUniverse(
        symbols=tuple(payload["symbols"]),
        fetched_at=payload["fetched_at"],
        stale=stale,
        listed_equity_count=int(payload["listed_equity_count"]),
        series_counts={key: int(value) for key, value in payload["series_counts"].items()},
    )


def demo_frames() -> dict[str, pd.DataFrame]:
    """Eight synthetic names covering trend, drift, and a falling name."""
    specs = {
        "RELIANCE.NS": (100, 130, "steady"),
        "TCS.NS": (100, 125, "steady"),
        "HDFCBANK.NS": (100, 118, "steady"),
        "INFY.NS": (100, 140, "late_push"),
        "ICICIBANK.NS": (100, 122, "steady"),
        "ITC.NS": (100, 108, "steady"),
        "SBIN.NS": (100, 115, "late_push"),
        "TATASTEEL.NS": (100, 72, "steady"),
    }
    return {ticker: _path(start, end, kind) for ticker, (start, end, kind) in specs.items()}


def fetch_closes(
    tickers: list[str] | None = None,
    period: str = "6mo",
    batch_size: int = DOWNLOAD_BATCH_SIZE,
    on_progress=None,
) -> dict[str, pd.DataFrame]:
    """Download adjusted closes in batches; symbols without suffix are NSE.

    Batch downloads avoid sending the entire NSE symbol list in one enormous
    Yahoo Finance request. Failed symbols are omitted and reported by the caller
    through the difference between requested and returned symbols.
    """
    requested = tickers or DEFAULT_UNIVERSE
    symbols = [_nse(ticker) for ticker in requested]
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    batches = [symbols[start:start + batch_size] for start in range(0, len(symbols), batch_size)]
    fetch = lambda batch: _download_period_batch(batch, period)
    frames: dict[str, pd.DataFrame] = {}
    completed = 0
    worker_count = min(DOWNLOAD_WORKERS, len(batches)) if batches else 1
    if not batches:
        return frames
    if worker_count > 1:
        with ThreadPoolExecutor(
            max_workers=DOWNLOAD_WORKERS, thread_name_prefix="price-period"
        ) as pool:
            futures = {
                pool.submit(_download_period_batch_guarded, batch, period): batch
                for batch in batches
            }
            for future in as_completed(futures):
                frames.update(future.result())
                completed += 1
                if on_progress:
                    on_progress(completed, len(batches))
    else:
        for batch in batches:
            frames.update(fetch(batch))
            completed += 1
            if on_progress:
                on_progress(completed, len(batches))
    return frames


def _download_period_batch(
    tickers: list[str], period: str
) -> dict[str, pd.DataFrame]:
    """Download and flatten one yfinance period request."""
    import yfinance as yf

    if not tickers:
        return {}
    try:
        _wait_for_yahoo_slot()
        downloaded = yf.download(
            tickers,
            period=period,
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            threads=True,
        )
    except Exception:
        return {}
    if downloaded is None or downloaded.empty:
        return {}
    frames: dict[str, pd.DataFrame] = {}
    if isinstance(downloaded.columns, pd.MultiIndex):
        first_level = downloaded.columns.get_level_values(0)
        last_level = downloaded.columns.get_level_values(-1)
        for symbol in tickers:
            if symbol in first_level:
                frame = downloaded[symbol]
            elif symbol in last_level:
                frame = downloaded.xs(symbol, axis=1, level=-1)
            else:
                continue
            if "Close" in frame.columns:
                if (
                    "Adj Close" in frame.columns
                    and not frame["Adj Close"].isna().all()
                ):
                    frame["Close"] = frame["Adj Close"].fillna(frame["Close"])
                frame = frame.dropna(subset=["Close"])
                if not frame.empty:
                    frames[symbol] = frame
    elif len(tickers) == 1 and "Close" in downloaded.columns:
        if (
            "Adj Close" in downloaded.columns
            and not downloaded["Adj Close"].isna().all()
        ):
            downloaded["Close"] = downloaded["Adj Close"].fillna(
                downloaded["Close"]
            )
        frame = downloaded.dropna(subset=["Close"])
        if not frame.empty:
            frames[tickers[0]] = frame
    return frames


def _download_period_batch_guarded(tickers: list[str], period: str):
    slot = _acquire_download_slot()
    try:
        return _download_period_batch(tickers, period)
    finally:
        slot.release()


def latest_completed_session(now: datetime | date | None = None) -> date:
    """Most recent NSE session whose daily bar should be available.

    ``now`` may be a timezone-aware datetime (evaluated in IST) or a date, which
    is treated as end-of-day. Exchange holidays are not modelled: a holiday has
    no bar, so the refresher simply retries later. Weekends roll back to Friday.
    """
    if now is None:
        moment = datetime.now(IST)
    elif isinstance(now, datetime):
        moment = now if now.tzinfo else now.replace(tzinfo=IST)
        moment = moment.astimezone(IST)
    else:
        moment = datetime.combine(now, clock_time(23, 59), tzinfo=IST)

    day = moment.date()
    if moment.weekday() >= 5:
        day -= timedelta(days=moment.weekday() - 4)
        while day.weekday() >= 5:
            day -= timedelta(days=1)
        return day
    if moment.time() < clock_time(9, 15):
        day -= timedelta(days=1)
        while day.weekday() >= 5:
            day -= timedelta(days=1)
    elif moment.time() >= clock_time(9, 15) and moment.time() < SESSION_SETTLE_TIME:
        day -= timedelta(days=1)
        while day.weekday() >= 5:
            day -= timedelta(days=1)
    return day


def _frame_last_session(frame: pd.DataFrame) -> date | None:
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return None
    last = frame.index.max()
    if last.tzinfo is not None:
        # Keep the exchange's wall-clock date; converting to UTC can move a
        # midnight-IST bar onto the previous calendar day.
        last = last.tz_localize(None)
    return last.date()


def _recently_written(path: Path, seconds: float) -> bool:
    try:
        return (time.time() - path.stat().st_mtime) < seconds
    except OSError:
        return False


def _chunks(items: list[str], size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _fetch_chunk(fetch, chunk: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Download one chunk, retrying once on a transient failure."""
    try:
        return fetch(chunk, start, end) or {}
    except Exception:
        time.sleep(0.5)
        try:
            _wait_for_yahoo_slot()
            return fetch(chunk, start, end) or {}
        except Exception:
            return {}


def _fetch_chunk_guarded(fetch, chunk: list[str], start: str, end: str):
    slot = _acquire_download_slot()
    try:
        _wait_for_yahoo_slot()
        return _fetch_chunk(fetch, chunk, start, end)
    finally:
        slot.release()


def _wait_for_yahoo_slot() -> None:
    """Bound aggregate Yahoo request rate even with concurrent batch workers."""
    global _yahoo_last_request_at
    with _yahoo_request_lock:
        while True:
            now = time.monotonic()
            delay = PRICE_REQUEST_GAP_SECONDS - (now - _yahoo_last_request_at)
            if delay <= 0:
                _yahoo_last_request_at = now
                return
            time.sleep(delay)


def _acquire_download_slot():
    global _worker_slot, _worker_slot_capacity
    if DOWNLOAD_WORKERS != _worker_slot_capacity:
        with _yahoo_request_lock:
            if DOWNLOAD_WORKERS != _worker_slot_capacity:
                _worker_slot = threading.Semaphore(DOWNLOAD_WORKERS)
                _worker_slot_capacity = DOWNLOAD_WORKERS
    _worker_slot.acquire()
    return _worker_slot


def _write_cache_atomic(path: Path, frame: pd.DataFrame) -> None:
    """Write through a unique temp file so readers never see a partial CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        frame.to_csv(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def fetch_incremental_closes(
    tickers: list[str],
    cache_dir: Path | None = None,
    downloader=None,
    today: date | None = None,
    on_progress=None,
    *,
    batch_size: int = DOWNLOAD_BATCH_SIZE,
    max_workers: int = DOWNLOAD_WORKERS,
    skip_fresh: bool = True,
    min_retry_seconds: float = 0.0,
) -> dict[str, pd.DataFrame]:
    """Load stored OHLCV and request only dates after each cache.

    Symbols whose cache already ends on the latest completed session are returned
    without a network call. ``min_retry_seconds`` throttles retries for a stale
    symbol that was just attempted (used by the background refresher). Chunks are
    downloaded concurrently, with yfinance's own threading inside each chunk.
    SQLite is the durable source. ``cache_dir`` additionally writes a CSV mirror
    for compatibility and deterministic tests.
    """
    from recommender.price_store import PriceStore

    store = PriceStore()
    directory = cache_dir or PRICE_HISTORY_CACHE
    moment = datetime.now(IST)
    current_day = today or moment.date()
    current_moment = (
        datetime.combine(today, clock_time(23, 59), tzinfo=IST)
        if today is not None
        else moment
    )
    expected = latest_completed_session(current_moment)
    symbols = list(dict.fromkeys(_nse(ticker) for ticker in tickers))
    if not symbols:
        return {}
    cached: dict[str, pd.DataFrame] = {}
    starts: dict[str, list[str]] = {}
    cached_csv: dict[str, pd.DataFrame] = {}
    starting_dates: dict[str, str] = {}

    cache_lock = _sqlite_price_lock
    with cache_lock:
        stored = store.get_many(symbols)
        refresh_metadata = store.refresh_metadata(symbols)
    stored_symbols = set(stored)
    ineligible_until: dict[str, float] = {}
    attempted_this_call: set[str] = set()
    with cache_lock:
        for symbol in symbols:
            has_stored_history = symbol in stored_symbols
            path = directory / f"{symbol.replace('^', '_')}.csv"
            try:
                frame = pd.read_csv(path, index_col=0, parse_dates=True)
                if not frame.empty and "Close" in frame.columns:
                    frame = frame.dropna(subset=["Close"])
                if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
                    frame.index = frame.index.tz_localize(None)
            except (OSError, ValueError, pd.errors.ParserError):
                frame = pd.DataFrame()
            stored_frame = stored.get(symbol, pd.DataFrame())
            if not stored_frame.empty:
                if frame.empty:
                    frame = stored_frame
                else:
                    # SQLite is appended second, so canonical stored bars win
                    # duplicate sessions from any legacy CSV mirror.
                    frame = pd.concat([frame, stored_frame])
                frame = frame[~frame.index.duplicated(keep="last")].sort_index()

            if frame.empty:
                if symbol in attempted_this_call:
                    continue
                if (
                    min_retry_seconds
                    and symbol in ineligible_until
                    and ineligible_until[symbol] > time.monotonic()
                ):
                    continue
                metadata = refresh_metadata.get(symbol, {})
                attempted_at = metadata.get("last_attempt_at")
                if min_retry_seconds and attempted_at:
                    try:
                        age = (
                            datetime.now(timezone.utc)
                            - datetime.fromisoformat(attempted_at)
                        ).total_seconds()
                        if age < min_retry_seconds:
                            continue
                    except (TypeError, ValueError):
                        pass
                starts.setdefault((current_day - timedelta(days=730)).isoformat(), []).append(symbol)
                continue

            if not has_stored_history and not frame.empty:
                # Import legacy CSV histories once into SQLite; SQLite then becomes
                # the durable source for later reads.
                cached_csv[symbol] = frame
            cached[symbol] = frame
            last_session = _frame_last_session(stored_frame) or _frame_last_session(frame)
            starting_dates[symbol] = (
                (last_session - timedelta(days=2)).isoformat()
                if last_session else (current_day - timedelta(days=730)).isoformat()
            )
            if skip_fresh and last_session is not None and last_session >= expected:
                continue
            if min_retry_seconds:
                metadata = refresh_metadata.get(symbol, {})
                attempted_at = metadata.get("last_attempt_at")
                if not attempted_at and path.exists():
                    try:
                        attempted_at = datetime.fromtimestamp(
                            path.stat().st_mtime, tz=timezone.utc
                        ).isoformat()
                    except OSError:
                        attempted_at = None
                try:
                    recent_age = (
                        datetime.now(timezone.utc) - datetime.fromisoformat(attempted_at)
                    ).total_seconds()
                    recently_attempted = recent_age < min_retry_seconds
                except (TypeError, ValueError):
                    file_age = (
                        time.time() - path.stat().st_mtime
                        if path.exists() else float("inf")
                    )
                    recently_attempted = file_age < min_retry_seconds
                if recently_attempted:
                    continue
            starts.setdefault(
                (last_session or (current_day - timedelta(days=730))).isoformat(), []
            ).append(symbol)
        if cached_csv:
            store.merge_many(cached_csv)

        fetch = downloader or _download_history_batch
        end = (current_day + timedelta(days=1)).isoformat()
    jobs = [
        (start, chunk)
        for start, group in starts.items()
        for chunk in _chunks(group, max(1, batch_size))
    ]
    updates: dict[str, pd.DataFrame] = {}
    completed = 0
    worker_count = min(max(1, max_workers), len(jobs))
    if worker_count > 1:
        with ThreadPoolExecutor(
            max_workers=max(1, max_workers), thread_name_prefix="price-download"
        ) as pool:
            futures = {
                pool.submit(_fetch_chunk_guarded, fetch, chunk, start, end): (start, chunk)
                for start, chunk in jobs
            }
            results = []
            for future in as_completed(futures):
                start, chunk = futures[future]
                result = future.result()
                updates.update(result)
                results.extend((symbol, result.get(symbol)) for symbol in chunk)
                completed += 1
                if on_progress:
                    on_progress(completed, len(jobs))
    else:
        results = []
        for start, chunk in jobs:
            result = _fetch_chunk_guarded(fetch, chunk, start, end)
            updates.update(result)
            results.extend((symbol, result.get(symbol)) for symbol in chunk)
            completed += 1
            if on_progress:
                on_progress(completed, len(jobs))

    with cache_lock:
        successful = {
            symbol: frame for symbol, frame in results
            if isinstance(frame, pd.DataFrame) and not frame.empty
        }
        if successful:
            store.merge_many(successful)
        for symbol, frame in results:
            if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
                store.mark_attempt(symbol, error="Yahoo returned no usable bars")
                attempted_this_call.add(symbol)
                refresh_metadata[symbol] = {
                    "last_attempt_at": datetime.now(timezone.utc).isoformat(),
                    "last_error": "Yahoo returned no usable bars",
                }
                if not cached.get(symbol, pd.DataFrame()).empty:
                    cached[symbol] = cached[symbol].copy()
                if min_retry_seconds:
                    ineligible_until[symbol] = time.monotonic() + min_retry_seconds
                    refresh_metadata[symbol] = {
                        "last_attempt_at": (
                            datetime.now(timezone.utc)
                            + timedelta(seconds=min_retry_seconds + 1)
                        ).isoformat(),
                        "last_error": "Yahoo returned no usable bars",
                    }
            else:
                attempted_this_call.add(symbol)

    cutoff = pd.Timestamp(current_day - timedelta(days=730))
    for symbol, new in updates.items():
        if new is None or not isinstance(new, pd.DataFrame) or new.empty:
            continue
        old = cached.get(symbol, pd.DataFrame())
        combined = pd.concat([old, new]) if not old.empty else new
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        combined = combined.loc[combined.index >= cutoff]
        if combined.empty:
            continue
        cached[symbol] = combined
        cached_csv[symbol] = combined
        if cache_dir is not None:
            _write_cache_atomic(directory / f"{symbol.replace('^', '_')}.csv", combined)
    if cache_dir is not None:
        for symbol, frame in cached_csv.items():
            _write_cache_atomic(directory / f"{symbol.replace('^', '_')}.csv", frame)
    # SQLite is canonical; return the complete persisted history, with updates
    # visible to this caller. Re-read after merge so the merge's duplicate policy
    # and any concurrent successful refreshes are reflected consistently.
    with cache_lock:
        persisted = store.get_many(symbols)
    for symbol, frame in persisted.items():
        cached[symbol] = frame
    return cached


_cached_closes: tuple[tuple, dict[str, pd.DataFrame]] | None = None


def fetch_cached_closes(
    tickers: list[str],
    *,
    window_days: int = 130,
) -> dict[str, pd.DataFrame]:
    """Read the recent close window straight from the SQLite store.

    This is the build path: no network call and no CSV mirror read, so a
    full-market build costs one bounded query instead of a warm-up download.
    ``window_days`` covers roughly 90 sessions, comfortably past the 61 closes
    the scorer needs; anything newer arrives from the background refresher.

    The parsed frames are memoised against the store's size and mtime, so
    repeated builds in one process skip the read while any background merge
    invalidates them immediately. The frames are shared read-only; callers
    must not mutate them.
    """
    from recommender.price_store import PriceStore

    symbols = list(dict.fromkeys(_nse(ticker) for ticker in tickers))
    if not symbols:
        return {}
    since = (datetime.now(IST).date() - timedelta(days=window_days)).isoformat()
    store = PriceStore()
    fingerprint = (tuple(symbols), since, store.fingerprint())
    global _cached_closes
    if _cached_closes and _cached_closes[0] == fingerprint:
        return dict(_cached_closes[1])
    frames = store.get_many(symbols, since=since, close_only=True)
    _cached_closes = (fingerprint, frames)
    return dict(frames)


def _download_history_batch(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Fetch unadjusted OHLCV for one date range and symbol batch."""
    import yfinance as yf

    try:
        _wait_for_yahoo_slot()
        downloaded = yf.download(
            tickers, start=start, end=end, auto_adjust=False, actions=False, progress=False,
            group_by="ticker", threads=True,
        )
    except Exception:
        return {}
    frames: dict[str, pd.DataFrame] = {}
    if downloaded is None or downloaded.empty:
        return frames
    if isinstance(downloaded.columns, pd.MultiIndex):
        first = downloaded.columns.get_level_values(0)
        last = downloaded.columns.get_level_values(-1)
        for symbol in tickers:
            if symbol in first:
                frame = downloaded[symbol]
            elif symbol in last:
                frame = downloaded.xs(symbol, axis=1, level=-1)
            else:
                continue
            if "Close" in frame.columns:
                if (
                    "Adj Close" in frame.columns
                    and not frame["Adj Close"].isna().all()
                ):
                    frame["Close"] = frame["Adj Close"].fillna(frame["Close"])
                frames[symbol] = frame.dropna(subset=["Close"])
    elif len(tickers) == 1 and "Close" in downloaded.columns:
        if (
            "Adj Close" in downloaded.columns
            and not downloaded["Adj Close"].isna().all()
        ):
            downloaded["Close"] = downloaded["Adj Close"].fillna(
                downloaded["Close"]
            )
        frames[tickers[0]] = downloaded.dropna(subset=["Close"])
    return frames


def _path(start: float, end: float, kind: str, n: int = 80) -> pd.DataFrame:
    if kind == "late_push":
        # Quiet drift, then a choppy 20-day push. Volatility is high enough
        # that the name fits the trading sleeve better than a long hold.
        price = float(start)
        close = []
        for i in range(n):
            if i < n - 20:
                shock = 0.004 if i % 3 == 0 else -0.0005
            else:
                shock = 0.028 if i % 2 == 0 else -0.014
            price *= 1 + shock
            close.append(price)
    else:
        step = (end - start) / (n - 1)
        close = [start + step * i for i in range(n)]
    index = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({"Close": close, "Volume": [1_000_000] * n}, index=index)


def as_ohlcv(close: pd.Series) -> pd.DataFrame:
    """Build a candle frame from closes so the desk can chart the sample market."""
    series = close.dropna()
    prev = series.shift(1).fillna(series.iloc[0])
    high = pd.concat([series, prev], axis=1).max(axis=1) * 1.002
    low = pd.concat([series, prev], axis=1).min(axis=1) * 0.998
    return pd.DataFrame(
        {
            "Open": prev,
            "High": high,
            "Low": low,
            "Close": series,
            "Volume": 100_000,
        },
        index=series.index,
    )


def fetch_history(ticker: str, period: str = "6mo") -> pd.DataFrame:
    """Download one NSE candle history. Empty when the feed returns nothing."""
    import yfinance as yf

    symbol = _nse(ticker)
    frame = yf.Ticker(symbol).history(period=period, auto_adjust=True)
    if frame is None or frame.empty or "Close" not in frame.columns:
        return pd.DataFrame()
    frame = frame.dropna(subset=["Close"])
    if hasattr(frame.index, "tz") and frame.index.tz is not None:
        frame.index = frame.index.tz_convert(None)
    columns = [name for name in ("Open", "High", "Low", "Close", "Volume") if name in frame.columns]
    return frame[columns]


def _nse(ticker: str) -> str:
    if ticker.endswith((".NS", ".BO")) or ticker.startswith("^"):
        return ticker
    return f"{ticker}.NS"


def _bare(ticker: str) -> str:
    return ticker.replace(".NS", "").replace(".BO", "")
