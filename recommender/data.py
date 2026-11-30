"""NSE security universe and price panels for the recommender.

Demo frames are deterministic so the CLI and tests can run without a network.
Live recommendation candidates come from NSE's equity security master; market
history is sourced from Yahoo Finance and may be unavailable for some symbols.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

import indian_config

DEFAULT_UNIVERSE = list(indian_config.POPULAR_INDIAN_STOCKS["large_cap"])
NSE_EQUITY_MASTER_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_EQUITY_SERIES = frozenset({"EQ", "BE", "BZ"})
NSE_UNIVERSE_CACHE = Path(".cache") / "nse_equity_universe.json"
NSE_UNIVERSE_TTL = timedelta(hours=24)
PRICE_HISTORY_CACHE = Path(".cache") / "price_history"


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
    batch_size: int = 100,
    on_progress=None,
) -> dict[str, pd.DataFrame]:
    """Download adjusted closes in batches; symbols without suffix are NSE.

    Batch downloads avoid sending the entire NSE symbol list in one enormous
    Yahoo Finance request. Failed symbols are omitted and reported by the caller
    through the difference between requested and returned symbols.
    """
    import yfinance as yf

    requested = tickers or DEFAULT_UNIVERSE
    symbols = [_nse(ticker) for ticker in requested]
    frames: dict[str, pd.DataFrame] = {}
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    batches = [symbols[start:start + batch_size] for start in range(0, len(symbols), batch_size)]
    for index, batch in enumerate(batches, start=1):
        try:
            downloaded = yf.download(
                batch,
                period=period,
                auto_adjust=True,
                progress=False,
                group_by="ticker",
                threads=True,
            )
        except Exception:
            if on_progress:
                on_progress(index, len(batches))
            continue
        if downloaded is not None and not downloaded.empty:
            if isinstance(downloaded.columns, pd.MultiIndex):
                first_level = downloaded.columns.get_level_values(0)
                last_level = downloaded.columns.get_level_values(-1)
                for symbol in batch:
                    if symbol in first_level:
                        frame = downloaded[symbol]
                    elif symbol in last_level:
                        frame = downloaded.xs(symbol, axis=1, level=-1)
                    else:
                        continue
                    if "Close" in frame.columns:
                        frame = frame.dropna(subset=["Close"])
                        if not frame.empty:
                            frames[symbol] = frame
            elif len(batch) == 1 and "Close" in downloaded.columns:
                frame = downloaded.dropna(subset=["Close"])
                if not frame.empty:
                    frames[batch[0]] = frame
        if on_progress:
            on_progress(index, len(batches))
    return frames


def fetch_incremental_closes(
    tickers: list[str],
    cache_dir: Path | None = None,
    downloader=None,
    today: date | None = None,
    on_progress=None,
) -> dict[str, pd.DataFrame]:
    """Load two years of cached OHLCV and request only dates after each cache."""
    import yfinance as yf

    directory = cache_dir or PRICE_HISTORY_CACHE
    current_day = today or datetime.now().date()
    symbols = list(dict.fromkeys(_nse(ticker) for ticker in tickers))
    cached: dict[str, pd.DataFrame] = {}
    starts: dict[str, list[str]] = {}
    for symbol in symbols:
        path = directory / f"{symbol.replace('^', '_')}.csv"
        try:
            frame = pd.read_csv(path, index_col=0, parse_dates=True)
            if not frame.empty and "Close" in frame.columns:
                cached[symbol] = frame.dropna(subset=["Close"])
                start = (cached[symbol].index.max().date()).isoformat()
            else:
                start = (current_day - timedelta(days=730)).isoformat()
        except (OSError, ValueError, pd.errors.ParserError):
            start = (current_day - timedelta(days=730)).isoformat()
        starts.setdefault(start, []).append(symbol)

    fetch = downloader or _download_history_batch
    for index, (start, group) in enumerate(starts.items(), start=1):
        try:
            updates = fetch(group, start, (current_day + timedelta(days=1)).isoformat())
        except Exception:
            updates = {}
        for symbol in group:
            old = cached.get(symbol, pd.DataFrame())
            new = updates.get(symbol, pd.DataFrame())
            combined = pd.concat([old, new]) if not new.empty else old
            if combined.empty:
                continue
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            cutoff = pd.Timestamp(current_day - timedelta(days=730))
            combined = combined.loc[combined.index >= cutoff]
            cached[symbol] = combined
            directory.mkdir(parents=True, exist_ok=True)
            combined.to_csv(directory / f"{symbol.replace('^', '_')}.csv")
        if on_progress:
            on_progress(index, len(starts))
    return cached


def _download_history_batch(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Fetch one date range for a group of symbols."""
    import yfinance as yf

    downloaded = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False,
        group_by="ticker", threads=True,
    )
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
                frames[symbol] = frame.dropna(subset=["Close"])
    elif len(tickers) == 1 and "Close" in downloaded.columns:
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
