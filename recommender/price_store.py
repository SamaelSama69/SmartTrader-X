"""SQLite-backed OHLCV store with incremental refresh metadata.

Historical bars are downloaded once and then merged by symbol/date. Freshness is
tracked per symbol in UTC, making multiple Streamlit sessions share one durable
cache and preventing every recommendation build from re-fetching history.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DB_PATH = Path(os.getenv("SMARTTRADER_PRICE_DB", ".cache/prices.sqlite3"))
_db_lock = threading.RLock()
_initialized_paths: set[Path] = set()


class PriceStore:
    """Simple local SQLite price store; it never holds a connection between calls."""

    def __init__(self, path: str | Path | None = None):
        configured = os.getenv("SMARTTRADER_PRICE_DB")
        self.path = (
            Path(path)
            if path is not None
            else Path(configured) if configured
            else DEFAULT_DB_PATH
        )

    def initialize(self) -> None:
        resolved = self.path.resolve()
        if resolved in _initialized_paths and self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _db_lock, self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_prices (
                    symbol TEXT NOT NULL,
                    session_date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL NOT NULL,
                    volume REAL,
                    PRIMARY KEY (symbol, session_date)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS symbol_refresh (
                    symbol TEXT PRIMARY KEY,
                    last_attempt_at TEXT,
                    last_success_at TEXT,
                    last_session_date TEXT,
                    last_error TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_daily_prices_symbol_date "
                "ON daily_prices(symbol, session_date)"
            )
        _initialized_paths.add(resolved)

    def latest_session_dates(self, symbols: list[str]) -> dict[str, str]:
        if not symbols or not self.path.exists():
            return {}
        self.initialize()
        placeholders = ",".join("?" for _ in symbols)
        with _db_lock, self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT symbol, MAX(session_date)
                FROM daily_prices WHERE symbol IN ({placeholders})
                GROUP BY symbol
                """,
                symbols,
            ).fetchall()
        return {row[0]: row[1] for row in rows if row[1]}

    def read_since(
        self, symbols: list[str], start_dates: dict[str, str]
    ) -> dict[str, pd.DataFrame]:
        """Read only the incremental date tail for each symbol."""
        if not symbols or not start_dates or not self.path.exists():
            return {}
        self.initialize()
        result: dict[str, pd.DataFrame] = {}
        with _db_lock:
            connection = self._connect()
            try:
                placeholders = ",".join("?" for _ in symbols)
                rows = pd.read_sql_query(
                    f"""
                    SELECT symbol, session_date, open, high, low, close, volume
                    FROM daily_prices
                    WHERE symbol IN ({placeholders}) AND session_date >= ?
                    ORDER BY symbol, session_date
                    """,
                    connection,
                    params=[*symbols, min(start_dates.values())],
                )
                if not rows.empty:
                    for symbol, group in rows.groupby("symbol", sort=False):
                        start = start_dates.get(symbol)
                        if not start:
                            continue
                        group = group[group["session_date"] >= start]
                        if group.empty:
                            continue
                        frame = group.drop(columns="symbol").set_index("session_date")
                        frame.index = pd.to_datetime(frame.index)
                        frame.index.name = "Date"
                        result[str(symbol)] = frame.rename(columns={
                            "open": "Open", "high": "High", "low": "Low",
                            "close": "Close", "volume": "Volume",
                        })
            finally:
                connection.close()
        return result

    def get_many(
        self,
        symbols: list[str],
        *,
        since: str | None = None,
        close_only: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """Read stored bars for ``symbols``.

        ``since`` (an ISO session date) restricts the rows read, which keeps a
        full-market build from paying for the whole history when only the recent
        window is scored. ``close_only`` drops the OHLCV columns nobody scores,
        so the result carries a single ``Close`` column.
        """
        if not symbols or not self.path.exists():
            return {}
        self.initialize()
        close_only_columns = ("symbol", "session_date", "close")
        full_columns = ("symbol", "session_date", "open", "high", "low", "close", "volume")
        selected = close_only_columns if close_only else full_columns
        placeholders = ",".join("?" for _ in symbols)
        query = f"SELECT {', '.join(selected)} FROM daily_prices WHERE symbol IN ({placeholders})"
        params: list = list(symbols)
        if since:
            query += " AND session_date >= ?"
            params.append(since)
        query += " ORDER BY symbol, session_date"
        with _db_lock:
            connection = self._connect()
            try:
                connection.execute("BEGIN")
                # A raw cursor skips pandas' per-row boxing, which cost more
                # than the query itself on a full-market read.
                rows = connection.execute(query, params).fetchall()
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()
        if not rows:
            return {}
        # Rows arrive ordered by symbol, so equal symbols are contiguous runs.
        # Factorising once turns those runs into slices without a groupby.
        raw_symbols, raw_dates, *raw_values = zip(*rows)
        codes, uniques = pd.factorize(np.asarray(raw_symbols, dtype=object))
        # Dates repeat across symbols, so parse the handful of distinct session
        # dates once and gather instead of parsing every row.
        date_codes, date_uniques = pd.factorize(np.asarray(raw_dates, dtype=object))
        parsed = pd.DatetimeIndex(
            pd.to_datetime(list(date_uniques), format="%Y-%m-%d"), name="Date"
        )
        index = parsed[date_codes]
        value_names = list(selected[2:])
        columns = []
        for column in raw_values:
            try:
                columns.append(np.asarray(column, dtype="float64"))
            except (TypeError, ValueError):
                # Nullable OHLCV columns arrive as None; numpy needs NaN.
                columns.append(np.fromiter(
                    (np.nan if cell is None else cell for cell in column),
                    dtype="float64",
                    count=len(column),
                ))
        # One float matrix: constructing frames positionally from a slice of it
        # is far cheaper than handing each frame its own dict of arrays.
        matrix = np.column_stack(columns)
        bounds = np.flatnonzero(np.diff(codes)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [len(codes)]))
        labels = [name.capitalize() for name in value_names]
        result: dict[str, pd.DataFrame] = {}
        for start, end in zip(starts, ends):
            result[str(uniques[codes[start]])] = pd.DataFrame(
                matrix[start:end], index=index[start:end], columns=labels
            )
        return result

    def merge(self, symbol: str, frame: pd.DataFrame) -> int:
        return self.merge_many({symbol: frame})

    def merge_many(self, frames: dict[str, pd.DataFrame]) -> int:
        """Merge a batch under one connection/transaction for faster refreshes."""
        if not frames:
            return 0
        self.initialize()
        now = datetime.now(timezone.utc).isoformat()
        payload = []
        latest_dates: dict[str, str] = {}
        for symbol, frame in frames.items():
            if frame is None or frame.empty or "Close" not in frame.columns:
                continue
            normalized = frame.copy()
            index = pd.to_datetime(normalized.index)
            if getattr(index, "tz", None) is not None:
                index = index.tz_localize(None)
            normalized.index = index.normalize()
            normalized = normalized[~normalized.index.duplicated(keep="last")].sort_index()
            for session, row in normalized.iterrows():
                close = pd.to_numeric(pd.Series([row.get("Close")]), errors="coerce").iloc[0]
                if pd.isna(close):
                    continue
                session_date = pd.Timestamp(session).date().isoformat()
                latest_dates[symbol] = max(latest_dates.get(symbol, session_date), session_date)
                payload.append((
                    symbol,
                    session_date,
                    _number(row.get("Open")),
                    _number(row.get("High")),
                    _number(row.get("Low")),
                    float(close),
                    _number(row.get("Volume")),
                ))
        if not payload:
            return 0
        with _db_lock:
            connection = self._connect()
            try:
                connection.execute("BEGIN IMMEDIATE")
                connection.executemany(
                    """
                    INSERT INTO daily_prices(symbol, session_date, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, session_date) DO UPDATE SET
                        open=excluded.open, high=excluded.high, low=excluded.low,
                        close=excluded.close, volume=excluded.volume
                    """,
                    payload,
                )
                connection.executemany(
                    """
                    INSERT INTO symbol_refresh(
                        symbol, last_attempt_at, last_success_at, last_session_date, last_error
                    ) VALUES (?, ?, ?, ?, NULL)
                    ON CONFLICT(symbol) DO UPDATE SET
                        last_attempt_at=excluded.last_attempt_at,
                        last_success_at=excluded.last_success_at,
                        last_session_date=excluded.last_session_date,
                        last_error=NULL
                    """,
                    [(symbol, now, now, latest) for symbol, latest in latest_dates.items()],
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()
        return len(payload)

    def mark_attempt(self, symbol: str, error: str | None = None) -> None:
        self.initialize()
        now = datetime.now(timezone.utc).isoformat()
        with _db_lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO symbol_refresh(symbol, last_attempt_at, last_error)
                VALUES (?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    last_attempt_at=excluded.last_attempt_at,
                    last_error=excluded.last_error
                """,
                (symbol, now, error),
            )

    def refresh_metadata(self, symbols: list[str]) -> dict[str, dict]:
        if not symbols or not self.path.exists():
            return {}
        self.initialize()
        placeholders = ",".join("?" for _ in symbols)
        with _db_lock, self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT symbol, last_attempt_at, last_success_at, last_session_date, last_error
                FROM symbol_refresh WHERE symbol IN ({placeholders})
                """,
                symbols,
            ).fetchall()
        return {
            row[0]: {
                "last_attempt_at": row[1],
                "last_success_at": row[2],
                "last_session_date": row[3],
                "last_error": row[4],
            }
            for row in rows
        }

    def fingerprint(self) -> tuple | None:
        """Cheap identity of the current stored data.

        WAL commits land in ``-wal`` and only reach the main file on a
        checkpoint, so all three files are folded in; otherwise a background
        merge could leave a reader looking at a stale snapshot.
        """
        parts = []
        for candidate in (
            self.path,
            Path(f"{self.path}-wal"),
            Path(f"{self.path}-shm"),
        ):
            try:
                stat = candidate.stat()
            except OSError:
                parts.append(None)
                continue
            parts.append((stat.st_mtime_ns, stat.st_size))
        return tuple(parts)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection


def _number(value):
    try:
        number = float(value)
        return number if pd.notna(number) else None
    except (TypeError, ValueError):
        return None
