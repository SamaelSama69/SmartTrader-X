"""Reconstruct the latest day's percentage change for a set of tickers.

``yfinance``'s daily endpoint occasionally omits the most recent completed
session for individual names. On 2026-12-08, for example, BRITANNIA.NS and
NESTLEIND.NS had no 2026-12-07 daily bar even though both traded that day
(their intraday history does include it). Comparing the last two *daily*
closes then measures a two-session move, which showed up as a wrong "day
change" in the Strategy Scanner.

This module prefers the continuous intraday series, taking the last close of
each session, and only falls back to daily bars when intraday data is absent.
Keeping the logic here (instead of inside the Streamlit page) makes it
testable without starting the dashboard.
"""

from __future__ import annotations

from typing import Callable, Optional

import pandas as pd
import yfinance as yf

import logging

logger = logging.getLogger(__name__)


def pct_change_from_closes(close) -> Optional[float]:
    """Percent change between the last two closes of a series."""
    close = close.dropna()
    if len(close) < 2:
        return None
    prev, last = float(close.iloc[-2]), float(close.iloc[-1])
    return round((last - prev) / prev * 100, 2) if prev > 0 else None


def session_closes(frame):
    """Last close for each trading session (one value per calendar date)."""
    close = frame.dropna()
    if close.empty:
        return close
    return close.groupby(close.index.date).last()


def _closes_for(data, ticker: str, single: bool):
    return data['Close'] if single else data[ticker]['Close']


def fetch_day_change_map(
    tickers,
    download: Optional[Callable] = None,
) -> dict:
    """Return ``{ticker: percent_change or None}`` for the latest session.

    ``download`` is injectable for tests; it defaults to ``yf.download``.
    """
    tick_list = list(tickers or ())
    if not tick_list:
        return {}
    download = download or yf.download
    single = len(tick_list) == 1

    changes: dict = {}
    try:
        intraday = download(
            tick_list, period='5d', interval='1h', progress=False,
            auto_adjust=True, group_by='ticker', threads=True,
        )
    except Exception as exc:
        logger.error("Error fetching intraday day changes: %s", exc)
        intraday = None

    if intraday is not None and not getattr(intraday, 'empty', True):
        for tk in tick_list:
            try:
                changes[tk] = pct_change_from_closes(
                    session_closes(_closes_for(intraday, tk, single))
                )
            except Exception:
                changes[tk] = None

    # Fall back to daily bars for anything intraday could not cover.
    missing = [tk for tk in tick_list if changes.get(tk) is None]
    if missing:
        try:
            daily = download(
                missing, period='10d', progress=False, auto_adjust=True,
                group_by='ticker', threads=True,
            )
        except Exception as exc:
            logger.error("Error fetching daily day changes: %s", exc)
            daily = None
        if daily is not None and not getattr(daily, 'empty', True):
            only_one = len(missing) == 1
            for tk in missing:
                try:
                    changes[tk] = pct_change_from_closes(
                        _closes_for(daily, tk, only_one)
                    )
                except Exception:
                    changes[tk] = None
    return changes
