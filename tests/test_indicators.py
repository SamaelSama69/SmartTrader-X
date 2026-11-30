"""Regression tests for Indian indicator calculations (no network)."""

import numpy as np
import pandas as pd

from utils.indian_indicators import calculate_supertrend, calculate_vwap


def _trend_frame(direction: int, n: int = 120) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=n, freq="B")
    closes = np.linspace(100, 220, n) if direction > 0 else np.linspace(220, 100, n)
    return pd.DataFrame({
        "Open": closes,
        "High": closes * 1.01,
        "Low": closes * 0.99,
        "Close": closes,
        "Volume": np.full(n, 1_000_000),
    }, index=index)


def test_supertrend_marks_a_rising_series_as_uptrend():
    st = calculate_supertrend(_trend_frame(1))
    assert st["direction"].iloc[-1] == 1


def test_supertrend_marks_a_falling_series_as_downtrend():
    st = calculate_supertrend(_trend_frame(-1))
    assert st["direction"].iloc[-1] == -1


def test_daily_vwap_is_cumulative_not_a_single_day_average():
    df = _trend_frame(1)
    vwap = calculate_vwap(df)
    # A cumulative daily VWAP lags a steady uptrend. A per-day reset would equal
    # the final close, which made "price above VWAP" meaningless on daily bars.
    assert vwap.iloc[-1] < df["Close"].iloc[-1] * 0.85


def test_vwap_treats_non_datetime_index_as_daily():
    """A RangeIndex must not be mistaken for intraday bars."""
    df = _trend_frame(1).reset_index(drop=True)
    vwap = calculate_vwap(df)
    assert vwap.iloc[-1] < df["Close"].iloc[-1] * 0.85
