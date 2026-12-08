"""Day-change reconstruction must ignore gaps in the daily price series."""

import pandas as pd

from utils.day_change import (
    fetch_day_change_map,
    pct_change_from_closes,
    session_closes,
)


def _frame(dates, closes):
    return pd.DataFrame({"Close": closes}, index=pd.to_datetime(dates))


def test_pct_change_from_closes():
    frame = _frame(["2026-12-07", "2026-12-08"], [100.0, 102.0])
    assert pct_change_from_closes(frame["Close"]) == 2.0


def test_session_closes_keeps_last_bar_per_day():
    frame = _frame(
        ["2026-12-07 09:15", "2026-12-07 15:15", "2026-12-08 09:15"],
        [100.0, 101.0, 103.0],
    )
    out = session_closes(frame["Close"])
    assert list(out.values) == [101.0, 103.0]


def test_missing_daily_session_does_not_become_a_two_day_move():
    """BRITANNIA lost its 2026-12-07 daily bar; intraday still has it.

    Daily would compare 2026-12-04 (4898) with 2026-12-08 (5001.9) and report
    +2.12%. The true last-session move is measured from the 2026-12-07 close.
    """

    def fake_download(tickers, period=None, interval=None, **kwargs):
        if interval == "1h":
            return _frame(
                ["2026-12-04 15:15", "2026-12-07 15:15", "2026-12-08 15:15"],
                [4898.0, 4917.0, 5000.0],
            )
        return _frame(["2026-12-04", "2026-12-08"], [4898.0, 5001.9])

    result = fetch_day_change_map(["BRITANNIA.NS"], download=fake_download)

    assert result["BRITANNIA.NS"] == round((5000.0 - 4917.0) / 4917.0 * 100, 2)
    assert result["BRITANNIA.NS"] < 2.0  # not the stale +2.12% two-day move


def test_falls_back_to_daily_when_intraday_is_empty():
    calls = []

    def fake_download(tickers, period=None, interval=None, **kwargs):
        calls.append(interval)
        if interval == "1h":
            return pd.DataFrame()
        return _frame(["2026-12-07", "2026-12-08"], [100.0, 105.0])

    result = fetch_day_change_map(["TCS.NS"], download=fake_download)

    assert result["TCS.NS"] == 5.0
    assert calls[0] == "1h"  # intraday attempted first, then daily fallback
    assert None in calls
