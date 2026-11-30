from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

def test_goto_testing_lab_remembers_recommendation_ticker():
    from recommender.nav import goto

    state = SimpleNamespace()
    with patch("recommender.nav.st.session_state", state):
        goto("🧪 Testing Lab", "AAREYDRUGS.NS")

    assert state.nav == "🧪 Testing Lab"
    assert state.lab_ticker == "AAREYDRUGS.NS"
    assert state.ticket_ticker == "AAREYDRUGS.NS"


def test_walkthrough_choices_include_book_tickers_outside_static_market_universe():
    from recommender.nav import walkthrough_ticker_options

    book = SimpleNamespace(
        recommendations=[
            SimpleNamespace(ticker="AAREYDRUGS.NS", action="buy"),
            SimpleNamespace(ticker="AARON.NS", action="buy"),
            SimpleNamespace(ticker="NOPE.NS", action="hold"),
        ]
    )

    assert walkthrough_ticker_options(["RELIANCE.NS"], book) == [
        "RELIANCE.NS",
        "AAREYDRUGS.NS",
        "AARON.NS",
    ]
