"""Small navigation helpers shared by the dashboard pages."""

from __future__ import annotations

import streamlit as st


_KEEP = object()


def walkthrough_ticker_options(market_tickers, book):
    """Keep recommendation names selectable even when outside the lab universe."""
    options = list(market_tickers)
    for item in getattr(book, "recommendations", []) if book else []:
        if item.action == "buy" and item.ticker not in options:
            options.append(item.ticker)
    return options


def goto(page: str, ticker: str | None | object = _KEEP) -> None:
    """Move the sidebar to ``page`` on the next run.

    Use this as a button callback. Streamlit runs callbacks before the script,
    so assigning the keyed navigation widget here is allowed. ``ticker`` is
    remembered so the Costs and Holdings pages can prefill the ticket. Omit it
    to keep the carried ticket; pass ``None`` to clear a stale one.
    """
    st.session_state.nav = page
    if ticker is _KEEP:
        return
    st.session_state.ticket_ticker = ticker
    if ticker and page in {"🧪 Testing Lab", "?? Testing Lab"}:
        st.session_state.lab_ticker = ticker


def current_ticket():
    """The buy row for the ticker the investor is currently working on."""
    book = st.session_state.get("rec_book")
    ticker = st.session_state.get("ticket_ticker")
    if book is None or not ticker:
        return None
    for item in getattr(book, "recommendations", []):
        if item.ticker == ticker and item.action == "buy":
            return item
    return None
