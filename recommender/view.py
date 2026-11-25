"""Streamlit page for the recommendation book."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from recommender.brief import BriefError, write_notes
from recommender.costs import BROKERS, quote
from recommender.data import demo_frames, fetch_closes, sector_map
from recommender.engine import recommend
from recommender.ledger import load_book
from recommender.llm import configured, reachable
from recommender.models import InvestorProfile
from recommender.nav import goto
from recommender.performance import summarize


def render_recommendations() -> None:
    st.subheader("Recommendations")
    st.caption(
        "Step 1 of the flow: size the book. Then walk the names through the Testing Lab (step 2), "
        "price the ticket on Costs (step 3), place it in your broker app, and record it on Holdings (step 4). "
        "This page does not place orders."
    )
    with st.expander("What the columns mean"):
        st.markdown(
            "- **Sleeve `trade`** — a 15-day idea. The stop sits 4–12% under the last price and the target is twice that distance above it.\n"
            "- **Sleeve `invest`** — a 180-day idea. The stop sits 8–20% under the last price and the target is 20% above it.\n"
            "- **Price** — the last close used for sizing.\n"
            "- **Weight** — the share of your capital this line would use.\n"
            "- **Amount / Shares** — the rupees and whole shares to buy. Fractional shares are not possible, so small capital can leave a name out.\n"
            "- **Stop / Target / Hold days** — the exit plan. Place these as GTT orders in your broker app on the day you buy."
        )

    saved = st.session_state.get("rec_profile")
    saved_risk = saved.risk if saved else "balanced"
    saved_horizon = saved.horizon if saved else "both"

    capital, risk, horizon, use_live = st.columns([1.2, 1, 1, 1])
    with capital:
        amount = st.number_input(
            "Capital (INR)",
            min_value=10_000.0,
            value=float(saved.capital) if saved else 500_000.0,
            step=50_000.0,
            help="Whole shares only. Below about INR 50,000, most NSE large caps cost more than their slice of the book.",
        )
    with risk:
        risk_level = st.selectbox(
            "Risk",
            ["conservative", "balanced", "growth"],
            index=["conservative", "balanced", "growth"].index(saved_risk),
            format_func=lambda key: {
                "conservative": "conservative (45% cash)",
                "balanced": "balanced (25% cash)",
                "growth": "growth (10% cash)",
            }[key],
        )
    with horizon:
        horizon_choice = st.selectbox(
            "Horizon",
            ["both", "investment", "trading"],
            index=["both", "investment", "trading"].index(saved_horizon),
            format_func=lambda key: {
                "both": "both sleeves",
                "investment": "investment only (180 days)",
                "trading": "trading only (15 days)",
            }[key],
        )
    with use_live:
        live = st.checkbox("Live NSE prices", value=bool(st.session_state.get("rec_live")))
        max_names = st.number_input(
            "Names", min_value=1, max_value=12, value=int(saved.max_names) if saved else 6
        )

    profile = InvestorProfile(
        capital=float(amount),
        risk=risk_level,
        horizon=horizon_choice,
        max_names=int(max_names),
    )

    if st.button("Build book", type="primary"):
        try:
            frames = fetch_closes() if live else demo_frames()
        except Exception as exc:
            st.error(f"Price download failed: {exc}")
            return
        if not frames:
            st.error("No prices came back. Uncheck live prices to use the sample market.")
            return
        st.session_state.rec_book = recommend(frames, profile, sectors=sector_map(list(frames)))
        st.session_state.rec_capital = float(amount)
        st.session_state.rec_live = bool(live)
        st.session_state.rec_profile = profile

    book = st.session_state.get("rec_book")
    if book is None:
        st.info("Set the profile, then build the book. Leave live prices off to use the sample market. A local model is not required.")
        return
    capital_used = float(st.session_state.get("rec_capital", amount))
    source = "live NSE prices" if st.session_state.get("rec_live") else "sample market"
    st.caption(
        f"Built for INR {book.profile.capital:,.0f} · {book.profile.risk} · {book.profile.horizon} · "
        f"{book.profile.max_names} names · {source} · {book.as_of}"
    )
    if not st.session_state.get("rec_live"):
        st.warning(
            "This book uses the built-in sample market, not live NSE prices. "
            "Tick **Live NSE prices** and press **Build book** before you use any number here for an order."
        )
    if book.profile != profile:
        st.warning(
            "The inputs above have changed since this book was built. The table below is the old book. "
            "Press **Build book** to refresh it."
        )

    cash_col, regime_col, count_col = st.columns(3)
    cash_col.metric("Cash left", f"INR {book.cash_amount:,.0f}", f"{book.cash_weight:.0%}")
    regime_col.metric("Regime", book.regime.replace("_", " ").title())
    buys = [item for item in book.recommendations if item.action == "buy"]
    count_col.metric("Buys", str(len(buys)))

    table = pd.DataFrame(
        [
            {
                "Ticker": item.ticker,
                "Action": item.action.upper(),
                "Sleeve": item.sleeve,
                "Sector": item.sector,
                "Price": item.last_price,
                "Weight": f"{item.weight:.0%}",
                "Amount (INR)": item.amount,
                "Shares": item.shares,
                "Stop (INR)": item.stop,
                "Target (INR)": item.target,
                "Hold days": item.horizon_days,
            }
            for item in book.recommendations
        ]
    )
    if not table.empty:
        for column in ("Price", "Amount (INR)", "Shares", "Stop (INR)", "Target (INR)", "Hold days"):
            table[column] = pd.to_numeric(table[column], errors="coerce")
    st.dataframe(table, hide_index=True, width="stretch")

    left_out = list(getattr(book, "left_out", []))
    if left_out:
        cheapest = left_out[0]
        if len(left_out) == 1:
            detail = "One ranked name was left out because one share costs more than its slice."
        else:
            detail = f"{len(left_out)} of the ranked names were left out because one share costs more than its slice."
        if not buys:
            st.error(
                f"No ranked name fits as a whole share at INR {book.profile.capital:,.0f}. "
                f"The cheapest is {cheapest.ticker}: one share costs INR {cheapest.last_price:,.0f}, "
                f"and about INR {cheapest.capital_needed:,.0f} of capital would carry it."
            )
        elif len(buys) == 1 and book.profile.max_names > 1:
            st.warning(
                f"Only {buys[0].ticker} fits at INR {book.profile.capital:,.0f}. {detail} "
                f"The cheapest to add is {cheapest.ticker} at about INR {cheapest.capital_needed:,.0f} of capital."
            )
        else:
            st.warning(
                f"{detail} The cheapest to add is {cheapest.ticker} at about "
                f"INR {cheapest.capital_needed:,.0f} of capital."
            )
        with st.expander(f"Left out ({len(left_out)}) — what would it take?"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Ticker": row.ticker,
                            "Sector": row.sector,
                            "One share (INR)": row.last_price,
                            "Capital needed (INR)": row.capital_needed,
                        }
                        for row in left_out
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Capital needed is approximate. It re-spreads the same risk budget while keeping whole shares. "
                "Reducing the number of names also gives each name a larger slice."
            )
    elif not buys:
        st.error(
            "No name cleared this profile's score and whole-share rules. Try a different risk or horizon, "
            "or build with more capital."
        )
    elif len(buys) == 1 and book.profile.max_names > 1:
        st.warning(
            f"This is a one-name book with {book.cash_weight:.0%} in cash at INR {book.profile.capital:,.0f}. "
            "The other ranked names either did not clear this profile's score or could not be bought as "
            "whole shares. Try more capital, or fewer names."
        )

    if buys:
        st.divider()
        st.subheader("Step 2 · Walkthrough test")
        st.caption(
            "Before spending money, run the name through the Testing Lab. A past that cannot survive its own history "
            "is not a trade. The lab opens with the ticker already selected."
        )
        lab_cols = st.columns(min(len(buys), 4))
        for index, item in enumerate(buys):
            with lab_cols[index % len(lab_cols)]:
                st.button(
                    f"Test {item.ticker} ↗",
                    key=f"lab_{item.ticker}",
                    width="stretch",
                    on_click=goto,
                    args=("🧪 Testing Lab", item.ticker),
                )
        st.caption(
            "When the test is done: **Costs** prices the ticket, your broker app places the order, "
            "**Holdings** records it."
        )

    for item in book.recommendations:
        label = f"{item.action.upper()} {item.ticker} — {item.sleeve}"
        with st.expander(label):
            for line in item.reasons:
                st.write(line)
            for line in item.risks:
                st.caption(line)

    if book.notes:
        with st.expander("Book notes", expanded=bool(book.notes[2:])):
            for note in book.notes:
                st.write(note)

    _ask_model(book, capital_used)


def _ask_model(book, capital: float) -> None:
    st.divider()
    st.caption("Asking the local model is optional. A note is not a change to the book, and this page does not place an order.")
    desk = st.selectbox(
        "Cost platform for the note",
        list(BROKERS),
        format_func=lambda key: BROKERS[key].name,
        key="note_platform",
    )
    if not st.button("Ask the local model"):
        return
    if not configured():
        st.info("No model is configured. The book is already complete. Set QWEN_MODEL only if you want a note.")
        return
    if not reachable():
        st.error("The model server was not reached. The book is unchanged.")
        return
    trip = quote(desk, capital)
    try:
        notes = write_notes(
            book.to_dict(),
            {
                "platform": trip.platform,
                "product": trip.product,
                "buy_value": trip.buy_value,
                "total": trip.total,
                "cost_share": round(trip.cost_share, 6),
            },
            mix=_holdings_mix(),
        )
    except BriefError as exc:
        st.error(str(exc))
        return
    for title in ("trend", "cost", "news"):
        st.subheader(title.title())
        st.write(notes[title])


def _holdings_mix() -> dict | None:
    path = Path("output") / "holdings.json"
    if not path.exists():
        return None
    rows = []
    for item in load_book(path):
        rows.append(
            {
                "name": item.name,
                "platform": item.platform,
                "kind": item.kind,
                "invested": item.invested(),
                "value": item.market_value(item.average_price),
            }
        )
    if not rows:
        return None
    return summarize(rows)

