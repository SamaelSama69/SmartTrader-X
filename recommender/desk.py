"""Live desk, platform costs, and the holdings book.

None of these pages places an order. A name that clears the cost of a
round trip is a screen, not a promised profit.
"""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from recommender.costs import BROKERS, SCHEDULE_AS_OF, compare, minimum_ticket, quote
from recommender.data import DEFAULT_UNIVERSE, as_ohlcv, demo_frames, fetch_closes, fetch_history
from recommender.funds import SCHEMES, fee_hurdle, fetch_nav, fund_exit
from recommender.indicators import atr, bollinger, review
from recommender.ledger import Holding, add_or_merge_holding, load_book, replace_holding, sample_book, save_book
from recommender.market_clock import session
from recommender.nav import current_ticket, goto
from recommender.performance import summarize
from recommender.watch import Watch, load_watch, save_watch

BOOK_PATH = Path(os.environ.get("SMARTTRADER_HOLDINGS_PATH", "output/holdings.json"))
WATCH_PATH = Path(os.environ.get("SMARTTRADER_WATCHLIST_PATH", "output/watchlist.json"))
_BOOK_PATH_OVERRIDE: Path | None = None
_WATCH_PATH_OVERRIDE: Path | None = None


def set_data_paths_for_testing(book_path: Path | None, watch_path: Path | None) -> None:
    """Override local ledgers for isolated UI tests."""
    global _BOOK_PATH_OVERRIDE, _WATCH_PATH_OVERRIDE
    _BOOK_PATH_OVERRIDE = book_path
    _WATCH_PATH_OVERRIDE = watch_path


def _book_path() -> Path:
    return _BOOK_PATH_OVERRIDE or BOOK_PATH


def _watch_path() -> Path:
    return _WATCH_PATH_OVERRIDE or WATCH_PATH


def _watch_only_mode() -> bool:
    return os.environ.get("SMARTTRADER_WATCH_ONLY", "").lower() in {"1", "true", "yes"}
DISCLAIMER = (
    "Research screen only. Costs are a working schedule, not a broker contract. "
    "No ticket size and no indicator makes a profit certain. This page does not place an order."
)


def render_home() -> None:
    st.subheader("Home")
    st.caption(DISCLAIMER)
    clock = session()
    if clock["state"] == "open":
        st.success(f"NSE cash session is open. {clock['as_of']}. {clock['reason']}.")
    elif clock["state"] == "holiday":
        st.warning(f"NSE is shut for a holiday. {clock['as_of']}.")
    else:
        st.info(f"NSE cash session is closed. {clock['as_of']}. {clock['reason']}.")

    holdings = load_book(_book_path())

    with st.expander("New here? Follow the four-step flow", expanded=not holdings):
        st.markdown(
            "1. **Recommendations** — set capital, risk and horizon, then build the book.\n"
            "2. **Testing Lab** — run the walkthrough on a name before you spend money.\n"
            "3. **Costs** — price the round trip. Then place the delivery buy and its GTT stop and target "
            "in your broker app; this app never places an order.\n"
            "4. **Holdings** — record the fill, then track it here and on the watchlist."
        )
        step1, step2, step3, step4 = st.columns(4)
        step1.button(
            "1 · Build a book",
            key="home_to_recs",
            width="stretch",
            on_click=goto,
            args=("Recommendations",),
        )
        step2.button(
            "2 · Test a name",
            key="home_to_lab",
            width="stretch",
            on_click=goto,
            args=("🧪 Testing Lab",),
        )
        step3.button(
            "3 · Price the costs",
            key="home_to_costs",
            width="stretch",
            on_click=goto,
            args=("Costs",),
        )
        step4.button(
            "4 · Record a holding",
            key="home_to_holdings",
            width="stretch",
            on_click=goto,
            args=("Holdings",),
        )

    if holdings:
        marks = _marks(holdings)
        rows = []
        for item in holdings:
            mark = marks.get((item.kind, item.symbol), item.average_price)
            value = item.market_value(mark)
            exit_cost = _exit_cost(item, value, True)
            rows.append(
                {
                    "name": item.name,
                    "platform": _platform_name(item.platform),
                    "kind": item.kind,
                    "invested": item.invested(),
                    "value": value,
                    "exit": exit_cost,
                    "net P&L": round(value - exit_cost - item.invested(), 2),
                }
            )
        report = summarize(rows)
        net_total = round(sum(row["net P&L"] for row in report["lines"]), 2)
        net_return = net_total / report["invested"] if report["invested"] else 0.0
        invested, marked, result, net, top = st.columns(5)
        invested.metric("Invested", f"INR {report['invested']:,.0f}")
        marked.metric("Marked value", f"INR {report['value']:,.0f}")
        result.metric("Open result", f"INR {report['pnl']:,.0f}", f"{report['return']:.1%}")
        net.metric("After exit", f"INR {net_total:,.0f}", f"{net_return:.1%}")
        top.metric("Largest line", report["top_name"] or "—", f"{report['top_weight']:.0%}")
        if report["top_weight"] >= 0.25:
            st.warning(
                f"{report['top_name']} is {report['top_weight']:.0%} of the marked book. "
                "A book this concentrated moves with one name. The exit cost of that line is in the table."
            )
        table = pd.DataFrame(report["lines"])
        table["weight"] = table["weight"].map(lambda weight: f"{weight:.0%}")
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            "Marks on this page are the latest NSE close from Yahoo Finance, cached for a minute. "
            "A line with no live price is marked at what you paid, and the page says so. "
            "The net column is the open result once that line's sell charges are paid."
        )
    else:
        st.info("The holdings book is empty. Add a line on Holdings, or load the sample there, and the mix shows up here.")

    st.subheader("Watchlist")
    st.caption("A price above or below is checked when this page opens. It is not an order and it is not emailed.")
    if "watch" not in st.session_state:
        st.session_state.watch = load_watch(_watch_path())
    with st.form("add_watch"):
        symbol, above, below = st.columns(3)
        with symbol:
            ticker = st.text_input("Symbol", value="RELIANCE")
        with above:
            high = st.number_input("Alert if at or above", min_value=0.0, value=0.0, step=1.0)
        with below:
            low = st.number_input("Alert if at or below", min_value=0.0, value=0.0, step=1.0)
        submitted = st.form_submit_button("Add to watch", type="primary")
    rows = list(st.session_state.watch)
    if submitted:
        try:
            rows.append(Watch(ticker, above=high or None, below=low or None))
            _store_watch(rows)
        except ValueError as exc:
            st.error(str(exc))
    if not rows:
        return
    prices = _watch_prices([item.symbol for item in rows])
    board = []
    for item in rows:
        price = prices.get(item.symbol)
        board.append(
            {
                "Symbol": item.symbol,
                "Last": None if price is None else round(price, 2),
                "Above": item.above,
                "Below": item.below,
                "Alert": "no mark" if price is None else item.status(price),
            }
        )
    frame = pd.DataFrame(board)
    for column in ("Last", "Above", "Below"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    st.dataframe(frame, hide_index=True, width="stretch")
    labels = [item.symbol for item in rows]
    drop = st.selectbox("Remove from watch", labels)
    if st.button("Remove watch"):
        rows.pop(labels.index(drop))
        _store_watch(rows)
        st.rerun()


def render_live_desk() -> None:
    st.subheader("Live desk")
    st.caption(DISCLAIMER)

    sample_names = sorted({key.replace(".NS", "") for key in demo_frames()})
    symbol, platform, product, ticket, live = st.columns([1.4, 1, 1, 1, 0.8])
    with live:
        use_live = st.checkbox("Live NSE prices", value=True, key="live_desk_prices")
    names = list(DEFAULT_UNIVERSE) if use_live else sample_names
    with symbol:
        ticker = st.selectbox("Symbol", names, index=0)
    with platform:
        desk = st.selectbox("Platform", list(BROKERS), format_func=lambda key: BROKERS[key].name)
    with product:
        kind = st.selectbox("Product", ["delivery", "intraday"], format_func=str.title)
    with ticket:
        amount = st.number_input("Ticket (INR)", min_value=500.0, value=25_000.0, step=1_000.0)

    if not st.button("Open chart", type="primary"):
        st.info("Pick a symbol and a platform, then open the chart. Live NSE prices are on by default; turn them off only for a sample demonstration.")
        return

    trip = quote(desk, float(amount), product=kind)
    frames = _panel(use_live)
    chosen = _frame_for(frames, ticker, use_live)
    if chosen is None or chosen.empty:
        st.error("No prices for that symbol. Uncheck live prices to use the sample market.")
        return

    candles = chosen if {"Open", "High", "Low"}.issubset(chosen.columns) else as_ohlcv(chosen["Close"])
    reading = review(candles["Close"], trip.cost_share)
    if reading is None:
        st.error("That history is shorter than 60 sessions, so the indicators are not drawn.")
        return

    _metrics(reading, trip)
    st.plotly_chart(_chart(candles, reading), width="stretch")
    last_range = atr(candles).dropna()
    if not last_range.empty:
        st.caption(f"Average true range, 14 sessions: {float(last_range.iloc[-1]):.2f}. That is how far a typical day has been moving, not a target.")
    if reading["cleared"]:
        st.success(reading["note"])
    else:
        st.warning(reading["note"])

    rows = []
    for name, frame in frames.items():
        item = review(frame["Close"], trip.cost_share)
        if item is None:
            continue
        rows.append(
            {
                "Ticker": name,
                "Last": item["last"],
                "RSI": item["rsi"],
                "20-day move": f"{item['ret_20']:.1%}",
                "Clears cost": "Yes" if item["cleared"] else "No",
            }
        )
    if rows:
        st.caption(f"Same ticket on {BROKERS[desk].name}, {kind}. A yes means the recent swing beat the round trip.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_costs() -> None:
    st.subheader("What the platforms charge")
    st.caption("Step 3 · Price the ticket before you place it.")
    st.caption(DISCLAIMER)
    st.caption(SCHEDULE_AS_OF)

    ticket = current_ticket()
    if ticket and not _watch_only_mode():
        st.info(
            f"Ticket from your book: **{ticket.ticker}** · {ticket.shares} share(s) · "
            f"about INR {ticket.amount:,.0f}. The buy value below is prefilled; change it to your actual fill."
        )
        st.caption(
            f"Plan from the book: stop INR {ticket.stop:,.2f} · target INR {ticket.target:,.2f} · "
            f"review after {ticket.horizon_days} days."
        )
        if not st.session_state.get("rec_live"):
            st.warning(
                "This ticket came from the sample market, not live NSE prices. "
                "Rebuild the book with **Live NSE prices** ticked before you place an order."
            )
        st.caption(
            f"Research levels from the recommendation: stop INR {ticket.stop:,.2f} · "
            f"target INR {ticket.target:,.2f}. These are not broker orders."
        )
        if st.session_state.get("cost_prefill") != ticket.ticker:
            st.session_state.cost_amount = max(500.0, float(ticket.amount))
            st.session_state.cost_prefill = ticket.ticker
    if "cost_amount" not in st.session_state:
        st.session_state.cost_amount = 100_000.0

    platform, product, amount_col, move_col, share_col = st.columns([1, 1, 1, 1, 1])
    with platform:
        desk = st.selectbox("Platform", list(BROKERS), format_func=lambda key: BROKERS[key].name, key="cost_platform")
    with product:
        kind = st.selectbox("Product", ["delivery", "intraday"], format_func=str.title, key="cost_product")
    with amount_col:
        amount = st.number_input("Buy value (INR)", min_value=500.0, step=5_000.0, key="cost_amount")
    with move_col:
        move = st.slider("Illustrated rise", min_value=0.0, max_value=0.20, value=0.05, step=0.01)
    with share_col:
        share = st.slider("Cost limit (share of the ticket)", min_value=0.002, max_value=0.02, value=0.005, step=0.001)

    sell = float(amount) * (1 + float(move))
    trip = quote(desk, float(amount), sell, kind)
    gross = sell - float(amount)
    net = gross - trip.total
    floor = minimum_ticket(desk, kind, float(share))

    charges, net_col, floor_col, amc_col = st.columns(4)
    charges.metric("Round trip", f"INR {trip.total:,.0f}", f"{trip.cost_share:.2%} of the buy")
    net_col.metric("Left after that rise", f"INR {net:,.0f}", f"gross INR {gross:,.0f}")
    floor_col.metric(
        "Smallest ticket under the limit",
        "Not reachable" if floor is None else f"INR {floor:,.0f}",
    )
    amc_col.metric("Yearly AMC", f"INR {BROKERS[desk].amc_yearly:,.0f}")
    st.caption(BROKERS[desk].note)
    st.caption(
        "The rise is an illustration of a price you already chose. "
        "The smallest ticket is where a flat exit stays inside the cost limit. "
        "Below it, fees take a larger share. Above it, they take a smaller share. "
        "Neither side is a gain you can count on. "
        f"At this ticket the price has to rise about {trip.cost_share:.2%} before a sale returns the cash you put in."
    )

    lines = pd.DataFrame(
        [{"Side": line.side.title(), "Charge": line.label, "INR": round(line.amount, 2)} for line in trip.lines if line.amount]
    )
    st.dataframe(lines, hide_index=True, width="stretch")

    board = []
    for other in compare(float(amount), sell, kind):
        board.append(
            {
                "Platform": BROKERS[other.platform].name,
                "Charges": round(other.total, 2),
                "Share": f"{other.cost_share:.2%}",
                "Left after the rise": round(gross - other.total, 2),
            }
        )
    st.dataframe(pd.DataFrame(board), hide_index=True, width="stretch")

    if ticket:
        st.button(
            "Continue to Holdings →",
            key="costs_to_holdings",
            type="primary",
            on_click=goto,
            args=("Holdings", ticket.ticker),
        )

    st.divider()
    st.subheader("Mutual fund minimums")
    st.caption(
        "A direct plan on Groww, Zerodha Coin, Upstox, Angel One, Shoonya, or the fund house "
        "uses the same expense ratio. The SIP floor is the smallest amount the AMC will take. "
        "Paying it does not create a profit. The expense ratio is already inside the NAV."
    )
    code = st.selectbox("Scheme", list(SCHEMES), format_func=lambda key: SCHEMES[key].name)
    early = st.checkbox("Redeem inside the exit-load window", value=True)
    item = SCHEMES[code]
    hurdle = fee_hurdle(code, early)
    sip, lump, drag, load = st.columns(4)
    sip.metric("Minimum SIP", f"INR {item.min_sip:,.0f}")
    lump.metric("Minimum lump sum", f"INR {item.min_lumpsum:,.0f}")
    drag.metric("Expense ratio", f"{item.expense_ratio:.2%}")
    load.metric("Rise that clears stamp and load", f"{hurdle['rise_to_clear_fees']:.2%}")
    window = "no exit load" if item.exit_days == 0 else f"{item.exit_load:.0%} if sold within {item.exit_days} days"
    st.caption(f"{item.category}. Riskometer: {item.risk}. Exit: {window}. Check the latest factsheet before you send money.")


def render_holdings() -> None:
    st.subheader("Holdings")
    st.caption("Step 4 · Record the fill after your broker confirms it.")
    st.caption(
        "A book of what each person holds on each platform. It stays in output/holdings.json on this machine. "
        "Marks are the latest NSE close from Yahoo Finance, or the latest fund NAV from mfapi.in. "
        "It does not place an order."
    )
    if "holdings" not in st.session_state:
        st.session_state.holdings = load_book(_book_path())

    ticket = current_ticket()
    if ticket:
        st.info(
            f"Recording **{ticket.ticker}** from your book: {ticket.shares} share(s) at about "
            f"INR {ticket.last_price:,.2f}. Change the average price to your actual fill, including charges."
        )
        if not st.session_state.get("rec_live"):
            st.warning(
                "These prefilled numbers came from the sample market, not live NSE prices. "
                "Enter the units and average price from your broker confirmation."
            )
    default_ticker = ticket.ticker.replace(".NS", "") if ticket else "RELIANCE"
    default_units = float(ticket.shares) if ticket else 1.0
    default_price = float(ticket.last_price) if ticket else 100.0

    inside_load = st.checkbox("Value fund exits inside the load window", value=True)

    with st.form("add_holding"):
        holder, platform, kind = st.columns(3)
        with holder:
            person = st.text_input("Holder", value="Primary")
        with platform:
            desk = st.selectbox("Platform", [*BROKERS.keys(), "amc"], format_func=_platform_name)
        with kind:
            asset = st.selectbox("Kind", ["equity", "fund"], format_func=str.title)
        symbol, units, average = st.columns(3)
        with symbol:
            if asset == "fund":
                picked = st.selectbox("Scheme", list(SCHEMES), format_func=lambda key: SCHEMES[key].name)
                name = SCHEMES[picked].name
                token = picked
            else:
                token = st.text_input("Ticker", value=default_ticker)
                name = token
                picked = token
        with units:
            count = st.number_input("Units", min_value=0.001, value=default_units, step=1.0)
        with average:
            paid = st.number_input("Average price", min_value=0.01, value=default_price, step=0.05)
        fill_col, stop_col, target_col = st.columns(3)
        with fill_col:
            fill_date = st.date_input("Fill date", value=date.today())
        with stop_col:
            planned_stop = st.number_input(
                "Planned stop (INR)", min_value=0.0,
                value=float(ticket.stop) if ticket and asset == "equity" else 0.0,
                step=0.05,
            )
        with target_col:
            planned_target = st.number_input(
                "Planned target (INR)", min_value=0.0,
                value=float(ticket.target) if ticket and asset == "equity" else 0.0,
                step=0.05,
            )
        add, sample, clear = st.columns(3)
        with add:
            submitted = st.form_submit_button("Add holding", type="primary")
        with sample:
            use_sample = st.form_submit_button("Load sample book")
        with clear:
            wipe = st.form_submit_button("Clear book")

    holdings: list[Holding] = list(st.session_state.holdings)
    if submitted:
        try:
            added_holding = Holding(
                    person, desk, asset, token if asset == "equity" else picked, name,
                    float(count), float(paid), fill_date.isoformat(),
                    float(planned_stop) or None if asset == "equity" else None,
                    float(planned_target) or None if asset == "equity" else None,
                )
            holdings = add_or_merge_holding(holdings, added_holding)
            _store(holdings)
            st.session_state.ticket_ticker = None
        except ValueError as exc:
            st.error(str(exc))
    if use_sample:
        holdings = sample_book()
        _store(holdings)
    if wipe:
        holdings = []
        _store(holdings)

    if not holdings:
        st.info("The book is empty. Add a holding or load the sample.")
        return

    marks = _marks(holdings)
    rows = []
    by_holder: dict[str, float] = {}
    for item in holdings:
        mark = marks.get((item.kind, item.symbol), item.average_price)
        value = item.market_value(mark)
        exit_cost = _exit_cost(item, value, inside_load)
        by_holder[item.holder] = by_holder.get(item.holder, 0.0) + value
        rows.append(
            {
                "Holder": item.holder,
                "Platform": _platform_name(item.platform),
                "Name": item.name,
                "Fill date": item.fill_date,
                "Units": item.units,
                "Invested": item.invested(),
                "Mark": round(mark, 2),
                "Value": value,
                "Open P&L": item.unrealized(mark),
                "Exit cost": exit_cost,
                "After exit": round(value - exit_cost, 2),
                "Net P&L": round(value - exit_cost - item.invested(), 2),
                "Planned stop": item.planned_stop,
                "Planned target": item.planned_target,
            }
        )
    frame = pd.DataFrame(rows)
    invested, current, people = st.columns(3)
    invested.metric("Invested", f"INR {frame['Invested'].sum():,.0f}")
    current.metric("Marked value", f"INR {frame['Value'].sum():,.0f}", f"INR {frame['Open P&L'].sum():,.0f}")
    people.metric("Holders", str(frame["Holder"].nunique()))
    st.dataframe(frame, hide_index=True, width="stretch")
    chart = go.Figure(go.Bar(x=list(by_holder), y=list(by_holder.values()), marker_color="#00D1FF"))
    chart.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=30, b=10), title="Marked value by holder")
    st.plotly_chart(chart, width="stretch")

    with st.expander("Edit a saved holding"):
        edit_index = st.selectbox(
            "Choose holding to edit",
            list(range(len(holdings))),
            format_func=lambda index: f"{holdings[index].holder} · {holdings[index].name} · {holdings[index].platform}",
            key="edit_holding_index",
        )
        selected = holdings[edit_index]
        with st.form("edit_holding_form"):
            edit_units = st.number_input("Correct units", min_value=0.001, value=float(selected.units), key="edit_units")
            edit_price = st.number_input("Correct average price", min_value=0.01, value=float(selected.average_price), key="edit_price")
            edit_date = st.date_input(
                "Correct fill date",
                value=date.fromisoformat(selected.fill_date) if selected.fill_date else date.today(),
                key="edit_fill_date",
            )
            edit_stop = st.number_input(
                "Update planned stop (INR)", min_value=0.0,
                value=float(selected.planned_stop or 0), key="edit_planned_stop",
            )
            edit_target = st.number_input(
                "Update planned target (INR)", min_value=0.0,
                value=float(selected.planned_target or 0), key="edit_planned_target",
            )
            save_edit = st.form_submit_button("Save holding changes")
        if save_edit:
            revised = Holding(
                selected.holder, selected.platform, selected.kind, selected.symbol, selected.name,
                float(edit_units), float(edit_price), edit_date.isoformat(),
                float(edit_stop) or None, float(edit_target) or None,
            )
            holdings = replace_holding(holdings, edit_index, revised)
            _store(holdings)
            st.rerun()

    labels = [f"{row.holder} · {row.name}" for row in holdings]
    drop = st.selectbox("Remove", labels)
    if st.button("Remove selected"):
        holdings.pop(labels.index(drop))
        _store(holdings)
        st.rerun()


def _metrics(reading: dict, trip) -> None:
    last, rsi, move, cost = st.columns(4)
    last.metric("Last", f"{reading['last']:,.2f}")
    rsi.metric("RSI", f"{reading['rsi']:.1f}")
    move.metric("20-day move", f"{reading['ret_20']:.1%}")
    cost.metric("Round trip", f"{trip.cost_share:.2%}", f"INR {trip.total:,.0f}")


def _chart(frame: pd.DataFrame, reading: dict) -> go.Figure:
    figure = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.5, 0.16, 0.17, 0.17],
    )
    figure.add_trace(
        go.Candlestick(
            x=frame.index,
            open=frame["Open"],
            high=frame["High"],
            low=frame["Low"],
            close=frame["Close"],
            name="Price",
            increasing_line_color="#00FFA3",
            decreasing_line_color="#FF4B4B",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(go.Scatter(x=frame.index, y=reading["sma20_series"], name="SMA 20", line=dict(color="#00D1FF", width=1)), row=1, col=1)
    figure.add_trace(go.Scatter(x=frame.index, y=reading["sma50_series"], name="SMA 50", line=dict(color="#FFA500", width=1)), row=1, col=1)
    bands = bollinger(frame["Close"])
    figure.add_trace(go.Scatter(x=frame.index, y=bands["upper"], name="Bollinger upper", line=dict(color="#8899aa", width=1, dash="dot")), row=1, col=1)
    figure.add_trace(go.Scatter(x=frame.index, y=bands["lower"], name="Bollinger lower", line=dict(color="#8899aa", width=1, dash="dot")), row=1, col=1)
    if "Volume" in frame.columns:
        figure.add_trace(go.Bar(x=frame.index, y=frame["Volume"], name="Volume", marker_color="#445"), row=2, col=1)
    figure.add_trace(go.Scatter(x=frame.index, y=reading["rsi_series"], name="RSI", line=dict(color="#00FFA3", width=1)), row=3, col=1)
    figure.add_trace(go.Scatter(x=frame.index, y=reading["macd_series"], name="MACD", line=dict(color="#FF4B4B", width=1)), row=4, col=1)
    figure.update_layout(template="plotly_dark", height=720, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10))
    return figure


def _panel(use_live: bool) -> dict[str, pd.DataFrame]:
    try:
        frames = fetch_closes() if use_live else demo_frames()
    except Exception as exc:
        st.error(f"Price download failed: {exc}")
        return {}
    return frames


def _frame_for(frames: dict[str, pd.DataFrame], ticker: str, use_live: bool) -> pd.DataFrame | None:
    if ticker in frames:
        return frames[ticker]
    bare = ticker.replace(".NS", "").replace(".BO", "")
    for key, frame in frames.items():
        if key.replace(".NS", "").replace(".BO", "") == bare:
            return frame
    if not use_live:
        return None
    history = fetch_history(ticker)
    return history if not history.empty else None


def _marks(holdings: list[Holding]) -> dict[tuple[str, str], float]:
    """Mark every line at its live price. A line with no feed is marked at cost, and said so."""
    marks: dict[tuple[str, str], float] = {}
    equities = sorted({item.symbol for item in holdings if item.kind == "equity"})
    prices = _live_closes(tuple(equities)) if equities else {}
    missing = [symbol for symbol in equities if _symbol_key(symbol) not in prices]
    if missing:
        st.warning(
            "No live NSE price came back for "
            + ", ".join(missing)
            + ". Each of those lines is marked at its average price instead of a guess."
        )
    for item in holdings:
        if item.kind == "equity":
            marks[(item.kind, item.symbol)] = prices.get(_symbol_key(item.symbol), item.average_price)
            continue
        fetched = _live_nav(item.symbol)
        if fetched is not None:
            marks[(item.kind, item.symbol)] = fetched[0]
            continue
        st.warning(f"No live NAV came back for {item.name}. That line is marked at its average price.")
        marks[(item.kind, item.symbol)] = item.average_price
    return marks


@st.cache_data(ttl=60, show_spinner=False)
def _live_closes(tickers: tuple[str, ...]) -> dict[str, float]:
    """Latest NSE close for each ticker, keyed by bare symbol. Empty when the feed is down."""
    try:
        frames = fetch_closes(list(tickers))
    except Exception:
        return {}
    return {
        _symbol_key(key): float(frame["Close"].iloc[-1])
        for key, frame in frames.items()
        if not frame.empty and "Close" in frame.columns
    }


@st.cache_data(ttl=300, show_spinner=False)
def _live_nav(code: str) -> tuple[float, str] | None:
    return fetch_nav(code)


def _symbol_key(ticker: str) -> str:
    return ticker.replace(".NS", "").replace(".BO", "").upper()


def _exit_cost(item: Holding, value: float, inside_load: bool) -> float:
    if item.kind == "fund":
        if item.symbol not in SCHEMES:
            return 0.0
        return fund_exit(item.symbol, value, inside_load)
    if item.platform not in BROKERS:
        return 0.0
    return quote(item.platform, value).side_total("sell")


def _watch_prices(symbols: list[str]) -> dict[str, float]:
    if not symbols:
        return {}
    prices = _live_closes(tuple(sorted({symbol for symbol in symbols})))
    quoted = {symbol: prices[_symbol_key(symbol)] for symbol in symbols if _symbol_key(symbol) in prices}
    if len(quoted) < len(symbols):
        missing = sorted({symbol for symbol in symbols if _symbol_key(symbol) not in prices})
        st.warning("No live NSE price came back for " + ", ".join(missing) + ". Those rows show no mark.")
    return quoted


def _store_watch(rows: list[Watch]) -> None:
    st.session_state.watch = rows
    save_watch(_watch_path(), rows)


def _store(holdings: list[Holding]) -> None:
    st.session_state.holdings = holdings
    save_book(_book_path(), holdings)


def _platform_name(key: str) -> str:
    if key in BROKERS:
        return BROKERS[key].name
    if key == "amc":
        return "AMC direct"
    return key
