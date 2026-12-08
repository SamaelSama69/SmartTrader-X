"""Streamlit page for the recommendation book."""

from __future__ import annotations

import datetime as _dt
import logging
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from recommender.brief import BriefError, write_notes
from recommender.costs import BROKERS, quote
from recommender.data import demo_frames, fetch_incremental_closes, sector_map
from recommender.data import load_nse_equity_universe, recommendation_tickers
from recommender.engine import recommend
from recommender.evaluation import evaluate_recommendations
from recommender.ledger import load_book
from recommender.llm import configured, reachable
from recommender.models import InvestorProfile
from recommender.nav import goto
from recommender.performance import summarize
from recommender.refresh import (
    ensure_started as ensure_price_refresh,
    status as price_refresh_status,
)
from recommender.returns import estimate_exit_scenarios

logger = logging.getLogger(__name__)


def _render_price_refresh_status() -> None:
    """Tell the user the cache is warm, without making them wait for it."""
    info = price_refresh_status()
    if not info["enabled"]:
        return
    if info["last_cycle_at"] is None:
        if info["last_error"]:
            st.caption(f"Price cache warming will retry: {info['last_error']}")
        else:
            st.caption("Warming the NSE price cache in the background…")
        return

    minutes = (info["seconds_since_last_cycle"] or 0) // 60
    if info.get("full_ready"):
        coverage = f"all {info['universe_count']:,} listed names are warm"
    elif info.get("default_ready"):
        coverage = "the default recommendation universe is warm"
    elif info["full_enabled"] and info["universe_count"]:
        coverage = (
            f"warming all listings ({info['full_cursor']:,}/"
            f"{info['universe_count']:,} through the rotating queue)"
        )
    else:
        coverage = f"{info['last_symbols']:,} names refreshed"
    text = f"Price cache: {coverage}; last cycle {minutes} min ago."
    if info["last_error"]:
        text += " Last refresh failed; the previous cache is still usable."
    st.caption(text)


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_live_prices(tickers: tuple[str, ...]) -> dict:
    """Batched latest close, cached for 60s. Returns {ticker: float|None}."""
    if not tickers:
        return {}
    try:
        import yfinance as yf
        data = yf.download(
            list(tickers), period="1d", progress=False,
            auto_adjust=True, group_by="ticker", threads=True,
        )
    except Exception:
        return {}
    out: dict = {}
    for tk in tickers:
        try:
            if len(tickers) == 1:
                close = data["Close"].iloc[-1]
            else:
                close = data[tk]["Close"].iloc[-1]
            val = float(close)
            out[tk] = round(val, 2) if not pd.isna(val) and val > 0 else None
        except Exception:
            out[tk] = None
    return out


def render_recommendations() -> None:
    st.subheader("Recommendations")
    st.caption(
        "Step 1 of the flow: size the book. Then walk the names through the Testing Lab (step 2), "
        "price the ticket on Costs (step 3), place it in your broker app, and record it on Holdings (step 4). "
        "This page does not place orders."
    )
    ensure_price_refresh()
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
    max_loss_pct = st.number_input(
        "Maximum estimated loss per name (% of capital)",
        min_value=0.1,
        max_value=10.0,
        value=float(st.session_state.get("rec_max_loss_pct", 1.0)),
        step=0.1,
        help="Share counts are capped so the estimated loss at the stop, including estimated charges and slippage, stays under this limit.",
    ) / 100
    max_portfolio_loss_pct = st.number_input(
        "Maximum estimated loss at all stops (% of capital)",
        min_value=0.1,
        max_value=50.0,
        value=float(st.session_state.get("rec_max_portfolio_loss_pct", 3.0)),
        step=0.1,
        help="Caps the combined estimated loss if every open recommendation reaches its stop.",
    ) / 100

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
        live = st.checkbox("Live NSE prices", value=bool(st.session_state.get("rec_live", True)))
        full_market = st.checkbox(
            "Scan all NSE listings (slower)",
            value=bool(st.session_state.get("rec_full_market", False)),
            disabled=not live,
            help="The default scans large- and mid-cap names. Enable this to download histories for every NSE equity listing.",
        )
        max_names = st.number_input(
            "Names", min_value=1, max_value=12, value=int(saved.max_names) if saved else 6
        )
    platform = st.selectbox(
        "Broker for estimated buy charges",
        list(BROKERS),
        format_func=lambda key: BROKERS[key].name,
        key="rec_broker",
    )

    if live and full_market:
        ensure_price_refresh(full_market=True)
    _render_price_refresh_status()
    refresh_info = price_refresh_status()
    if live and full_market and not refresh_info.get("full_ready"):
        st.info(
            "The initial full-market history is warming in rotating batches. "
            "Build book will use completed cached ticker histories; names still warming "
            "are skipped and shown in the coverage count."
        )

    profile = InvestorProfile(
        capital=float(amount),
        risk=risk_level,
        horizon=horizon_choice,
        max_names=int(max_names),
    )

    if st.button("Build book", type="primary"):
        if live:
            # A fresh, unique job key is required: the build guard below only
            # runs when the applied key differs from this one. Previously this
            # was set to None, which made the guard always false and the build
            # silently do nothing.
            st.session_state.rec_build_job = uuid.uuid4().hex
            st.session_state.rec_build_applied = None
            st.session_state.rec_build_error = None
            ensure_price_refresh(full_market=bool(full_market))
            st.session_state.rec_build_input = (
                profile, platform, max_loss_pct, max_portfolio_loss_pct, bool(full_market)
            )
        else:
            st.session_state.rec_build_job = None
            universe = None
            frames = demo_frames()
            try:
                st.session_state.rec_book = recommend(
                    frames,
                    profile,
                    sectors=sector_map(list(frames)),
                    platform=platform,
                    max_loss_pct=max_loss_pct,
                    max_portfolio_loss_pct=max_portfolio_loss_pct,
                )
            except (ValueError, KeyError) as exc:
                st.error(f"Could not build recommendations from sample prices: {exc}")
                return
            st.session_state.rec_price_as_of = max(frame.index.max() for frame in frames.values())
            st.session_state.rec_universe_snapshot = None
            st.session_state.rec_capital = float(amount)
            st.session_state.rec_live = False
            st.session_state.rec_full_market = False
            st.session_state.rec_profile = profile
            st.session_state.rec_broker_used = platform
            st.session_state.rec_max_loss_pct = max_loss_pct * 100
            st.session_state.rec_max_portfolio_loss_pct = max_portfolio_loss_pct * 100
            st.session_state.rec_build_limits = (max_loss_pct, max_portfolio_loss_pct)

    job_key = st.session_state.get("rec_build_job")
    job_input = st.session_state.get("rec_build_input")
    if job_input and st.session_state.get("rec_build_applied") != job_key:
        requested_profile, requested_platform, requested_loss, requested_portfolio_loss, requested_full = job_input
        requested_tickers = None
        requested_universe = None
        cached_frames = {}
        cache_ready = False
        if live:
            try:
                requested_universe = load_nse_equity_universe()
                requested_tickers = recommendation_tickers(
                    requested_universe.symbols, full_market=bool(requested_full)
                )
                cached_frames = fetch_incremental_closes(
                    requested_tickers, skip_fresh=True
                )
                cache_ready = bool(cached_frames) and any(
                    "Close" in frame and frame["Close"].dropna().size >= 61
                    for frame in cached_frames.values()
                )
            except Exception:
                logger.exception("Could not read refreshed price cache")
        if live and requested_universe is not None and cache_ready:
            try:
                usable_frames = {
                    ticker: frame
                    for ticker, frame in cached_frames.items()
                    if "Close" in frame and frame["Close"].dropna().size >= 61
                }
                cached_book = recommend(
                    usable_frames,
                    requested_profile,
                    sectors=sector_map(list(usable_frames)),
                    platform=requested_platform,
                    max_loss_pct=requested_loss,
                    max_portfolio_loss_pct=requested_portfolio_loss,
                )
                st.session_state.rec_book = cached_book
                st.session_state.rec_capital = float(requested_profile.capital)
                st.session_state.rec_live = True
                st.session_state.rec_full_market = bool(requested_full)
                st.session_state.rec_profile = requested_profile
                st.session_state.rec_broker_used = requested_platform
                st.session_state.rec_max_loss_pct = requested_loss * 100
                st.session_state.rec_max_portfolio_loss_pct = requested_portfolio_loss * 100
                st.session_state.rec_build_limits = (requested_loss, requested_portfolio_loss)
                st.session_state.rec_price_as_of = max(
                    frame.index.max() for frame in usable_frames.values()
                )
                st.session_state.rec_universe_snapshot = {
                    "listed_equity_count": requested_universe.listed_equity_count,
                    "scanned_equity_count": len(requested_tickers),
                    "price_history_count": len(cached_frames),
                    "usable_history_count": len(usable_frames),
                    "fetched_at": requested_universe.fetched_at,
                    "stale": requested_universe.stale,
                    "series_counts": requested_universe.series_counts,
                }
                st.session_state.rec_build_applied = job_key
                job_key = None
                st.session_state.rec_build_job = None
                st.session_state.rec_build_input = None
                st.session_state.rec_build_error = (
                    None if len(cached_frames) == len(requested_tickers)
                    else (
                        f"{len(requested_tickers) - len(cached_frames):,} ticker histories "
                        "are still missing; only cached names were ranked."
                    )
                )
            except (ValueError, KeyError) as exc:
                st.error(f"Could not build recommendations from cached prices: {exc}")

    job_key = st.session_state.get("rec_build_job")
    job_input = st.session_state.get("rec_build_input")
    if job_input and st.session_state.get("rec_build_applied") != job_key:
        st.info(
            "Warming missing ticker history in the shared SQLite cache. "
            "Build again after the background refresh to rank additional names."
        )

    if st.session_state.get("rec_build_error"):
        st.warning(st.session_state.rec_build_error)
        st.session_state.rec_build_error = None

    book = st.session_state.get("rec_book")
    if book is None:
        if job_input:
            return
        st.info("Set the profile, then build the book. Live NSE prices are on by default; turn them off only for a sample demonstration.")
        return
    capital_used = float(st.session_state.get("rec_capital", amount))
    source = "live NSE prices" if st.session_state.get("rec_live") else "sample market"
    st.caption(
        f"Built for INR {book.profile.capital:,.0f} · {book.profile.risk} · {book.profile.horizon} · "
        f"{book.profile.max_names} names · {source} · {book.as_of}"
    )
    price_as_of = st.session_state.get("rec_price_as_of")
    if price_as_of is not None:
        st.caption(f"Price history latest session: {pd.Timestamp(price_as_of).date().isoformat()}.")
    universe_info = st.session_state.get("rec_universe_snapshot")
    if st.session_state.get("rec_live") and universe_info:
        st.caption(
            f"NSE equity master: {universe_info['listed_equity_count']:,} symbols; "
            f"this build scanned {universe_info['scanned_equity_count']:,} "
            f"(EQ/BE/BZ; cached {universe_info['fetched_at'][:10]}); "
            f"price histories received for {universe_info['price_history_count']:,}; "
            f"{universe_info['usable_history_count']:,} had at least 61 closes and were scored."
        )
        if universe_info["stale"]:
            st.warning("NSE was unreachable; this scan used a stale cached security list.")
        if universe_info["price_history_count"] < universe_info["listed_equity_count"]:
            st.warning(
                f"Yahoo Finance did not return price histories for "
                f"{universe_info['listed_equity_count'] - universe_info['price_history_count']:,} "
                "listed symbols. The recommendation ranking covers only the returned usable histories."
            )
    st.caption(
        f"Share sizing reserves estimated {BROKERS.get(st.session_state.get('rec_broker_used', 'zerodha'), BROKERS['zerodha']).name} "
        "buy-side charges and taxes. Sell-side charges are not reserved in the buy amount."
    )
    broker_used = st.session_state.get("rec_broker_used", "zerodha")
    buys = [item for item in book.recommendations if item.action == "buy"]
    plan_rows = []
    scenario_rows = []
    for item in buys:
        estimate = estimate_exit_scenarios(item, broker_used)
        plan_rows.append({
            "Ticker": item.ticker,
            "Entry ref. (INR)": round(estimate["reference_entry"], 2),
            "Est. entry fill (INR)": round(estimate["estimated_entry_fill"], 2),
            "Shares": estimate["shares"],
            "Est. buy outlay (INR)": estimate["estimated_buy_outlay"],
            "Planned stop (INR)": round(estimate["planned_stop"], 2),
            "Planned target (INR)": round(estimate["planned_target"], 2),
            "Max hold (days)": estimate["max_hold_days"],
        })
        scenario_rows.append({
            "Ticker": item.ticker,
            "Est. stop fill (INR)": round(estimate["estimated_stop_fill"], 2),
            "Net if stop hit (INR)": estimate["stop_net"],
            "Est. target fill (INR)": round(estimate["estimated_target_fill"], 2),
            "Net if target hit (INR)": estimate["target_net"],
            "Net reward/risk": round(estimate["net_reward_risk"], 2),
        })
    if plan_rows:
        price_as_of_str = (
            f" as of {pd.Timestamp(price_as_of).date().isoformat()}"
            if price_as_of is not None else ""
        )
        generated_at = _dt.datetime.now(ZoneInfo("Asia/Kolkata")).strftime(
            "%Y-%m-%d %H:%M:%S IST"
        )
        st.caption(
            f"Entry reference is the latest close used for sizing{price_as_of_str}. "
            "Estimated fills apply 0.10% slippage on entry and exit; the planned stop and "
            "target are price levels, not broker orders. Estimated buy outlay includes "
            f"buy-side charges. Plan generated {generated_at}."
        )
        st.subheader("Trade plan and entry estimate")
        plan_df = pd.DataFrame(plan_rows)
        if st.session_state.get("rec_live"):
            tickers = tuple(row["Ticker"] for row in plan_rows)
            live_map = _fetch_live_prices(tickers)
            plan_df.insert(
                1, "Current (INR)",
                plan_df["Ticker"].map(lambda t: live_map.get(t)),
            )
        st.dataframe(plan_df, hide_index=True, width="stretch")
        st.caption(
            "Exit results are estimates after selected-broker delivery charges and modeled slippage. "
            "They are scenarios, not forecasts; actual fills and charges can differ."
        )
        st.subheader("Estimated exit scenarios")
        st.dataframe(pd.DataFrame(scenario_rows), hide_index=True, width="stretch")
    if not st.session_state.get("rec_live"):
        st.warning(
            "This book uses the built-in sample market, not live NSE prices. "
            "Tick **Live NSE prices** and press **Build book** before you use any number here for an order."
        )
    if (
        book.profile != profile
        or st.session_state.get("rec_broker_used", "zerodha") != platform
        or st.session_state.get("rec_build_limits") != (max_loss_pct, max_portfolio_loss_pct)
    ):
        st.warning(
            "The profile or broker above has changed since this book was built. The table below is the old book. "
            "Press **Build book** to refresh it."
        )

    cash_col, regime_col, count_col = st.columns(3)
    cash_col.metric("Cash left", f"INR {book.cash_amount:,.0f}", f"{book.cash_weight:.0%}")
    regime_col.metric("Regime", book.regime.replace("_", " ").title())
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

    with st.expander("Historical check of these recommendation rules"):
        st.warning(
            "Research only—not a forecast. It simulates a shared capital pool and configured fees, but "
            "does not model partial fills, liquidity/market impact, order rejection, or corporate actions."
        )
        eval_platform = st.selectbox(
            "Cost schedule", list(BROKERS), format_func=lambda key: BROKERS[key].name, key="rec_eval_platform"
        )
        if st.button("Run historical check", key="run_rec_eval"):
            try:
                history = fetch_closes(period="5y")
                report = evaluate_recommendations(
                    history,
                    book.profile,
                    sectors=sector_map(list(history)),
                    platform=eval_platform,
                )
                st.session_state.rec_eval_report = report
                st.session_state.rec_eval_profile = book.profile
                st.session_state.rec_eval_platform = eval_platform
            except Exception as exc:
                st.error(f"Historical check failed: {exc}")
                return
        report = st.session_state.get("rec_eval_report")
        if report and st.session_state.get("rec_eval_profile") == book.profile:
            st.caption("Historical sample; the next recommendation may perform differently.")
            st.warning(
                f"Data covers {report['coverage']['start']} through {report['coverage']['end']} across "
                f"{report['coverage']['symbols']} symbols. The historical universe is not point-in-time, "
                "so survivorship bias is possible; this is not an out-of-sample profitability claim."
            )
            trades = report["trades"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Closed picks", report["closed_trades"])
            m2.metric("Net positive picks", "—" if report["win_rate"] is None else f"{report['win_rate']:.1%}")
            m3.metric("Net total across picks", f"INR {report['net_pnl']:,.0f}")
            st.dataframe(pd.DataFrame(trades), hide_index=True, width="stretch")
            st.caption("Assumptions: " + "; ".join(f"{k}: {v}" for k, v in report["assumptions"].items()))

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
