"""Walk-forward evaluation of the recommendation rules.

This is a historical research tool, not a forecast. It enters on the session
after each signal and resolves same-day stop/target ambiguity conservatively.
"""

from __future__ import annotations

import pandas as pd

from recommender.costs import quote
from recommender.engine import recommend
from recommender.models import InvestorProfile


def evaluate_recommendations(
    frames: dict[str, pd.DataFrame],
    profile: InvestorProfile,
    *,
    sectors: dict[str, str] | None = None,
    warmup: int = 252,
    step: int = 20,
    platform: str = "zerodha",
    slippage_bps: float = 10.0,
) -> dict:
    """Evaluate recommendation books at historical signal dates.

    Entry is next-session open when available, otherwise next close. Exit is
    stop, target, or the sleeve horizon. If both barriers occur in one candle,
    stop wins. One position per ticker is allowed at a time.
    """
    if warmup < 61 or step < 1 or slippage_bps < 0:
        raise ValueError("warmup must be >=61, step >=1, and slippage non-negative")
    panels = {key: frame.sort_index() for key, frame in frames.items() if frame is not None and not frame.empty}
    common_dates = sorted(set.intersection(*(set(frame.index) for frame in panels.values()))) if panels else []
    trades: list[dict] = []
    open_until: dict[str, int] = {}
    cash = float(profile.capital)
    committed = 0.0
    max_committed = 0.0
    equity = float(profile.capital)
    peak = equity
    max_drawdown = 0.0
    curve: list[dict] = []
    scheduled: dict[int, list[dict]] = {}
    booked_pnl = 0.0
    positions: dict[str, list[dict]] = {}
    for day_i in range(warmup + 1, len(common_dates)):
        day_date = common_dates[day_i]
        signal_i = day_i - 1
        signal_date = common_dates[signal_i]
        if (signal_i - warmup) % step == 0:
            snapshot = {ticker: frame.loc[:signal_date] for ticker, frame in panels.items()}
            try:
                book = recommend(snapshot, profile, sectors=sectors, platform=platform)
            except ValueError:
                book = None
        else:
            book = None
        if book:
            for pick in book.recommendations:
                if pick.action != "buy" or pick.shares < 1 or open_until.get(pick.ticker, -1) >= day_i:
                    continue
                frame = panels[pick.ticker]
                entry_date = day_date
                bar = frame.loc[entry_date]
                raw_entry = float(bar["Open"]) if "Open" in frame and pd.notna(bar.get("Open")) else float(bar["Close"])
                entry = raw_entry * (1 + slippage_bps / 10_000)
                stop = pick.stop * (entry / pick.last_price) if pick.stop else 0
                target = pick.target * (entry / pick.last_price) if pick.target else float("inf")
                exit_i = min(day_i + pick.horizon_days, len(common_dates) - 1)
                reason = "horizon" if day_i + pick.horizon_days < len(common_dates) else "data_end"
                raw_exit = float(panels[pick.ticker].loc[common_dates[exit_i], "Close"])
                for i in range(day_i, exit_i + 1):
                    day = common_dates[i]
                    candle = panels[pick.ticker].loc[day]
                    low = float(candle.get("Low", candle["Close"]))
                    high = float(candle.get("High", candle["Close"]))
                    if low <= stop:
                        raw_exit, exit_i, reason = min(stop, float(candle["Open"])) if "Open" in candle else stop, i, "stop"
                        break
                    if high >= target:
                        raw_exit, exit_i, reason = max(target, float(candle["Open"])) if "Open" in candle else target, i, "target"
                        break
                exit_date = common_dates[exit_i]
                exit_price = raw_exit * (1 - slippage_bps / 10_000)
                qty = min(pick.shares, int(cash // (entry * 1.01)))
                if qty < 1:
                    continue
                buy_value, sell_value = entry * qty, exit_price * qty
                costs = quote(platform, buy_value, sell_value, "delivery", scrips=1).total
                gross = (exit_price - entry) * qty
                buy_cost = quote(platform, buy_value, buy_value, "delivery", scrips=1).side_total("buy")
                cash -= buy_value + buy_cost
                committed += buy_value
                max_committed = max(max_committed, committed)
                exit_cost = quote(platform, buy_value, sell_value, "delivery", scrips=1).side_total("sell")
                scheduled.setdefault(exit_i, []).append({
                    "proceeds": sell_value - exit_cost,
                    "net_pnl": gross - costs,
                    "cost_basis": buy_value,
                    "ticker": pick.ticker,
                })
                positions.setdefault(pick.ticker, []).append({
                    "shares": qty, "entry": entry, "entry_cost": buy_cost,
                    "exit_i": exit_i, "exit_price": exit_price,
                    "exit_cost": exit_cost, "buy_value": buy_value,
                })
                trades.append({
                    "ticker": pick.ticker, "sleeve": pick.sleeve, "shares": qty,
                    "signal_date": signal_date.isoformat(), "entry_date": entry_date.isoformat(),
                    "exit_date": exit_date.isoformat(), "entry_price": round(entry, 4),
                    "exit_price": round(exit_price, 4), "exit_reason": reason,
                    "gross_pnl": round(gross, 2), "costs": round(costs, 2),
                    "net_pnl": round(gross - costs, 2),
                })
                open_until[pick.ticker] = exit_i
        for exit_i, due in list(scheduled.items()):
            if exit_i <= day_i:
                for item in due:
                    cash += item["proceeds"]
                    committed -= item["cost_basis"]
                    booked_pnl += item["net_pnl"]
                del scheduled[exit_i]
        market_value = 0.0
        for ticker, lots in list(positions.items()):
            close = float(panels[ticker].loc[day_date, "Close"])
            remaining = []
            for lot in lots:
                if lot["exit_i"] <= day_i:
                    continue
                mark = close * (1 - slippage_bps / 10_000)
                value = mark * lot["shares"]
                estimated_sell = quote(platform, value, value, "delivery", scrips=1).side_total("sell")
                market_value += value - estimated_sell
                remaining.append(lot)
            if remaining:
                positions[ticker] = remaining
            else:
                positions.pop(ticker, None)
        equity = cash + market_value
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, (peak - equity) / peak if peak else 0.0)
        curve.append({"date": day_date.isoformat(), "equity": round(equity, 2)})
    wins = sum(trade["net_pnl"] > 0 for trade in trades)
    ending_equity = equity
    net_total = ending_equity - profile.capital
    return {
        "trades": trades,
        "closed_trades": len(trades),
        "wins": wins,
        "win_rate": wins / len(trades) if trades else None,
        "net_pnl": round(net_total, 2),
        "ending_equity": round(ending_equity, 2),
        "realized_net_pnl": round(booked_pnl, 2),
        "max_committed": round(max_committed, 2),
        "max_drawdown_pct": round(max_drawdown * 100, 4),
        "portfolio_curve": curve,
        "coverage": {
            "start": common_dates[0].isoformat() if common_dates else None,
            "end": common_dates[-1].isoformat() if common_dates else None,
            "symbols": len(panels),
            "usable_sessions": len(common_dates),
            "universe_is_point_in_time": False,
        },
        "assumptions": {
            "entry": "next session open (or close if open unavailable)",
            "exit": "stop, target, or sleeve horizon; stop wins same-candle ambiguity",
            "costs": f"{platform} delivery schedule, buy and sell, one scrip",
            "slippage_bps_per_side": slippage_bps,
            "signal_step_sessions": step,
            "warmup_sessions": warmup,
            "research_only": True,
            "selection_uses_data_through_signal_date": True,
            "survivorship_bias_possible": True,
        },
    }
