"""Broker-cost estimates for recommendation exit scenarios."""

from __future__ import annotations

from recommender.costs import quote
from recommender.models import Recommendation


def estimate_exit_scenarios(
    item: Recommendation, platform: str, slippage_bps: float = 10.0
) -> dict[str, float]:
    """Estimate charges and net P&L if a whole-share recommendation exits at stop/target."""
    if item.action != "buy" or item.shares < 1 or item.stop is None or item.target is None:
        raise ValueError("exit scenarios require a sized buy with stop and target")
    if slippage_bps < 0:
        raise ValueError("slippage_bps must be non-negative")
    entry = item.last_price * (1 + slippage_bps / 10_000)
    buy_value = entry * item.shares
    buy = quote(platform, buy_value, buy_value, "delivery")
    stop_fill = item.stop * (1 - slippage_bps / 10_000)
    target_fill = item.target * (1 - slippage_bps / 10_000)
    stop_value = stop_fill * item.shares
    target_value = target_fill * item.shares
    stop = quote(platform, buy_value, stop_value, "delivery")
    target = quote(platform, buy_value, target_value, "delivery")
    stop_net = round(stop_value - buy_value - stop.total, 2)
    target_net = round(target_value - buy_value - target.total, 2)
    return {
        "reference_entry": item.last_price,
        "estimated_entry_fill": entry,
        "shares": item.shares,
        "estimated_buy_outlay": round(buy_value + buy.side_total("buy"), 2),
        "buy_charges": buy.side_total("buy"),
        "planned_stop": item.stop,
        "estimated_stop_fill": stop_fill,
        "stop_sell_charges": stop.side_total("sell"),
        "stop_net": stop_net,
        "planned_target": item.target,
        "estimated_target_fill": target_fill,
        "target_sell_charges": target.side_total("sell"),
        "target_net": target_net,
        "max_hold_days": item.horizon_days,
        "net_reward_risk": target_net / abs(stop_net) if stop_net < 0 else 0.0,
    }
