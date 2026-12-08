"""Charge-aware sizing and per-trade cash cap."""

from auto_bot import AutonomousBot
from utils.risk_manager import RiskManager


def _bot() -> AutonomousBot:
    return AutonomousBot.__new__(AutonomousBot)


def test_charge_estimate_reduces_upside():
    plan = _bot()._charge_estimate(80, 1000.0, 1100.0, "BUY")
    assert plan is not None
    assert plan["charges"] > 0
    assert plan["net"] < plan["gross"]
    assert 0 < plan["net_pct"] < 0.10


def test_charge_estimate_short_profits_when_price_falls():
    plan = _bot()._charge_estimate(80, 1000.0, 900.0, "SHORT")
    assert plan is not None
    assert plan["gross"] > 0
    assert plan["net"] > 0


def test_charge_estimate_rejects_invalid_ticket():
    assert _bot()._charge_estimate(0, 1000.0, 1100.0, "BUY") is None
    assert _bot()._charge_estimate(10, 0.0, 1100.0, "BUY") is None


def test_annotate_charge_metrics_adds_net_fields():
    item = {}
    result = {
        "signal": "BUY", "current_price": 1000.0,
        "price_target": 1100.0, "stop_loss": 950.0,
    }
    out = _bot()._annotate_charge_metrics(item, result)
    assert out["net_upside_pct"] > 0
    assert out["net_downside_pct"] < 0
    assert out["net_reward_risk"] > 0
    assert out["est_charges"] > 0


def test_risk_manager_caps_shares_to_cash_limit():
    rm = RiskManager(initial_capital=1_000_000, max_trade_value_cash=80_000)
    assert rm.cap_shares_to_cash(1_000, 1_000.0) == 80
    assert rm.cap_shares_to_cash(10, 1_000.0) == 10
    assert rm.cap_shares_to_cash(10, 0.0) == 0


def test_check_trade_applies_cash_cap():
    rm = RiskManager(
        initial_capital=1_000_000,
        max_trade_value_cash=80_000,
        max_portfolio_value_cash=1_000_000,
        max_stock_exposure_pct=1.0,
        max_sector_exposure_pct=1.0,
    )
    result = rm.check_trade("TCS.NS", 200, 1_000, "IT")
    assert result["allowed"] is True
    assert result["adjusted_shares"] == 80
    assert "cash" in result["reason"].lower()
