"""The scanner (auto-bot) and Deep Analysis must share one regime path."""

import pandas as pd

from utils.regime_analysis import (
    REGIME_STRATEGY_CONFIG,
    RegimeAnalyzer,
    ensure_trade_plan,
    get_regime_config,
    normalize_strategy_result,
)


class _FakeBulls:
    def analyze(self, ticker, df):
        return {
            "signal": "BUY",
            "confidence": 0.6,
            "signals": ["Uptrend confirmed"],
            "metrics": {"current_price": 100.0, "stop_loss": 95.0, "price_target": 120.0},
        }


class _FakeBreakout:
    def analyze_ticker(self, ticker):
        return {
            "signal": "BUY",
            "confidence": 0.5,
            "signals": ["Breakout"],
            "metrics": {"current_price": 100.0, "price_target": 120.0},
        }


def _frame():
    return pd.DataFrame(
        {
            "High": [101.0] * 20,
            "Low": [99.0] * 20,
            "Close": [100.0] * 20,
        }
    )


def test_every_regime_has_a_config():
    for regime in [
        "BULL_TREND", "BULL_VOLATILE", "BEAR_TREND", "BEAR_VOLATILE",
        "SIDEWAYS_LOW_VOL", "SIDEWAYS_HIGH_VOL", "CRISIS",
    ]:
        assert regime in REGIME_STRATEGY_CONFIG
        assert get_regime_config(regime)["primary"]


def test_bull_trend_combines_the_same_strategies_for_all_callers():
    analyzer = RegimeAnalyzer(bulls_ai=_FakeBulls(), momentum_breakout=_FakeBreakout())
    config = get_regime_config("BULL_TREND")

    result = analyzer.analyze(
        "TCS.NS", _frame(), _frame(), 0.1, "IT", config, regime="BULL_TREND"
    )

    assert result["signal"] == "BUY"
    assert result["regime"] == "BULL_TREND"
    assert set(result["components"]) == {"bulls_ai", "momentum_breakout"}
    assert result["stop_loss"] == 95.0
    assert result["price_target"] == 120.0
    assert result["ticker"] == "TCS.NS"
    assert result["holding_horizon_days"] > 0


def test_normaliser_fills_reason_from_signals():
    out = normalize_strategy_result(
        {"signal": "BUY", "confidence": 0.4, "signals": ["A", "B"], "metrics": {"entry_price": 10}}
    )
    assert out["reason"] == "A; B"
    assert out["current_price"] == 10


def test_trade_plan_fallback_uses_atr():
    result = {"signal": "BUY", "current_price": 100.0, "stop_loss": None, "price_target": None}
    ensure_trade_plan(result, _frame())
    assert result["stop_loss"] < 100.0
    assert result["price_target"] > 100.0
