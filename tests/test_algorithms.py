"""
Tests for algorithms.py
"""

import pytest
from strategies.algorithms import AlgorithmSelector


def test_regime_routing():
    """Test that regime keys from IndianMarketRegime match regime_preferences."""
    sel = AlgorithmSelector(market='IN')
    # Mock IndianMarketRegime to return BULL_TREND
    sel.regime_detector.get_regime = lambda: 'BULL_TREND'
    result = sel.recommend_algorithm('RELIANCE.NS')

    # Must NOT be the default ['buffett_value', 'dalio_all_weather']
    # For BULL_TREND, the preferred algorithms are ['indian_momentum', 'bulls_ai_momentum', 'buffett_value', 'momentum_breakout']
    assert result.get('recommended_algorithm') != 'buffett_value', \
        "Algorithm should not fall back to default buffett_value for BULL_TREND"
    assert result.get('recommended_algorithm') != 'dalio_all_weather', \
        "Algorithm should not fall back to default dalio_all_weather for BULL_TREND"
    assert result.get('recommended_algorithm') in ['indian_momentum', 'bulls_ai_momentum', 'buffett_value', 'momentum_breakout'], \
        f"Expected one of indian_momentum, bulls_ai_momentum, buffett_value, momentum_breakout, got {result.get('recommended_algorithm')}"


def test_regime_routing_bear_trend():
    """Test that BEAR_TREND regime routes to correct algorithms."""
    sel = AlgorithmSelector(market='IN')
    # Mock IndianMarketRegime to return BEAR_TREND
    sel.regime_detector.get_regime = lambda: 'BEAR_TREND'
    result = sel.recommend_algorithm('RELIANCE.NS')

    # For BEAR_TREND, dalio_all_weather is NOT available for Indian markets
    # Preferred algorithms include 'buffett_value', 'nifty_options_writer', 'sector_rotation', 'mean_reversion'
    assert result.get('recommended_algorithm') in ['buffett_value', 'nifty_options_writer', 'sector_rotation', 'mean_reversion'], \
        f"Expected one of buffett_value, nifty_options_writer, sector_rotation, mean_reversion, got {result.get('recommended_algorithm')}"


def test_regime_routing_sideways_low_vol():
    """Test that SIDEWAYS_LOW_VOL regime routes to correct algorithms."""
    sel = AlgorithmSelector(market='IN')
    # Mock IndianMarketRegime to return SIDEWAYS_LOW_VOL
    sel.regime_detector.get_regime = lambda: 'SIDEWAYS_LOW_VOL'
    result = sel.recommend_algorithm('RELIANCE.NS')

    # For SIDEWAYS_LOW_VOL, dalio_all_weather is NOT available for Indian markets
    # Preferred algorithms are ['nifty_options_writer', 'buffett_value', 'sector_rotation', 'mean_reversion']
    assert result.get('recommended_algorithm') in ['nifty_options_writer', 'buffett_value', 'sector_rotation', 'mean_reversion'], \
        f"Expected one of nifty_options_writer, buffett_value, sector_rotation, mean_reversion, got {result.get('recommended_algorithm')}"


def test_regime_detector_initialized():
    """Test that regime_detector is properly initialized in AlgorithmSelector."""
    sel = AlgorithmSelector(market='IN')
    assert hasattr(sel, 'regime_detector'), "AlgorithmSelector should have regime_detector attribute"
    assert sel.regime_detector is not None, "regime_detector should not be None"


def test_run_all_algorithms_uses_regime_detector():
    """Test that run_all_algorithms uses regime_detector instead of get_market_regime."""
    sel = AlgorithmSelector(market='IN')
    # Mock IndianMarketRegime to return a known regime
    sel.regime_detector.get_regime = lambda: 'BULL_TREND'
    result = sel.run_all_algorithms('RELIANCE.NS')

    # Verify the result contains the mocked regime
    assert result.get('market_regime') == 'BULL_TREND', \
        f"Expected market_regime to be BULL_TREND, got {result.get('market_regime')}"


def test_indian_momentum_algorithm_trades_in_backtest_without_sentiment():
    """Missing sentiment data must not silently block every signal in a backtest."""
    import numpy as np
    import pandas as pd
    from strategies.algorithms import IndianMomentumAlgorithm

    n = 120
    index = pd.date_range("2024-01-01", periods=n, freq="B")
    closes = np.linspace(100, 200, n)
    hist = pd.DataFrame({
        "Open": closes * 0.999,
        "High": closes * 1.005,
        "Low": closes * 0.995,
        "Close": closes,
        "Volume": np.full(n, 1_000_000),
    }, index=index)
    hist.iloc[-1, hist.columns.get_loc("Volume")] = 3_000_000

    algo = IndianMomentumAlgorithm()
    algo._is_backtesting = True
    result = algo.analyze("RELIANCE.NS", hist)

    assert result["signal"] == "BUY"
    assert result["sentiment_applied"] is False
    assert result["stop_loss"] < result["entry_reference"] < result["price_target"]
    assert result["risk_reward"] == pytest.approx(3.0, abs=0.05)


def test_indian_momentum_algorithm_still_blocks_bad_sentiment():
    """When sentiment data exists, the gate must still work."""
    import numpy as np
    import pandas as pd
    from strategies.algorithms import IndianMomentumAlgorithm

    n = 120
    index = pd.date_range("2024-01-01", periods=n, freq="B")
    closes = np.linspace(100, 200, n)
    hist = pd.DataFrame({
        "Open": closes * 0.999,
        "High": closes * 1.005,
        "Low": closes * 0.995,
        "Close": closes,
        "Volume": np.full(n, 1_000_000),
    }, index=index)
    hist.iloc[-1, hist.columns.get_loc("Volume")] = 3_000_000

    algo = IndianMomentumAlgorithm()
    algo._is_backtesting = True
    result = algo.analyze("RELIANCE.NS", hist, sentiment_score=-0.8, industry_sentiment=-0.7)

    assert result["sentiment_applied"] is True
    assert result["signal"] == "HOLD"
    assert "BUY blocked" in " ".join(result["signals"])


def test_normalized_momentum_keeps_plan_when_benchmark_fails(monkeypatch):
    """A benchmark outage must not erase the trade plan or the analysis."""
    import strategies.algorithms as alg_mod
    from strategies.algorithms import NormalizedMomentumAlgorithm
    from tests.test_indian_momentum import _build_setup

    def network_down(*args, **kwargs):
        raise RuntimeError("benchmark unavailable")

    monkeypatch.setattr(alg_mod.yf, "Ticker", network_down)

    df, _ = _build_setup()
    algo = NormalizedMomentumAlgorithm()
    result = algo.analyze("RELIANCE.NS", df)

    assert "error" not in result
    assert result["signal"] == "BUY"
    assert result["entry_reference"] == round(float(df["Close"].iloc[-1]), 2)
    assert result["stop_loss"] < result["entry_reference"] < result["price_target"]
    assert result["risk_reward"] == pytest.approx(4.0, abs=0.05)
    assert result["holding_horizon_days"] == 30
