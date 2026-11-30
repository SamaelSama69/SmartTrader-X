"""Backtester accounting tests that do not require market data downloads."""

from utils.backtester import Backtester


def test_compute_metrics_counts_only_closed_trades_for_win_rate():
    bt = Backtester(initial_capital=100_000)
    metrics = bt._compute_metrics(
        capital_curve=[100_000, 101_000, 100_500, 102_000],
        trades=[
            {"type": "BUY", "profit": 0},
            {"type": "SELL", "profit": 1000},
            {"type": "BUY", "profit": 0},
            {"type": "SELL", "profit": -500},
        ],
    )
    assert metrics["win_rate"] == 0.5
    assert metrics["total_trades"] == 4


def test_backtester_costs_enabled_by_default():
    bt = Backtester(initial_capital=100_000)
    assert bt.include_costs is True
    assert bt._calculate_indian_costs(100_000, trade_type="equity") > 0


def test_backtest_algorithm_scores_only_prior_bars(monkeypatch):
    """A signal must be decided on bars before the fill bar, not on the fill close."""
    import numpy as np
    import pandas as pd

    # Avoid the India VIX download inside backtest_algorithm.
    monkeypatch.setattr("utils.backtester.yf.download", lambda *a, **k: pd.DataFrame())

    n = 220
    index = pd.date_range("2023-01-02", periods=n, freq="B")
    closes = np.linspace(100, 200, n)
    data = pd.DataFrame({
        "Open": closes,
        "High": closes * 1.01,
        "Low": closes * 0.99,
        "Close": closes,
        "Volume": np.full(n, 5_000_000),
    }, index=index)

    class RecordingAlgo:
        name = "recording"

        def __init__(self):
            self.lengths = []

        def analyze(self, ticker, hist):
            self.lengths.append(len(hist))
            return {"signal": "HOLD", "confidence": 0.0}

    algo = RecordingAlgo()
    bt = Backtester(initial_capital=100_000)
    start = index[210].strftime("%Y-%m-%d")
    bt.backtest_algorithm(algo, "RELIANCE.NS", start, data=data)

    assert algo.lengths == list(range(210, n))
