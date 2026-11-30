import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from utils.walk_forward import WalkForwardConfig, WalkForwardValidator


class AlwaysBuyAlgorithm:
    name = "AlwaysBuy"

    def analyze(self, ticker, hist):
        return {"signal": "BUY", "confidence": 0.8}


def _sample_ohlcv(rows=320):
    idx = pd.date_range("2024-01-01", periods=rows, freq="B")
    close = [100 + i * 0.1 for i in range(rows)]
    return pd.DataFrame({
        "Open": close,
        "High": [c + 1 for c in close],
        "Low": [c - 1 for c in close],
        "Close": close,
        "Volume": [250_000] * rows,
    }, index=idx)


def test_walk_forward_validator_creates_out_of_sample_folds():
    validator = WalkForwardValidator(WalkForwardConfig(train_bars=180, test_bars=60))
    result = validator.evaluate_algorithm(AlwaysBuyAlgorithm(), "RELIANCE.NS", _sample_ohlcv())

    assert "error" not in result
    assert result["summary"]["fold_count"] == 2
    assert result["folds"][0]["train_end"] < result["folds"][0]["test_start"]
    assert result["summary"]["profitable_fold_rate"] >= 0.5


def test_walk_forward_respects_algorithm_warmup_requirement():
    """A 180-bar fold is too short for a strategy that needs 200 closes."""

    class Needs200Bars(AlwaysBuyAlgorithm):
        min_history_bars = 200

    validator = WalkForwardValidator(WalkForwardConfig(train_bars=180, test_bars=60))
    result = validator.evaluate_algorithm(Needs200Bars(), "RELIANCE.NS", _sample_ohlcv())

    assert "error" not in result
    assert result["summary"]["warmup_bars"] == 200
    assert all(fold["train_bars"] >= 200 for fold in result["folds"])


def test_walk_forward_uses_the_strategy_supplied_stop():
    """The fold must exit on the plan's stop, not only the config percentage."""
    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    close = [100] * 5 + [100, 100, 99, 99, 99]
    data = pd.DataFrame({
        "Open": close,
        "High": [c + 0.5 for c in close],
        "Low": [c - 0.5 for c in close],
        "Close": close,
        "Volume": [250_000] * 10,
    }, index=idx)

    class OneShotBuy:
        name = "OneShotBuy"

        def __init__(self):
            self.calls = 0

        def analyze(self, ticker, hist):
            self.calls += 1
            if self.calls == 1:
                return {"signal": "BUY", "confidence": 0.8,
                        "stop_loss": 99.5, "price_target": 110.0}
            return {"signal": "HOLD", "confidence": 0.0}

    validator = WalkForwardValidator(
        WalkForwardConfig(train_bars=5, test_bars=5, min_confidence=0.5)
    )
    result = validator.evaluate_algorithm(OneShotBuy(), "RELIANCE.NS", data)

    assert "error" not in result
    assert result["folds"][0]["trades"] == 2   # BUY then stop-out SELL
    assert result["folds"][0]["return_pct"] < 0




def test_decayed_weights_penalize_recent_underperformance():
    """Verify that recent losses reduce the decayed weight below 1.0."""
    with tempfile.TemporaryDirectory() as tmp:
        with patch('config.MEMORY_DIR', Path(tmp)):
            from utils.performance_tracker import StrategyPerformanceTracker
            from utils.database import Database

            tracker = StrategyPerformanceTracker()
            now = datetime.now()

            # Insert historical data directly into the SQLite backend
            # Old wins (180, 150, 120 days ago) — should decay heavily
            test_data = [
                ("MomentumBreakout", "BUY", 8.0, "WIN", (now - timedelta(days=180)).isoformat()),
                ("MomentumBreakout", "BUY", 6.0, "WIN", (now - timedelta(days=150)).isoformat()),
                ("MomentumBreakout", "BUY", 5.0, "WIN", (now - timedelta(days=120)).isoformat()),
                # Recent losses (2, 1 days ago) — high decay weight
                ("MomentumBreakout", "BUY", -4.0, "LOSS", (now - timedelta(days=2)).isoformat()),
                ("MomentumBreakout", "BUY", -3.0, "LOSS", (now - timedelta(days=1)).isoformat()),
            ]
            for algo, signal, pnl, outcome, ts in test_data:
                tracker.db.record_strategy_trade(algo, signal, pnl, outcome)
                # Overwrite timestamp to our desired value
                conn = tracker.db._get_connection()
                conn.execute(
                    "UPDATE strategy_performance SET timestamp = ? "
                    "WHERE algorithm = ? AND pnl_pct = ? AND timestamp != ?",
                    (ts, algo, pnl, ts)
                )
                conn.commit()
                conn.close()

            weights = tracker.get_decayed_algorithm_weights(half_life_days=30, min_closed=5)
            assert weights["MomentumBreakout"] < 1.0, \
                f"Recent losses should push weight below 1.0, got {weights['MomentumBreakout']}"
