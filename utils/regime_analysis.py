"""Regime-aware analysis shared by the auto-bot and the dashboard.

Historically the autonomous bot combined a regime-selected pair of strategies
(``_analyze_with_regime_strategies`` in ``auto_bot.py``) while Deep Analysis
always ran ``IndianMomentumStrategy`` directly. The two paths therefore could
(and did) disagree about the same ticker.

This module owns the single implementation: regime -> strategy weights, strategy
execution, payload normalisation, signal combination and trade-plan fallback.
``auto_bot.AutonomousBot`` delegates to it and ``dashboard_v2.render_deep_analysis``
uses the same object, so both screens stay consistent.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# Regime -> strategy mix. Kept in one place so the bot and the dashboard cannot
# drift apart. A regime is always resolved with the same fallback.
REGIME_STRATEGY_CONFIG: Dict[str, dict] = {
    'BULL_TREND': {
        'primary': 'bulls_ai',
        'secondary': 'momentum_breakout',
        'weights': {'bulls_ai': 0.6, 'momentum_breakout': 0.4},
        'position_size_mult': 1.0,
    },
    'BULL_VOLATILE': {
        'primary': 'bulls_ai',
        'secondary': 'momentum_breakout',
        'weights': {'bulls_ai': 0.5, 'momentum_breakout': 0.5},
        'position_size_mult': 0.8,
    },
    'BEAR_TREND': {
        'primary': 'indian_momentum',  # for shorting
        'secondary': 'mean_reversion',
        'weights': {'indian_momentum': 0.7, 'mean_reversion': 0.3},
        'position_size_mult': 0.5,
    },
    'BEAR_VOLATILE': {
        'primary': 'indian_momentum',
        'secondary': 'sector_rotation',
        'weights': {'indian_momentum': 0.6, 'sector_rotation': 0.4},
        'position_size_mult': 0.4,
    },
    'SIDEWAYS_LOW_VOL': {
        'primary': 'mean_reversion',
        'secondary': 'sector_rotation',
        'weights': {'mean_reversion': 0.6, 'sector_rotation': 0.4},
        'position_size_mult': 0.7,
    },
    'SIDEWAYS_HIGH_VOL': {
        'primary': 'sector_rotation',
        'secondary': 'mean_reversion',
        'weights': {'sector_rotation': 0.7, 'mean_reversion': 0.3},
        'position_size_mult': 0.6,
    },
    'CRISIS': {
        'primary': 'sector_rotation',  # defensive sectors only
        'secondary': None,
        'weights': {'sector_rotation': 1.0},
        'position_size_mult': 0.3,
    },
}

DEFAULT_REGIME = 'SIDEWAYS_LOW_VOL'
DEFAULT_HOLDING_HORIZON_DAYS = 30


def get_regime_strategy_weights() -> Dict[str, dict]:
    """Return a deep-enough copy so callers can mutate their own view safely."""
    return {
        regime: {
            **config,
            'weights': dict(config.get('weights', {})),
        }
        for regime, config in REGIME_STRATEGY_CONFIG.items()
    }


def get_regime_config(regime: str) -> dict:
    """Return the strategy configuration for ``regime`` with a safe fallback."""
    return REGIME_STRATEGY_CONFIG.get(regime, REGIME_STRATEGY_CONFIG[DEFAULT_REGIME])


def normalize_strategy_result(result: Optional[dict]) -> Optional[dict]:
    """Bridge the strategy payload shapes into the combiner's contract.

    ``IndianMomentumStrategy`` returns ``reason``/``factors``/``current_price``
    directly. The algorithm wrappers (BullsAI, IndianMomentumAlgorithm,
    MomentumBreakout, etc.) instead return ``signals`` and ``metrics`` and no
    top-level ``reason``. This adapter fills in the missing keys so the
    combiner has one consistent shape.
    """
    if not isinstance(result, dict):
        return None
    if result.get('error') and not result.get('signal'):
        return None

    metrics = result.get('metrics') if isinstance(result.get('metrics'), dict) else {}

    def first(*values):
        for value in values:
            if value is not None:
                return value
        return None

    signals = result.get('signals') or []
    reason = (
        result.get('reason')
        or result.get('reasoning')
        or ('; '.join(str(s) for s in signals) if signals else '')
        or result.get('algorithm', 'strategy signal')
    )

    factors = result.get('factors')
    if not isinstance(factors, dict):
        factors = dict(metrics)

    return {
        **result,
        'reason': reason,
        'current_price': first(
            result.get('current_price'),
            result.get('entry_reference'),
            metrics.get('current_price'),
            metrics.get('entry_price'),
        ),
        'stop_loss': first(result.get('stop_loss'), metrics.get('stop_loss')),
        'price_target': first(
            result.get('price_target'),
            result.get('target'),
            metrics.get('price_target'),
            metrics.get('target'),
        ),
        'factors': factors,
    }


def ensure_trade_plan(result: dict, df: pd.DataFrame, stop_atr_long: float = 1.5,
                      target_rr_long: float = 3.0, stop_atr_short: float = 1.8,
                      target_rr_short: float = 2.8) -> None:
    """Fill missing stop/target levels for signals that did not supply them.

    BullsAI and the other algorithm wrappers return a signal but no price plan.
    Without this an actionable BUY would open with ``None`` stop and target, so
    it could never hit a managed exit.
    """
    if result.get('stop_loss') is not None and result.get('price_target') is not None:
        return
    price = result.get('current_price')
    if price is None:
        return
    price = float(price)

    atr = None
    if df is not None and not df.empty and {'High', 'Low', 'Close'}.issubset(df.columns):
        recent = df.iloc[-15:]
        high_low = recent['High'] - recent['Low']
        high_close = (recent['High'] - recent['Close'].shift()).abs()
        low_close = (recent['Low'] - recent['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr_val = tr.iloc[-14:].mean()
        if pd.notna(atr_val) and atr_val > 0:
            atr = float(atr_val)
    if atr is None:
        atr = max(price * 0.01, 0.01)

    if result.get('signal') == 'BUY':
        if result.get('stop_loss') is None:
            result['stop_loss'] = round(price - stop_atr_long * atr, 2)
        if result.get('price_target') is None:
            result['price_target'] = round(price + stop_atr_long * target_rr_long * atr, 2)
    elif result.get('signal') in ('SHORT', 'SELL'):
        if result.get('stop_loss') is None:
            result['stop_loss'] = round(price + stop_atr_short * atr, 2)
        if result.get('price_target') is None:
            result['price_target'] = round(price - stop_atr_short * target_rr_short * atr, 2)


class RegimeAnalyzer:
    """Runs the regime-selected strategy mix for one ticker.

    Strategy instances are injected by the auto-bot (so it keeps its single
    initialised copy) and lazily constructed for the dashboard. Construction is
    deferred until a strategy is actually needed, which keeps importing this
    module cheap.
    """

    def __init__(self, **strategies):
        self._strategies: Dict[str, object] = dict(strategies)

    # ------------------------------------------------------------------ strategies
    def _build_strategy(self, name: str):
        if name == 'bulls_ai':
            from strategies.algorithms import BullsAIStyleAlgorithm
            return BullsAIStyleAlgorithm()
        if name == 'momentum_breakout':
            from strategies.stocks import MomentumBreakoutStrategy
            return MomentumBreakoutStrategy()
        if name == 'indian_momentum':
            from strategies.algorithms import IndianMomentumAlgorithm
            return IndianMomentumAlgorithm()
        if name == 'mean_reversion':
            from strategies.algorithms import MeanReversionBBAlgorithm
            return MeanReversionBBAlgorithm()
        if name == 'sector_rotation':
            from strategies.algorithms import SectorRotationAlgorithm
            return SectorRotationAlgorithm()
        if name == 'indian_momentum_vcp':
            from strategies.indian_momentum import IndianMomentumStrategy
            return IndianMomentumStrategy()
        return None

    def get_strategy(self, name: str):
        if name is None:
            return None
        if name not in self._strategies:
            self._strategies[name] = self._build_strategy(name)
        return self._strategies[name]

    def run_strategy(self, strategy_name: str, ticker: str, df: pd.DataFrame,
                     bench_df: pd.DataFrame, sent_score: float, sector: str) -> Optional[dict]:
        """Run a specific strategy by name and normalise its payload."""
        try:
            strategy = self.get_strategy(strategy_name)
            if strategy is None:
                return None

            if strategy_name in ('bulls_ai', 'mean_reversion', 'sector_rotation'):
                result = strategy.analyze(ticker, df)
            elif strategy_name == 'momentum_breakout':
                result = strategy.analyze_ticker(ticker)
            elif strategy_name == 'indian_momentum':
                result = strategy.analyze(ticker, df, sent_score, 0.0)
            elif strategy_name == 'indian_momentum_vcp':
                result = strategy.analyze_ticker(ticker, df, bench_df, sent_score)
            else:
                return None

            normalized = normalize_strategy_result(result)
            if normalized is None:
                return None

            # Some algorithm wrappers do not echo the price. Fall back to the
            # frame we already fetched so sizing and the trade plan still work.
            if normalized.get('current_price') is None and df is not None and not df.empty:
                close = df['Close'].dropna()
                if not close.empty:
                    normalized['current_price'] = float(close.iloc[-1])
            ensure_trade_plan(normalized, df)
            return normalized
        except Exception as e:
            logger.debug("Strategy %s failed for %s: %s", strategy_name, ticker, e)
            return None

    # ------------------------------------------------------------------ combine
    def analyze(self, ticker: str, df: pd.DataFrame, bench_df: pd.DataFrame,
                sent_score: float, sector: str, regime_config: dict,
                regime: str = None) -> dict:
        """Analyze a ticker using the regime-aware strategy combination."""
        primary = regime_config.get('primary')
        secondary = regime_config.get('secondary')
        weights = regime_config.get('weights', {}) or {}

        primary_result = self.run_strategy(primary, ticker, df, bench_df, sent_score, sector)
        secondary_result = None
        if secondary:
            secondary_result = self.run_strategy(secondary, ticker, df, bench_df, sent_score, sector)

        combined_signal = 'HOLD'
        combined_confidence = 0.0
        combined_reason = ""
        combined_strategy = primary
        combined_factors: Dict[str, object] = {}

        if primary_result and primary_result.get('signal') != 'HOLD':
            w = weights.get(primary, 1.0)
            combined_confidence += (primary_result.get('confidence') or 0.0) * w
            combined_reason += f"[{primary.upper()}] {primary_result.get('reason', '')}; "
            combined_signal = primary_result['signal']
            combined_factors.update(
                {f"{primary}_{k}": v for k, v in (primary_result.get('factors') or {}).items()}
            )
            combined_strategy = primary

        if secondary_result and secondary_result.get('signal') != 'HOLD':
            w = weights.get(secondary, 0.5)
            combined_confidence += (secondary_result.get('confidence') or 0.0) * w
            combined_reason += f"[{secondary.upper()}] {secondary_result.get('reason', '')}; "
            if combined_signal == 'HOLD':
                # Primary had no view (or timed out); a validated secondary signal
                # is still tradeable rather than being silently discarded.
                combined_signal = secondary_result['signal']
                combined_strategy = secondary
            elif secondary_result['signal'] == combined_signal:
                combined_confidence *= 1.1  # Agreement boost
            else:
                combined_confidence *= 0.5  # Disagreement penalty
            combined_factors.update(
                {f"{secondary}_{k}": v for k, v in (secondary_result.get('factors') or {}).items()}
            )

        # Normalize confidence
        total_weight = sum(weights.values()) or 1.0
        combined_confidence = min(combined_confidence / total_weight, 1.0)

        # Get trade plan from whichever strategy produced the signal.
        plan_source = (
            primary_result if combined_signal == 'HOLD' or combined_strategy == primary
            else secondary_result
        ) or {}
        if not plan_source:
            plan_source = primary_result or secondary_result or {}

        entry_price = plan_source.get('current_price')
        stop_loss = plan_source.get('stop_loss')
        price_target = plan_source.get('price_target')
        horizon = plan_source.get('holding_horizon_days') or DEFAULT_HOLDING_HORIZON_DAYS

        # Keep a few un-prefixed fields so UI widgets that predate the combiner
        # (contrarian badge, sentiment factor) still find what they need.
        for source in (primary_result, secondary_result):
            if not source:
                continue
            source_factors = source.get('factors') or {}
            if 'contrarian_score' in source_factors:
                combined_factors.setdefault('contrarian_score', source_factors['contrarian_score'])
            if 'sentiment_score' in source_factors:
                combined_factors.setdefault('sentiment_score', source_factors['sentiment_score'])
        combined_factors.setdefault('sentiment_score', sent_score)

        return {
            'ticker': ticker,
            'signal': combined_signal,
            'confidence': combined_confidence,
            'reason': combined_reason.strip(),
            'strategy': combined_strategy,
            'factors': combined_factors,
            'current_price': entry_price,
            'stop_loss': stop_loss,
            'price_target': price_target,
            'holding_horizon_days': horizon,
            'sentiment': sent_score,
            'regime': regime,
            'components': {
                primary: primary_result,
                secondary: secondary_result,
            } if secondary else {primary: primary_result},
        }


_default_analyzer: Optional[RegimeAnalyzer] = None


def get_regime_analyzer() -> RegimeAnalyzer:
    """Process-wide analyzer used by the dashboard (lazy construction)."""
    global _default_analyzer
    if _default_analyzer is None:
        _default_analyzer = RegimeAnalyzer()
    return _default_analyzer
