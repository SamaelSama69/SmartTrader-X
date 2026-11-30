import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from strategies.indian_momentum import MomentumScorer, VCPPatternDetector, IndianMomentumStrategy

@pytest.fixture
def sample_data():
    """Create a sample price dataframe with a clear upward trend"""
    dates = pd.date_range(start='2024-01-01', periods=300, freq='D')
    # Price starts at 100 and grows steadily to 200 (100% gain)
    prices = np.linspace(100, 250, 300)
    # Add some small noise
    prices += np.random.normal(0, 0.5, 300)
    
    df = pd.DataFrame({
        'Date': dates,
        'Close': prices,
        'High': prices + 1,
        'Low': prices - 1,
        'Volume': np.random.randint(1000, 5000, 300)
    })
    return df

def test_indian_momentum_strategy_buy_signal(sample_data):
    """Should generate BUY signal for a strong uptrend"""
    strategy = IndianMomentumStrategy()
    # Create benchmark data (NIFTY) - slower growth
    bench_prices = np.linspace(100, 150, 300)
    bench_df = pd.DataFrame({
        'Close': bench_prices
    })
    
    # Manually inject VCP pattern into last 80 days of sample_data to ensure strong buy
    # Flatten prices during VCP to avoid trend-induced depth inflation
    last_price = sample_data.iloc[219]['Close']
    last_bench_price = bench_df.iloc[219]['Close']
    for i in range(220, 300):
        sample_data.at[i, 'Close'] = last_price
        bench_df.at[i, 'Close'] = last_bench_price
        if i < 240: range_pct = 0.15
        elif i < 260: range_pct = 0.10
        elif i < 280: range_pct = 0.05
        else: range_pct = 0.02
        
        mid = last_price
        sample_data.at[i, 'High'] = mid * (1 + range_pct)
        sample_data.at[i, 'Low'] = mid * (1 - range_pct)

    # Ensure volume confirmation for BUY signal
    sample_data.at[299, 'Volume'] = 10000 

    result = strategy.analyze_ticker("RELIANCE.NS", sample_data, bench_df)
    
    assert result['signal'] == 'BUY'
    assert result['factors']['vcp_pattern'] is True
    assert result['factors']['rs_score'] > 0
    assert result['confidence'] >= 0.6

def test_momentum_scorer_calculates_positive_score(sample_data):
    """Score should be highly positive for a clear uptrend"""
    scorer = MomentumScorer(window_short=90, window_long=180)
    score = scorer.calculate_score(sample_data)
    assert score > 0
    assert isinstance(score, float)

def test_momentum_scorer_handles_empty_data():
    """Should return 0 for empty dataframe"""
    scorer = MomentumScorer()
    df = pd.DataFrame()
    assert scorer.calculate_score(df) == 0.0

def test_momentum_scorer_ranking(sample_data):
    """A stock with 100% gain should rank higher than a stock with 10% gain"""
    # High momentum data (100 -> 250)
    high_mom_df = sample_data
    
    # Low momentum data (100 -> 110)
    low_mom_prices = np.linspace(100, 110, len(sample_data))
    # Add same amount of noise
    low_mom_prices += np.random.normal(0, 0.5, len(sample_data))
    low_mom_df = high_mom_df.copy()
    low_mom_df['Close'] = low_mom_prices
    
    scorer = MomentumScorer()
    high_score = scorer.calculate_score(high_mom_df)
    low_score = scorer.calculate_score(low_mom_df)
    
    assert high_score > low_score
    
def test_vcp_detector_identifies_tightening():
    """VCP should detect when price range is contracting (20% -> 10% -> 5% -> 2%)"""
    # Create 100 days of data for the new detector requirement
    dates = pd.date_range(start='2024-01-01', periods=100, freq='D')
    highs, lows, closes, volumes = [], [], [], []
    
    for i in range(100):
        # 4 windows of 20 days each starting from the back
        if i >= 80:   range_pct = 0.02 # Last 20 days
        elif i >= 60: range_pct = 0.05
        elif i >= 40: range_pct = 0.10
        else:         range_pct = 0.20 # Early days
        
        base_price = 100
        highs.append(base_price * (1 + range_pct/2))
        lows.append(base_price * (1 - range_pct/2))
        closes.append(base_price)
        volumes.append(1000) # Constant volume for this test
        
    df = pd.DataFrame({
        'Date': dates, 'High': highs, 'Low': lows, 'Close': closes, 'Volume': volumes
    })
    
    detector = VCPPatternDetector(max_contractions=4)
    # The new analyze_vcp returns a dict, is_tightening is for legacy compat
    assert detector.is_tightening(df)

def test_vcp_detector_rejects_widening():
    """VCP should return False if range is widening"""
    dates = pd.date_range(start='2024-01-01', periods=100, freq='D')
    highs, lows, closes, volumes = [], [], [], []
    
    for i in range(100):
        if i >= 80:   range_pct = 0.20 # Widening
        elif i >= 60: range_pct = 0.10
        elif i >= 40: range_pct = 0.05
        else:         range_pct = 0.02
        
        base_price = 100
        highs.append(base_price * (1 + range_pct/2))
        lows.append(base_price * (1 - range_pct/2))
        closes.append(base_price)
        volumes.append(1000)
        
    df = pd.DataFrame({
        'Date': dates, 'High': highs, 'Low': lows, 'Close': closes, 'Volume': volumes
    })
    
    detector = VCPPatternDetector()
    assert not detector.is_tightening(df)


# ─── Entry gates and trade plan ─────────────────────────────────────────────

def _build_setup(bench_slope: float = 0.5, final_high_mult: float = 1.02,
                 last_volume: int = 10_000):
    """Uptrend into an 80-day tightening base. Returns (price_df, bench_df)."""
    n = 300
    dates = pd.date_range(start='2024-01-01', periods=n, freq='D')
    rng = np.random.default_rng(7)
    prices = np.linspace(100, 250, n) + rng.normal(0, 0.5, n)
    df = pd.DataFrame({
        'Date': dates,
        'Close': prices,
        'High': prices + 1,
        'Low': prices - 1,
        'Volume': rng.integers(1000, 5000, n),
    })

    base_price = float(df.iloc[219]['Close'])
    for i in range(220, n):
        df.at[i, 'Close'] = base_price
        if i < 240:
            range_pct = 0.15
        elif i < 260:
            range_pct = 0.10
        elif i < 280:
            range_pct = 0.05
        else:
            range_pct = 0.02
        df.at[i, 'High'] = base_price * (1 + range_pct)
        df.at[i, 'Low'] = base_price * (1 - range_pct)

    # Final contraction high controls the pivot used by the entry gate.
    df.loc[df.index[-20:], 'High'] = base_price * final_high_mult
    df.at[299, 'Volume'] = last_volume

    bench = pd.DataFrame({'Close': np.linspace(100, 100 + 100 * bench_slope, n)})
    bench.loc[bench.index[220:], 'Close'] = float(bench.iloc[219]['Close'])
    return df, bench


def test_buy_signal_includes_explicit_trade_plan():
    """A BUY must state its reference entry, ATR stop, target and reward:risk."""
    strategy = IndianMomentumStrategy()
    df, bench = _build_setup()
    result = strategy.analyze_ticker("RELIANCE.NS", df, bench)

    assert result['signal'] == 'BUY'
    assert result['entry_reference'] == round(result['current_price'], 2)
    assert result['stop_loss'] < result['entry_reference'] < result['price_target']
    assert result['risk_reward'] == pytest.approx(4.0, abs=0.05)
    assert result['stop_distance_pct'] > 0
    assert result['holding_horizon_days'] == 30


def test_buy_blocked_when_stock_lags_its_benchmark():
    """Relative strength must gate the entry, not just decorate the output."""
    strategy = IndianMomentumStrategy()
    df, bench = _build_setup(bench_slope=2.0)
    result = strategy.analyze_ticker("RELIANCE.NS", df, bench)

    assert result['factors']['rs_score'] < 0
    assert result['signal'] == 'HOLD'
    assert 'lagging the benchmark' in result['reason']


def test_buy_blocked_when_price_is_overextended_above_the_50ema():
    """Chasing a vertical move is rejected instead of bought."""
    strategy = IndianMomentumStrategy()
    df, bench = _build_setup()

    # Replace the final 15 bars with a smooth +3% per day melt-up.
    start_price = float(df.loc[df.index[-16], 'Close'])
    for step, idx in enumerate(df.index[-15:], start=1):
        price = start_price * (1.03 ** step)
        df.at[idx, 'Close'] = price
        df.at[idx, 'High'] = price * 1.005
        df.at[idx, 'Low'] = price * 0.995
    df.at[df.index[-1], 'Volume'] = 20_000

    result = strategy.analyze_ticker("RELIANCE.NS", df, bench)

    assert result['factors']['extension_atr'] > strategy.max_extension_atr
    assert result['signal'] == 'HOLD'
    assert 'overextended' in result['reason']


def test_buy_blocked_when_price_is_well_below_the_pivot():
    """A base that has not tightened near its pivot is not an entry."""
    strategy = IndianMomentumStrategy()
    df, bench = _build_setup(final_high_mult=1.05)
    result = strategy.analyze_ticker("RELIANCE.NS", df, bench)

    assert result['factors']['pivot_distance_pct'] < -strategy.max_pivot_distance_pct
    assert result['signal'] == 'HOLD'
    assert 'below the VCP pivot' in result['reason']


def test_trend_break_flag_tracks_the_50ema():
    strategy = IndianMomentumStrategy()
    df, bench = _build_setup()
    result = strategy.analyze_ticker("RELIANCE.NS", df, bench)
    assert result['factors']['trend_break'] is False

    df = df.copy()
    df.at[df.index[-1], 'Close'] = float(df['Close'].iloc[-1]) * 0.80
    result = strategy.analyze_ticker("RELIANCE.NS", df, bench)
    assert result['factors']['trend_break'] is True
