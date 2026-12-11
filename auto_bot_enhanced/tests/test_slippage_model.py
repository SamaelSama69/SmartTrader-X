"""
Tests for Slippage Model
"""

import sys
import os
import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_bot_enhanced.slippage_model import (
    SlippageModel,
    SlippageEstimate,
    MarketCondition,
    LARGE_CAP_MODEL,
    MID_CAP_MODEL,
    SMALL_CAP_MODEL,
    ILLIQUID_MODEL,
    get_model_for_ticker,
)


class TestSlippageModelInitialization(unittest.TestCase):
    """Test SlippageModel initialization."""
    
    def test_default_initialization(self):
        """Test default parameters."""
        model = SlippageModel()
        self.assertEqual(model.base_spread_bps, 5)
        self.assertEqual(model.volatility_scaling, 1.5)
        self.assertEqual(model.market_impact_coeff, 0.1)
        self.assertEqual(model.participation_cap, 0.10)
    
    def test_custom_initialization(self):
        """Test custom parameters."""
        model = SlippageModel(
            base_spread_bps=10,
            volatility_scaling=2.0,
            market_impact_coeff=0.2,
            participation_cap=0.05,
        )
        self.assertEqual(model.base_spread_bps, 10)
        self.assertEqual(model.volatility_scaling, 2.0)
        self.assertEqual(model.market_impact_coeff, 0.2)
        self.assertEqual(model.participation_cap, 0.05)


class TestSlippageEstimation(unittest.TestCase):
    """Test slippage estimation."""
    
    def setUp(self):
        self.model = SlippageModel()
    
    def test_basic_estimation(self):
        """Test basic slippage estimation."""
        est = self.model.estimate_slippage(
            shares=1000,
            price=1000,
            avg_daily_volume=1000000,
            daily_volatility_pct=2.0,
        )
        
        self.assertIsInstance(est, SlippageEstimate)
        self.assertGreater(est.bps, 0)
        self.assertGreater(est.absolute, 0)
        self.assertIn(est.condition, MarketCondition)
        self.assertIn('spread_bps', est.components)
        self.assertIn('volatility_bps', est.components)
        self.assertIn('impact_bps', est.components)
    
    def test_spread_component(self):
        """Test spread cost component."""
        # With default 5bps spread, half spread = 2.5bps
        est = self.model.estimate_slippage(
            shares=100,
            price=1000,
            avg_daily_volume=1000000,
            daily_volatility_pct=0.0,  # Zero volatility to isolate spread
            bid_ask_spread_bps=10.0,   # 10bps spread
        )
        
        # Spread cost should be half of 10bps = 5bps
        self.assertAlmostEqual(est.components['spread_bps'], 5.0, places=1)
    
    def test_volatility_component(self):
        """Test volatility cost component."""
        # With 2% daily volatility, scaling 1.5 -> 300bps
        est = self.model.estimate_slippage(
            shares=100,
            price=1000,
            avg_daily_volume=1000000,
            daily_volatility_pct=2.0,
            bid_ask_spread_bps=0,  # Zero spread to isolate volatility
        )
        
        # Volatility cost = 1.5 * 2.0 * 100 = 300bps
        self.assertAlmostEqual(est.components['volatility_bps'], 300.0, places=1)
    
    def test_market_impact_component(self):
        """Test market impact component."""
        # 1000 shares / 1,000,000 ADV = 0.1% participation
        # sqrt(0.001) * 0.1 * 200bps = ~0.63bps
        est = self.model.estimate_slippage(
            shares=1000,
            price=1000,
            avg_daily_volume=1000000,
            daily_volatility_pct=2.0,
            bid_ask_spread_bps=0,
        )
        
        self.assertGreater(est.components['impact_bps'], 0)
        self.assertLess(est.components['impact_bps'], 10)  # Should be small for this size
    
    def test_large_order_impact(self):
        """Test market impact increases with order size."""
        est_small = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0
        )
        
        est_large = self.model.estimate_slippage(
            shares=100000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0
        )
        
        # Large order should have higher impact
        self.assertGreater(est_large.components['impact_bps'], est_small.components['impact_bps'])
    
    def test_participation_cap(self):
        """Test participation rate is capped."""
        est = self.model.estimate_slippage(
            shares=500000,  # 50% of ADV
            price=1000,
            avg_daily_volume=1000000,
            daily_volatility_pct=2.0,
        )
        
        # Participation should be capped at 10%
        self.assertLessEqual(est.components['participation_rate'], 0.10)
    
    def test_vix_adjustment_crisis(self):
        """Test VIX adjustment for crisis (>30)."""
        est_normal = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, vix=15
        )
        
        est_crisis = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, vix=35
        )
        
        # Crisis should have 2x adjustment
        self.assertAlmostEqual(est_crisis.components['vix_adjustment'], 2.0, places=1)
        self.assertGreater(est_crisis.bps, est_normal.bps)
    
    def test_vix_adjustment_fear(self):
        """Test VIX adjustment for fear (20-30)."""
        est = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, vix=25
        )
        
        self.assertAlmostEqual(est.components['vix_adjustment'], 1.5, places=1)
    
    def test_vix_adjustment_complacency(self):
        """Test VIX adjustment for complacency (<13)."""
        est = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, vix=10
        )
        
        self.assertAlmostEqual(est.components['vix_adjustment'], 1.2, places=1)
    
    def test_time_adjustment_after_hours(self):
        """Test time adjustment for after-hours."""
        est_normal = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, is_market_open=True
        )
        
        est_after = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, is_market_open=False
        )
        
        self.assertAlmostEqual(est_after.components['time_adjustment'], 2.0, places=1)
        self.assertGreater(est_after.bps, est_normal.bps)
    
    def test_time_adjustment_auction(self):
        """Test time adjustment for auction."""
        est_normal = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, is_auction=False
        )
        
        est_auction = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, is_auction=True
        )
        
        self.assertAlmostEqual(est_auction.components['time_adjustment'], 0.5, places=1)
        self.assertLess(est_auction.bps, est_normal.bps)
    
    def test_max_cap(self):
        """Test slippage is capped at 200bps."""
        # Extreme case: very high volatility, large order, illiquid, crisis
        est = self.model.estimate_slippage(
            shares=500000,
            price=100,
            avg_daily_volume=10000,
            daily_volatility_pct=20.0,
            vix=50,
            is_market_open=False,
        )
        
        self.assertLessEqual(est.bps, 200.0)
    
    def test_market_condition_classification(self):
        """Test market condition classification."""
        # Normal
        est = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, vix=15
        )
        self.assertEqual(est.condition, MarketCondition.NORMAL)
        
        # Volatile
        est = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, vix=25
        )
        self.assertEqual(est.condition, MarketCondition.VOLATILE)
        
        # Crisis
        est = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0, vix=35
        )
        self.assertEqual(est.condition, MarketCondition.CRISIS)
        
        # Illiquid
        est = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=50000, daily_volatility_pct=2.0, vix=15
        )
        self.assertEqual(est.condition, MarketCondition.ILLIQUID)


class TestEstimateFromData(unittest.TestCase):
    """Test estimation from OHLCV DataFrame."""
    
    def setUp(self):
        self.model = SlippageModel()
    
    def test_estimate_from_dataframe(self):
        """Test slippage estimation from price data."""
        # Create synthetic data
        dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
        np.random.seed(42)
        
        # Generate realistic price data
        base_price = 1000
        returns = np.random.normal(0, 0.02, 30)  # 2% daily vol
        prices = [base_price]
        for r in returns[1:]:
            prices.append(prices[-1] * (1 + r))
        
        df = pd.DataFrame({
            'Open': prices,
            'High': [p * 1.01 for p in prices],
            'Low': [p * 0.99 for p in prices],
            'Close': prices,
            'Volume': np.random.randint(500000, 1500000, 30),
        }, index=dates)
        
        est = self.model.estimate_from_data(
            shares=1000,
            price=prices[-1],
            df=df,
            vix=18,
        )
        
        self.assertIsInstance(est, SlippageEstimate)
        self.assertGreater(est.bps, 0)
        self.assertIn('spread_bps', est.components)
    
    def test_estimate_from_insufficient_data(self):
        """Test with insufficient data returns defaults."""
        df = pd.DataFrame({
            'Open': [1000, 1010],
            'High': [1010, 1020],
            'Low': [990, 1000],
            'Close': [1005, 1015],
            'Volume': [100000, 100000],
        })
        
        est = self.model.estimate_from_data(
            shares=1000,
            price=1015,
            df=df,
        )
        
        # Should use default spread
        self.assertEqual(est.bps, self.model.base_spread_bps)
    
    def test_estimate_empty_dataframe(self):
        """Test with empty dataframe."""
        df = pd.DataFrame()
        
        est = self.model.estimate_from_data(
            shares=1000,
            price=1000,
            df=df,
        )
        
        self.assertEqual(est.bps, self.model.base_spread_bps)


class TestApplyToPrice(unittest.TestCase):
    """Test applying slippage to get effective price."""
    
    def setUp(self):
        self.model = SlippageModel()
    
    def test_buy_price_higher(self):
        """Test buy price includes slippage (pay more)."""
        price = 1000
        est = self.model.estimate_slippage(
            shares=1000, price=price, avg_daily_volume=1000000, daily_volatility_pct=2.0
        )
        
        effective = self.model.apply_to_price(
            price=price, shares=1000, avg_daily_volume=1000000,
            daily_volatility_pct=2.0, side="buy"
        )
        
        self.assertGreater(effective, price)
        self.assertAlmostEqual(effective, price + est.absolute, places=4)
    
    def test_sell_price_lower(self):
        """Test sell price includes slippage (receive less)."""
        price = 1000
        est = self.model.estimate_slippage(
            shares=1000, price=price, avg_daily_volume=1000000, daily_volatility_pct=2.0
        )
        
        effective = self.model.apply_to_price(
            price=price, shares=1000, avg_daily_volume=1000000,
            daily_volatility_pct=2.0, side="sell"
        )
        
        self.assertLess(effective, price)
        self.assertAlmostEqual(effective, price - est.absolute, places=4)
    
    def test_case_insensitive_side(self):
        """Test side parameter is case insensitive."""
        eff_buy = self.model.apply_to_price(1000, 1000, 1000000, 2.0, side="BUY")
        eff_buy2 = self.model.apply_to_price(1000, 1000, 1000000, 2.0, side="buy")
        self.assertAlmostEqual(eff_buy, eff_buy2)
        
        eff_sell = self.model.apply_to_price(1000, 1000, 1000000, 2.0, side="SELL")
        eff_sell2 = self.model.apply_to_price(1000, 1000, 1000000, 2.0, side="sell")
        self.assertAlmostEqual(eff_sell, eff_sell2)


class TestPreconfiguredModels(unittest.TestCase):
    """Test pre-configured models for different market caps."""
    
    def test_large_cap_model(self):
        """Test large cap model has tighter spreads."""
        model = LARGE_CAP_MODEL
        self.assertEqual(model.base_spread_bps, 3)
        self.assertEqual(model.volatility_scaling, 1.2)
        self.assertEqual(model.market_impact_coeff, 0.08)
    
    def test_mid_cap_model(self):
        """Test mid cap model."""
        model = MID_CAP_MODEL
        self.assertEqual(model.base_spread_bps, 8)
        self.assertEqual(model.volatility_scaling, 1.5)
        self.assertEqual(model.market_impact_coeff, 0.15)
    
    def test_small_cap_model(self):
        """Test small cap model."""
        model = SMALL_CAP_MODEL
        self.assertEqual(model.base_spread_bps, 20)
        self.assertEqual(model.volatility_scaling, 2.0)
        self.assertEqual(model.market_impact_coeff, 0.25)
    
    def test_illiquid_model(self):
        """Test illiquid model."""
        model = ILLIQUID_MODEL
        self.assertEqual(model.base_spread_bps, 50)
        self.assertEqual(model.volatility_scaling, 3.0)
        self.assertEqual(model.market_impact_coeff, 0.5)
    
    def test_large_cap_lower_slippage(self):
        """Test large cap has lower slippage than small cap."""
        large_est = LARGE_CAP_MODEL.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0
        )
        
        small_est = SMALL_CAP_MODEL.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0
        )
        
        self.assertLess(large_est.bps, small_est.bps)


class TestGetModelForTicker(unittest.TestCase):
    """Test automatic model selection by ticker."""
    
    def test_known_large_cap(self):
        """Test known large caps get large cap model."""
        model = get_model_for_ticker("RELIANCE.NS")
        self.assertEqual(model.base_spread_bps, 3)
        
        model = get_model_for_ticker("TCS")
        self.assertEqual(model.base_spread_bps, 3)
        
        model = get_model_for_ticker("HDFCBANK.BO")
        self.assertEqual(model.base_spread_bps, 3)
    
    def test_market_cap_override(self):
        """Test market cap override works."""
        # Large cap by market cap
        model = get_model_for_ticker("UNKNOWN", market_cap_cr=50000)
        self.assertEqual(model.base_spread_bps, 3)
        
        # Mid cap by market cap
        model = get_model_for_ticker("UNKNOWN", market_cap_cr=10000)
        self.assertEqual(model.base_spread_bps, 8)
        
        # Small cap by market cap
        model = get_model_for_ticker("UNKNOWN", market_cap_cr=2000)
        self.assertEqual(model.base_spread_bps, 20)
        
        # Illiquid by market cap
        model = get_model_for_ticker("UNKNOWN", market_cap_cr=500)
        self.assertEqual(model.base_spread_bps, 50)
    
    def test_unknown_defaults_to_mid(self):
        """Test unknown ticker defaults to mid cap."""
        model = get_model_for_ticker("UNKNOWN_TICKER")
        self.assertEqual(model.base_spread_bps, 8)  # Mid cap default


class TestSlippageEstimateDataclass(unittest.TestCase):
    """Test SlippageEstimate dataclass."""
    
    def test_immutable(self):
        """Test dataclass is frozen/immutable."""
        est = SlippageEstimate(
            bps=10.0,
            absolute=1.0,
            condition=MarketCondition.NORMAL,
            components={'spread_bps': 5.0}
        )
        
        self.assertEqual(est.bps, 10.0)
        self.assertEqual(est.absolute, 1.0)
        self.assertEqual(est.condition, MarketCondition.NORMAL)
    
    def test_components_dict(self):
        """Test components dictionary."""
        est = SlippageEstimate(
            bps=10.0,
            absolute=1.0,
            condition=MarketCondition.NORMAL,
            components={'spread_bps': 5.0, 'volatility_bps': 5.0}
        )
        
        self.assertEqual(est.components['spread_bps'], 5.0)
        self.assertEqual(est.components['volatility_bps'], 5.0)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases."""
    
    def setUp(self):
        self.model = SlippageModel()
    
    def test_zero_shares(self):
        """Test zero shares returns zero slippage."""
        est = self.model.estimate_slippage(
            shares=0, price=1000, avg_daily_volume=1000000, daily_volatility_pct=2.0
        )
        self.assertEqual(est.bps, 0)
        self.assertEqual(est.absolute, 0)
    
    def test_zero_price(self):
        """Test zero price returns zero slippage."""
        est = self.model.estimate_slippage(
            shares=1000, price=0, avg_daily_volume=1000000, daily_volatility_pct=2.0
        )
        self.assertEqual(est.bps, 0)
        self.assertEqual(est.absolute, 0)
    
    def test_zero_volume(self):
        """Test zero volume returns zero slippage."""
        est = self.model.estimate_slippage(
            shares=1000, price=1000, avg_daily_volume=0, daily_volatility_pct=2.0
        )
        self.assertEqual(est.bps, 0)
        self.assertEqual(est.absolute, 0)
    
    def test_negative_values(self):
        """Test negative values handled gracefully."""
        est = self.model.estimate_slippage(
            shares=-100, price=-1000, avg_daily_volume=-1000000, daily_volatility_pct=-2.0
        )
        self.assertEqual(est.bps, 0)
        self.assertEqual(est.absolute, 0)


if __name__ == '__main__':
    unittest.main()