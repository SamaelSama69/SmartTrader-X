"""
Tests for Transaction Cost Model
"""

import sys
import os
import unittest
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_bot_enhanced.cost_model import (
    CostModel,
    ChargeBreakdown,
    RoundTripResult,
    ProductType,
    Side,
    quote,
    BROKERAGE_RATES,
    STT_RATES,
    STAMP_DUTY_RATES,
    EXCHANGE_CHARGES,
    SEBI_TURNOVER_FEE,
    GST_RATE,
)


class TestCostModelInitialization(unittest.TestCase):
    """Test CostModel initialization."""
    
    def test_init_with_valid_broker(self):
        """Test initialization with valid broker."""
        model = CostModel(broker="zerodha")
        self.assertEqual(model.broker, "zerodha")
    
    def test_init_case_insensitive(self):
        """Test broker name is case insensitive."""
        model = CostModel(broker="ZERODHA")
        self.assertEqual(model.broker, "zerodha")
    
    def test_init_invalid_broker(self):
        """Test initialization with invalid broker raises error."""
        with self.assertRaises(ValueError):
            CostModel(broker="invalid_broker")
    
    def test_supported_brokers(self):
        """Test all supported brokers are available."""
        supported = ["zerodha", "groww", "upstox", "angel_one", "shoonya"]
        for broker in supported:
            model = CostModel(broker=broker)
            self.assertEqual(model.broker, broker)


class TestBrokerageCalculation(unittest.TestCase):
    """Test brokerage calculation."""
    
    def setUp(self):
        self.model = CostModel(broker="zerodha")
    
    def test_delivery_brokerage_zero(self):
        """Test delivery brokerage is zero for Zerodha."""
        brokerage = self.model.calculate_brokerage(
            value=100000, product=ProductType.DELIVERY, side=Side.BUY
        )
        self.assertEqual(brokerage, 0.0)
    
    def test_intraday_brokerage_capped(self):
        """Test intraday brokerage is capped at ₹20."""
        # Large value should be capped
        brokerage = self.model.calculate_brokerage(
            value=1000000, product=ProductType.INTRADAY, side=Side.BUY
        )
        self.assertEqual(brokerage, 20.0)
    
    def test_intraday_brokerage_percentage(self):
        """Test intraday brokerage at 0.03% for smaller values."""
        brokerage = self.model.calculate_brokerage(
            value=50000, product=ProductType.INTRADAY, side=Side.BUY
        )
        # 0.03% of 50000 = 15
        self.assertAlmostEqual(brokerage, 15.0, places=2)
    
    def test_futures_brokerage(self):
        """Test futures brokerage."""
        brokerage = self.model.calculate_brokerage(
            value=500000, product=ProductType.FUTURES, side=Side.BUY
        )
        self.assertEqual(brokerage, 20.0)  # Capped at ₹20
    
    def test_options_brokerage(self):
        """Test options brokerage."""
        brokerage = self.model.calculate_brokerage(
            value=100000, product=ProductType.OPTIONS, side=Side.BUY
        )
        self.assertEqual(brokerage, 20.0)  # Capped at ₹20


class TestStatutoryCharges(unittest.TestCase):
    """Test statutory charges calculation."""
    
    def setUp(self):
        self.model = CostModel(broker="zerodha")
    
    def test_stt_delivery_sell_only(self):
        """Test STT on delivery is only on sell side."""
        buy_stt = self.model.calculate_stt(100000, ProductType.DELIVERY, Side.BUY)
        sell_stt = self.model.calculate_stt(100000, ProductType.DELIVERY, Side.SELL)
        
        self.assertEqual(buy_stt, 0.0)
        self.assertEqual(sell_stt, 100.0)  # 0.1% of 100000
    
    def test_stt_intraday_both_sides(self):
        """Test STT on intraday is on both sides."""
        buy_stt = self.model.calculate_stt(100000, ProductType.INTRADAY, Side.BUY)
        sell_stt = self.model.calculate_stt(100000, ProductType.INTRADAY, Side.SELL)
        
        self.assertEqual(buy_stt, 25.0)  # 0.025%
        self.assertEqual(sell_stt, 25.0)
    
    def test_stt_futures_sell_only(self):
        """Test STT on futures is only on sell side."""
        buy_stt = self.model.calculate_stt(500000, ProductType.FUTURES, Side.BUY)
        sell_stt = self.model.calculate_stt(500000, ProductType.FUTURES, Side.SELL)
        
        self.assertEqual(buy_stt, 0.0)
        self.assertEqual(sell_stt, 62.5)  # 0.0125%
    
    def test_stamp_duty_delivery_buy_only(self):
        """Test stamp duty on delivery is only on buy side."""
        buy_stamp = self.model.calculate_stamp_duty(100000, ProductType.DELIVERY, Side.BUY)
        sell_stamp = self.model.calculate_stamp_duty(100000, ProductType.DELIVERY, Side.SELL)
        
        self.assertEqual(buy_stamp, 15.0)  # 0.015%
        self.assertEqual(sell_stamp, 0.0)
    
    def test_stamp_duty_intraday_buy_only(self):
        """Test stamp duty on intraday is only on buy side."""
        buy_stamp = self.model.calculate_stamp_duty(100000, ProductType.INTRADAY, Side.BUY)
        sell_stamp = self.model.calculate_stamp_duty(100000, ProductType.INTRADAY, Side.SELL)
        
        self.assertEqual(buy_stamp, 3.0)  # 0.003%
        self.assertEqual(sell_stamp, 0.0)
    
    def test_exchange_charges(self):
        """Test exchange transaction charges."""
        charges = self.model.calculate_exchange_charges(100000, ProductType.DELIVERY)
        self.assertEqual(charges, 3.25)  # 0.00325%
        
        charges = self.model.calculate_exchange_charges(100000, ProductType.FUTURES)
        self.assertEqual(charges, 1.90)  # 0.0019%
    
    def test_sebi_fee(self):
        """Test SEBI turnover fee."""
        fee = self.model.calculate_sebi_fee(100000)
        self.assertEqual(fee, 0.01)  # 0.0001%
    
    def test_gst_calculation(self):
        """Test GST calculation."""
        gst = self.model.calculate_gst(
            brokerage=20.0,
            exchange_charges=3.25,
            sebi_fee=0.01
        )
        taxable = 20.0 + 3.25 + 0.01
        expected_gst = taxable * 0.18
        self.assertAlmostEqual(gst, expected_gst, places=2)


class TestLegEstimation(unittest.TestCase):
    """Test single leg charge estimation."""
    
    def setUp(self):
        self.model = CostModel(broker="zerodha")
    
    def test_estimate_leg_buy_delivery(self):
        """Test leg estimation for delivery buy."""
        charges = self.model.estimate_leg(
            shares=100, price=1000, side=Side.BUY, product=ProductType.DELIVERY
        )
        
        self.assertEqual(charges.brokerage, 0.0)
        self.assertEqual(charges.stt, 0.0)
        self.assertEqual(charges.stamp_duty, 15.0)  # 0.015% of 100000
        self.assertEqual(charges.exchange_charges, 3.25)
        self.assertEqual(charges.sebi_fee, 0.01)
        self.assertGreater(charges.gst, 0)
        self.assertGreater(charges.total, 0)
    
    def test_estimate_leg_sell_delivery(self):
        """Test leg estimation for delivery sell."""
        charges = self.model.estimate_leg(
            shares=100, price=1000, side=Side.SELL, product=ProductType.DELIVERY
        )
        
        self.assertEqual(charges.brokerage, 0.0)
        self.assertEqual(charges.stt, 100.0)  # 0.1% of 100000
        self.assertEqual(charges.stamp_duty, 0.0)
        self.assertEqual(charges.exchange_charges, 3.25)
        self.assertGreater(charges.total, 100)  # STT dominates


class TestRoundTripEstimation(unittest.TestCase):
    """Test round-trip trade estimation."""
    
    def setUp(self):
        self.model = CostModel(broker="zerodha")
    
    def test_round_trip_long_profitable(self):
        """Test profitable long round trip."""
        result = self.model.estimate_round_trip(
            shares=100,
            entry_price=1000,
            exit_price=1050,
            side=Side.BUY,
            product=ProductType.DELIVERY
        )
        
        self.assertEqual(result.side, Side.BUY)
        self.assertEqual(result.shares, 100)
        self.assertEqual(result.entry_price, 1000)
        self.assertEqual(result.exit_price, 1050)
        self.assertEqual(result.entry_value, 100000)
        self.assertEqual(result.exit_value, 105000)
        self.assertEqual(result.gross_pnl, 5000)
        self.assertLess(result.net_pnl, result.gross_pnl)  # Charges deducted
        self.assertGreater(result.net_pnl, 0)  # Still profitable
        self.assertIsNotNone(result.net_reward_risk)
    
    def test_round_trip_long_loss(self):
        """Test losing long round trip."""
        result = self.model.estimate_round_trip(
            shares=100,
            entry_price=1000,
            exit_price=950,
            side=Side.BUY,
            product=ProductType.DELIVERY
        )
        
        self.assertEqual(result.gross_pnl, -5000)
        self.assertLess(result.net_pnl, result.gross_pnl)  # More loss after charges
    
    def test_round_trip_short_profitable(self):
        """Test profitable short round trip."""
        result = self.model.estimate_round_trip(
            shares=100,
            entry_price=1000,
            exit_price=950,
            side=Side.SELL,
            product=ProductType.DELIVERY
        )
        
        self.assertEqual(result.side, Side.SELL)
        self.assertEqual(result.gross_pnl, 5000)  # Short profits when price falls
        self.assertGreater(result.net_pnl, 0)
    
    def test_round_trip_intraday(self):
        """Test intraday round trip."""
        result = self.model.estimate_round_trip(
            shares=100,
            entry_price=1000,
            exit_price=1010,
            side=Side.BUY,
            product=ProductType.INTRADAY
        )
        
        # Intraday has brokerage + STT both sides
        self.assertGreater(result.charges_entry.brokerage, 0)
        self.assertGreater(result.charges_exit.brokerage, 0)
        self.assertGreater(result.charges_entry.stt, 0)
        self.assertGreater(result.charges_exit.stt, 0)
    
    def test_charges_pct_of_entry(self):
        """Test charges as percentage of entry value."""
        result = self.model.estimate_round_trip(
            shares=100,
            entry_price=1000,
            exit_price=1050,
            side=Side.BUY,
            product=ProductType.DELIVERY
        )
        
        pct = result.charges_pct_of_entry
        self.assertGreater(pct, 0)
        self.assertLess(pct, 1)  # Should be less than 1% for delivery


class TestNetRewardRisk(unittest.TestCase):
    """Test net reward:risk calculation."""
    
    def setUp(self):
        self.model = CostModel(broker="zerodha")
    
    def test_net_reward_risk_positive(self):
        """Test net R:R for a setup with target and stop."""
        rr = self.model.net_reward_risk(
            shares=100,
            entry_price=1000,
            target_price=1100,  # 10% target
            stop_price=950,     # 5% stop
            side=Side.BUY,
            product=ProductType.DELIVERY
        )
        
        # Net target should be ~10% minus charges
        # Net stop should be ~5% plus charges
        # R:R should be around 2:1 but slightly less due to charges
        self.assertGreater(rr, 1.5)
        self.assertLess(rr, 2.5)
    
    def test_net_reward_risk_intraday(self):
        """Test net R:R for intraday."""
        rr = self.model.net_reward_risk(
            shares=100,
            entry_price=1000,
            target_price=1020,  # 2% target
            stop_price=990,     # 1% stop
            side=Side.BUY,
            product=ProductType.INTRADAY
        )
        
        # Intraday has higher charges, so net R:R will be lower
        self.assertGreater(rr, 1.0)
        self.assertLess(rr, 2.0)


class TestQuoteFunction(unittest.TestCase):
    """Test the quote convenience function."""
    
    def test_quote_delivery(self):
        """Test quote for delivery trade."""
        result = quote(
            broker="zerodha",
            buy_value=100000,
            sell_value=105000,
            product="delivery",
            scrips=1
        )
        
        self.assertIsInstance(result, RoundTripResult)
        self.assertEqual(result.broker, "zerodha")
        self.assertEqual(result.product, ProductType.DELIVERY)
    
    def test_quote_intraday(self):
        """Test quote for intraday trade."""
        result = quote(
            broker="zerodha",
            buy_value=50000,
            sell_value=51000,
            product="intraday",
            scrips=1
        )
        
        self.assertEqual(result.product, ProductType.INTRADAY)
        self.assertGreater(result.charges_entry.brokerage, 0)
    
    def test_quote_futures(self):
        """Test quote for futures."""
        result = quote(
            broker="zerodha",
            buy_value=500000,
            sell_value=510000,
            product="futures",
            scrips=1
        )
        
        self.assertEqual(result.product, ProductType.FUTURES)
    
    def test_quote_options(self):
        """Test quote for options."""
        result = quote(
            broker="zerodha",
            buy_value=100000,
            sell_value=110000,
            product="options",
            scrips=1
        )
        
        self.assertEqual(result.product, ProductType.OPTIONS)


class TestBrokerComparison(unittest.TestCase):
    """Test cost comparison across brokers."""
    
    def test_delivery_costs_vary(self):
        """Test that delivery costs vary by broker."""
        brokers = ["zerodha", "groww", "upstox", "angel_one", "shoonya"]
        costs = {}
        
        for broker in brokers:
            model = CostModel(broker=broker)
            result = model.estimate_round_trip(
                shares=100, entry_price=1000, exit_price=1050,
                side=Side.BUY, product=ProductType.DELIVERY
            )
            costs[broker] = result.total_charges
        
        # Zerodha should be cheapest for delivery (free brokerage)
        self.assertEqual(costs["zerodha"], min(costs.values()))
    
    def test_intraday_costs_vary(self):
        """Test that intraday costs vary by broker."""
        brokers = ["zerodha", "groww", "upstox", "angel_one", "shoonya"]
        costs = {}
        
        for broker in brokers:
            model = CostModel(broker=broker)
            result = model.estimate_round_trip(
                shares=100, entry_price=1000, exit_price=1010,
                side=Side.BUY, product=ProductType.INTRADAY
            )
            costs[broker] = result.total_charges
        
        # All should have similar costs (₹20 cap per leg)
        for cost in costs.values():
            self.assertLess(cost, 100)  # Should be well under ₹100 round trip


class TestEdgeCases(unittest.TestCase):
    """Test edge cases."""
    
    def setUp(self):
        self.model = CostModel(broker="zerodha")
    
    def test_zero_shares_raises_error(self):
        """Test zero shares raises error."""
        with self.assertRaises(ValueError):
            self.model.estimate_round_trip(
                shares=0, entry_price=1000, exit_price=1050,
                side=Side.BUY, product=ProductType.DELIVERY
            )
    
    def test_negative_price_raises_error(self):
        """Test negative price raises error."""
        with self.assertRaises(ValueError):
            self.model.estimate_round_trip(
                shares=100, entry_price=-1000, exit_price=1050,
                side=Side.BUY, product=ProductType.DELIVERY
            )
    
    def test_charge_breakdown_as_dict(self):
        """Test charge breakdown can be converted to dict."""
        charges = self.model.estimate_leg(
            shares=100, price=1000, side=Side.BUY, product=ProductType.DELIVERY
        )
        
        d = charges.as_dict()
        self.assertIn('brokerage', d)
        self.assertIn('stt', d)
        self.assertIn('stamp_duty', d)
        self.assertIn('exchange_charges', d)
        self.assertIn('sebi_fee', d)
        self.assertIn('gst', d)
        self.assertIn('total', d)
        
        # All values should be rounded to 2 decimal places
        for key, value in d.items():
            self.assertEqual(value, round(value, 2))
    
    def test_round_trip_result_attributes(self):
        """Test RoundTripResult has all expected attributes."""
        result = self.model.estimate_round_trip(
            shares=100, entry_price=1000, exit_price=1050,
            side=Side.BUY, product=ProductType.DELIVERY
        )
        
        # Check all attributes exist
        self.assertTrue(hasattr(result, 'entry_value'))
        self.assertTrue(hasattr(result, 'exit_value'))
        self.assertTrue(hasattr(result, 'shares'))
        self.assertTrue(hasattr(result, 'entry_price'))
        self.assertTrue(hasattr(result, 'exit_price'))
        self.assertTrue(hasattr(result, 'side'))
        self.assertTrue(hasattr(result, 'product'))
        self.assertTrue(hasattr(result, 'broker'))
        self.assertTrue(hasattr(result, 'charges_entry'))
        self.assertTrue(hasattr(result, 'charges_exit'))
        self.assertTrue(hasattr(result, 'total_charges'))
        self.assertTrue(hasattr(result, 'gross_pnl'))
        self.assertTrue(hasattr(result, 'net_pnl'))
        self.assertTrue(hasattr(result, 'net_pnl_pct'))
        self.assertTrue(hasattr(result, 'net_reward_risk'))
        self.assertTrue(hasattr(result, 'charges_pct_of_entry'))


if __name__ == '__main__':
    unittest.main()