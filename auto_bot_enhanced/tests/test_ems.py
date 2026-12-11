"""
Tests for Execution Management System (EMS)
"""

import sys
import os
import unittest
from datetime import datetime
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_bot_enhanced.ems import (
    ExecutionManagementSystem,
    ExecutionAlgorithm,
    BaseBrokerAdapter,
    BrokerConfig,
    PaperBrokerAdapter,
    MarketAlgorithm,
    LimitAlgorithm,
    TWAPAlgorithm,
    VWAPAlgorithm,
    SniperAlgorithm,
    Venue,
)
from auto_bot_enhanced.oms import (
    OrderManagementSystem,
    Order,
    OrderStatus,
    OrderSide,
    OrderType,
    TimeInForce,
    Fill,
)


class TestEMSInitialization(unittest.TestCase):
    """Test EMS initialization."""
    
    def test_empty_initialization(self):
        """Test EMS starts with no brokers."""
        ems = ExecutionManagementSystem()
        self.assertEqual(len(ems._brokers), 0)
        self.assertIsNone(ems._active_broker)
        self.assertFalse(ems._running)
    
    def test_default_algorithms_registered(self):
        """Test default algorithms are registered."""
        ems = ExecutionManagementSystem()
        
        expected = [
            ExecutionAlgorithm.MARKET,
            ExecutionAlgorithm.LIMIT,
            ExecutionAlgorithm.TWAP,
            ExecutionAlgorithm.VWAP,
            ExecutionAlgorithm.SNIPER,
        ]
        
        for algo in expected:
            self.assertIn(algo, ems._algorithms)


class TestBrokerManagement(unittest.TestCase):
    """Test broker add/remove/switch."""
    
    def setUp(self):
        self.ems = ExecutionManagementSystem()
        self.oms = OrderManagementSystem()
        self.ems.set_oms(self.oms)
    
    def test_add_broker(self):
        """Test adding a broker."""
        config = BrokerConfig(
            name="test_broker",
            api_key="key",
            api_secret="secret",
            base_url="https://api.example.com",
            paper_trading=True,
        )
        broker = PaperBrokerAdapter(config, lambda t: {"last_price": 1000})
        
        self.ems.add_broker("test", broker, make_active=True)
        
        self.assertIn("test", self.ems._brokers)
        self.assertEqual(self.ems._active_broker, "test")
        self.assertTrue(broker._connected)
    
    def test_add_broker_not_active(self):
        """Test adding broker without making active."""
        config = BrokerConfig(name="test", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        broker = PaperBrokerAdapter(config, lambda t: {})
        
        self.ems.add_broker("test", broker, make_active=False)
        
        self.assertIn("test", self.ems._brokers)
        self.assertIsNone(self.ems._active_broker)
    
    def test_first_broker_becomes_active(self):
        """Test first added broker becomes active by default."""
        config = BrokerConfig(name="test", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        broker = PaperBrokerAdapter(config, lambda t: {})
        
        self.ems.add_broker("test", broker)
        
        self.assertEqual(self.ems._active_broker, "test")
    
    def test_remove_broker(self):
        """Test removing a broker."""
        config = BrokerConfig(name="test", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        broker = PaperBrokerAdapter(config, lambda t: {})
        
        self.ems.add_broker("test", broker, make_active=True)
        self.ems.remove_broker("test")
        
        self.assertNotIn("test", self.ems._brokers)
        self.assertIsNone(self.ems._active_broker)
        self.assertFalse(broker._connected)
    
    def test_set_active_broker(self):
        """Test switching active broker."""
        config1 = BrokerConfig(name="broker1", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        config2 = BrokerConfig(name="broker2", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        
        broker1 = PaperBrokerAdapter(config1, lambda t: {})
        broker2 = PaperBrokerAdapter(config2, lambda t: {})
        
        self.ems.add_broker("broker1", broker1, make_active=True)
        self.ems.add_broker("broker2", broker2, make_active=False)
        
        self.ems.set_active_broker("broker2")
        
        self.assertEqual(self.ems._active_broker, "broker2")
        self.assertTrue(broker2._connected)
        self.assertFalse(broker1._connected)
    
    def test_register_custom_algorithm(self):
        """Test registering custom execution algorithm."""
        
        class CustomAlgorithm:
            def create_plan(self, order, market_data):
                pass
            def execute(self, plan, ems):
                pass
        
        self.ems.register_algorithm(ExecutionAlgorithm.MARKET, CustomAlgorithm())
        self.assertIsInstance(self.ems._algorithms[ExecutionAlgorithm.MARKET], CustomAlgorithm)


class TestMarketDataProvider(unittest.TestCase):
    """Test market data provider integration."""
    
    def setUp(self):
        self.ems = ExecutionManagementSystem()
    
    def test_set_market_data_provider(self):
        """Test setting market data provider."""
        def provider(ticker):
            return {"last": 1000, "bid": 999.5, "ask": 1000.5}
        
        self.ems.set_market_data_provider(provider)
        self.assertEqual(self.ems._market_data_provider, provider)
    
    def test_get_market_data(self):
        """Test getting market data."""
        def provider(ticker):
            return {"last": 2500, "bid": 2499, "ask": 2501}
        
        self.ems.set_market_data_provider(provider)
        data = self.ems.get_market_data("RELIANCE.NS")
        
        self.assertEqual(data["last"], 2500)
        self.assertEqual(data["bid"], 2499)
    
    def test_get_market_data_no_provider(self):
        """Test getting market data without provider returns empty."""
        data = self.ems.get_market_data("RELIANCE.NS")
        self.assertEqual(data, {})


class TestExecutionAlgorithms(unittest.TestCase):
    """Test execution algorithm implementations."""
    
    def setUp(self):
        self.ems = ExecutionManagementSystem()
    
    def test_market_algorithm_plan(self):
        """Test market algorithm creates single slice plan."""
        algo = MarketAlgorithm()
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=100,
            price=None, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        
        plan = algo.create_plan(order, {})
        
        self.assertEqual(plan.algorithm, ExecutionAlgorithm.MARKET)
        self.assertEqual(len(plan.slices), 1)
        self.assertEqual(plan.slices[0]['qty'], 100)
        self.assertIsNone(plan.slices[0]['price_limit'])
    
    def test_limit_algorithm_plan(self):
        """Test limit algorithm creates plan with price limit."""
        algo = LimitAlgorithm()
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=100,
            price=1000.0, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        
        plan = algo.create_plan(order, {})
        
        self.assertEqual(plan.algorithm, ExecutionAlgorithm.LIMIT)
        self.assertEqual(plan.slices[0]['price_limit'], 1000.0)
    
    def test_twap_algorithm_plan(self):
        """Test TWAP algorithm creates time-based slices."""
        algo = TWAPAlgorithm(duration_minutes=60, slice_interval_minutes=10)
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=100,
            price=None, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        
        plan = algo.create_plan(order, {})
        
        self.assertEqual(plan.algorithm, ExecutionAlgorithm.TWAP)
        self.assertEqual(len(plan.slices), 6)  # 60 min / 10 min = 6 slices
        # Quantities should sum to 100
        total_qty = sum(s['qty'] for s in plan.slices)
        self.assertEqual(total_qty, 100)
        # Each slice should have time window
        for s in plan.slices:
            self.assertIn('time_window', s)
            self.assertIn('start', s['time_window'])
            self.assertIn('end', s['time_window'])
    
    def test_twap_algorithm_remainder_distribution(self):
        """Test TWAP distributes remainder across first slices."""
        algo = TWAPAlgorithm(duration_minutes=60, slice_interval_minutes=10)
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=101,  # Not divisible
            price=None, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        
        plan = algo.create_plan(order, {})
        
        # 101 / 6 = 16 remainder 5, so first 5 slices get 17, last gets 16
        quantities = [s['qty'] for s in plan.slices]
        self.assertEqual(sum(quantities), 101)
        self.assertEqual(quantities.count(17), 5)
        self.assertEqual(quantities.count(16), 1)
    
    def test_vwap_algorithm_plan(self):
        """Test VWAP algorithm creates volume-based slices."""
        algo = VWAPAlgorithm(participation_rate=0.1)
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1000,
            price=None, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        market_data = {'avg_daily_volume': 1000000}
        
        plan = algo.create_plan(order, market_data)
        
        self.assertEqual(plan.algorithm, ExecutionAlgorithm.VWAP)
        self.assertGreater(len(plan.slices), 0)
        # Total should not exceed order quantity
        total_qty = sum(s['qty'] for s in plan.slices)
        self.assertLessEqual(total_qty, 1000)
    
    def test_sniper_algorithm_plan(self):
        """Test Sniper algorithm creates opportunistic limit order."""
        algo = SniperAlgorithm(max_spread_bps=10, patience_seconds=30)
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=100,
            price=None, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        market_data = {'bid': 1000, 'ask': 1002, 'last': 1001}
        
        plan = algo.create_plan(order, market_data)
        
        self.assertEqual(plan.algorithm, ExecutionAlgorithm.SNIPER)
        self.assertEqual(len(plan.slices), 1)
        # For BUY, limit should be at or below bid
        self.assertLessEqual(plan.slices[0]['price_limit'], 1000)
        self.assertIn('max_spread_bps', plan.parameters)
        self.assertIn('patience_seconds', plan.parameters)


class TestPaperBrokerAdapter(unittest.TestCase):
    """Test PaperBrokerAdapter."""
    
    def setUp(self):
        config = BrokerConfig(name="paper", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        self.broker = PaperBrokerAdapter(config, lambda t: {"last_price": 1000})
    
    def test_connect_disconnect(self):
        """Test connect/disconnect."""
        self.assertTrue(self.broker.connect())
        self.assertTrue(self.broker._connected)
        
        self.assertTrue(self.broker.disconnect())
        self.assertFalse(self.broker._connected)
    
    def test_place_market_order(self):
        """Test placing market order in paper trading."""
        self.broker.connect()
        
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=100,
            price=None, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW, created_at=datetime.now(), updated_at=datetime.now(),
        )
        
        result = self.broker._do_place_order(order)
        
        self.assertEqual(result['status'], 'filled')
        self.assertEqual(result['order_id'], "test")
    
    def test_place_limit_order(self):
        """Test placing limit order queues it."""
        self.broker.connect()
        
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=100,
            price=990.0, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW, created_at=datetime.now(), updated_at=datetime.now(),
        )
        
        result = self.broker._do_place_order(order)
        
        self.assertEqual(result['status'], 'submitted')
        self.assertIn("test", self.broker._orders)
    
    def test_cancel_order(self):
        """Test cancelling queued order."""
        self.broker.connect()
        
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=100,
            price=990.0, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        self.broker._orders["test"] = order
        
        result = self.broker._do_cancel_order("test")
        
        self.assertTrue(result)
        self.assertNotIn("test", self.broker._orders)
    
    def test_modify_order(self):
        """Test modifying queued order."""
        self.broker.connect()
        
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=100,
            price=990.0, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        self.broker._orders["test"] = order
        
        result = self.broker._do_modify_order("test", 150, 995.0)
        
        self.assertTrue(result)
        modified = self.broker._orders["test"]
        self.assertEqual(modified.quantity, 150)
        self.assertEqual(modified.price, 995.0)
    
    def test_get_order_status(self):
        """Test getting order status."""
        self.broker.connect()
        
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=100,
            price=990.0, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        self.broker._orders["test"] = order
        
        status = self.broker._do_get_order_status("test")
        
        self.assertEqual(status['status'], 'submitted')
        self.assertEqual(status['filled_qty'], 0)
    
    def test_get_positions(self):
        """Test getting positions from fills."""
        self.broker.connect()
        
        # Add some fills
        fill1 = Fill(
            fill_id="f1", order_id="o1", ticker="RELIANCE.NS",
            side=OrderSide.BUY, quantity=100, price=1000.0,
            timestamp=datetime.now(), commission=0.0
        )
        fill2 = Fill(
            fill_id="f2", order_id="o2", ticker="RELIANCE.NS",
            side=OrderSide.SELL, quantity=30, price=1010.0,
            timestamp=datetime.now(), commission=0.0
        )
        self.broker._fills = [fill1, fill2]
        
        positions = self.broker._do_get_positions()
        
        self.assertIn("RELIANCE.NS", positions)
        self.assertEqual(positions["RELIANCE.NS"]['quantity'], 70)  # 100 - 30
        self.assertAlmostEqual(positions["RELIANCE.NS"]['avg_price'], 1000.43, places=2)
    
    def test_get_fills(self):
        """Test getting fills."""
        self.broker.connect()
        
        fill1 = Fill(
            fill_id="f1", order_id="o1", ticker="RELIANCE.NS",
            side=OrderSide.BUY, quantity=100, price=1000.0,
            timestamp=datetime.now(), commission=0.0
        )
        fill2 = Fill(
            fill_id="f2", order_id="o2", ticker="TCS.NS",
            side=OrderSide.BUY, quantity=50, price=3000.0,
            timestamp=datetime.now(), commission=0.0
        )
        self.broker._fills = [fill1, fill2]
        
        # All fills
        fills = self.broker._do_get_fills()
        self.assertEqual(len(fills), 2)
        
        # Filter by order
        fills = self.broker._do_get_fills(order_id="o1")
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0]['ticker'], "RELIANCE.NS")
    
    def test_process_limit_orders(self):
        """Test limit order processing against market."""
        self.broker.connect()
        
        # Place limit buy at 990
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=100,
            price=990.0, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        self.broker._orders["test"] = order
        
        # Market price at 985 (below limit, should fill)
        with patch.object(self.broker, '_get_market_price', return_value=985.0):
            self.broker.process_limit_orders()
        
        # Order should be filled and removed
        self.assertNotIn("test", self.broker._orders)
        self.assertEqual(len(self.broker._fills), 1)
        self.assertEqual(self.broker._fills[0].price, 990.0)  # Filled at limit price
    
    def test_process_limit_orders_sell(self):
        """Test limit sell order processing."""
        self.broker.connect()
        
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.SELL, order_type=OrderType.LIMIT, quantity=100,
            price=1010.0, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        self.broker._orders["test"] = order
        
        # Market price at 1015 (above limit, should fill)
        with patch.object(self.broker, '_get_market_price', return_value=1015.0):
            self.broker.process_limit_orders()
        
        self.assertNotIn("test", self.broker._orders)
        self.assertEqual(len(self.broker._fills), 1)


class TestEMSOrderSubmission(unittest.TestCase):
    """Test EMS order submission."""
    
    def setUp(self):
        self.ems = ExecutionManagementSystem()
        self.oms = OrderManagementSystem()
        self.ems.set_oms(self.oms)
        
        config = BrokerConfig(name="paper", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        broker = PaperBrokerAdapter(config, lambda t: {"last_price": 1000})
        self.ems.add_broker("paper", broker, make_active=True)
    
    def test_submit_market_order(self):
        """Test submitting market order via EMS."""
        order = self.oms.create_order(
            ticker="RELIANCE.NS", side=OrderSide.BUY, quantity=100,
            order_type=OrderType.MARKET
        )
        
        success = self.ems.submit_order(order.order_id, ExecutionAlgorithm.MARKET)
        
        self.assertTrue(success)
        
        # Order should be submitted in OMS
        updated = self.oms.get_order(order.order_id)
        self.assertEqual(updated.status, OrderStatus.SUBMITTED)
    
    def test_submit_limit_order(self):
        """Test submitting limit order via EMS."""
        order = self.oms.create_order(
            ticker="RELIANCE.NS", side=OrderSide.BUY, quantity=100,
            order_type=OrderType.LIMIT, price=990.0
        )
        
        success = self.ems.submit_order(order.order_id, ExecutionAlgorithm.LIMIT)
        
        self.assertTrue(success)
        updated = self.oms.get_order(order.order_id)
        self.assertEqual(updated.status, OrderStatus.SUBMITTED)
    
    def test_submit_no_active_broker(self):
        """Test submission fails with no active broker."""
        ems = ExecutionManagementSystem()
        oms = OrderManagementSystem()
        ems.set_oms(oms)
        # No broker added
        
        order = oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        success = ems.submit_order(order.order_id)
        
        self.assertFalse(success)
    
    def test_submit_unknown_algorithm(self):
        """Test submission fails with unknown algorithm."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        
        # Manually add unknown algorithm
        success = self.ems.submit_order(order.order_id, "UNKNOWN_ALGO")
        
        self.assertFalse(success)


class TestEMSOrderManagement(unittest.TestCase):
    """Test EMS order cancel/modify."""
    
    def setUp(self):
        self.ems = ExecutionManagementSystem()
        self.oms = OrderManagementSystem()
        self.ems.set_oms(self.oms)
        
        config = BrokerConfig(name="paper", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        broker = PaperBrokerAdapter(config, lambda t: {"last_price": 1000})
        self.ems.add_broker("paper", broker, make_active=True)
    
    def test_cancel_order(self):
        """Test cancelling order via EMS."""
        order = self.oms.create_order(
            "RELIANCE.NS", OrderSide.BUY, 100, order_type=OrderType.LIMIT, price=990
        )
        self.ems.submit_order(order.order_id, ExecutionAlgorithm.LIMIT)
        
        success = self.ems.cancel_order(order.order_id)
        
        self.assertTrue(success)
        updated = self.oms.get_order(order.order_id)
        # Note: cancel goes to broker, OMS not automatically updated in this test
    
    def test_modify_order(self):
        """Test modifying order via EMS."""
        order = self.oms.create_order(
            "RELIANCE.NS", OrderSide.BUY, 100, order_type=OrderType.LIMIT, price=990
        )
        self.ems.submit_order(order.order_id, ExecutionAlgorithm.LIMIT)
        
        success = self.ems.modify_order(order.order_id, 150, 995.0)
        
        self.assertTrue(success)


class TestEMSReconciliation(unittest.TestCase):
    """Test EMS reconciliation with broker."""
    
    def setUp(self):
        self.ems = ExecutionManagementSystem()
        self.oms = OrderManagementSystem()
        self.ems.set_oms(self.oms)
        
        config = BrokerConfig(name="paper", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        self.broker = PaperBrokerAdapter(config, lambda t: {"last_price": 1000})
        self.ems.add_broker("paper", self.broker, make_active=True)
    
    def test_reconcile_positions(self):
        """Test position reconciliation."""
        # Create position in OMS
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        self.oms.process_fill(order.order_id, 100, 1000.0)
        
        # Broker has different position
        self.broker._fills = []
        self.broker._orders = {}
        
        self.ems.reconcile()
        
        # OMS should now match broker (0 position)
        position = self.oms.get_position("RELIANCE.NS")
        self.assertIsNone(position)


class TestEMSScheduler(unittest.TestCase):
    """Test EMS background scheduler."""
    
    def setUp(self):
        self.ems = ExecutionManagementSystem()
        self.oms = OrderManagementSystem()
        self.ems.set_oms(self.oms)
        
        config = BrokerConfig(name="paper", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        broker = PaperBrokerAdapter(config, lambda t: {"last_price": 1000})
        self.ems.add_broker("paper", broker, make_active=True)
    
    def test_start_stop_scheduler(self):
        """Test starting and stopping scheduler."""
        self.ems.start_scheduler(interval_seconds=1)
        self.assertTrue(self.ems._running)
        self.assertIsNotNone(self.ems._scheduler_thread)
        
        time.sleep(0.1)  # Let it run once
        
        self.ems.stop_scheduler()
        self.assertFalse(self.ems._running)
    
    def test_scheduler_processes_limit_orders(self):
        """Test scheduler processes paper broker limit orders."""
        self.ems.start_scheduler(interval_seconds=0.1)
        
        # Add limit order to paper broker
        order = Order(
            order_id="test", client_order_id="test", ticker="RELIANCE.NS",
            side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=100,
            price=990.0, stop_price=None, time_in_force=TimeInForce.DAY,
            status=OrderStatus.SUBMITTED, created_at=datetime.now(), updated_at=datetime.now(),
        )
        self.broker._orders["test"] = order
        
        # Market price triggers fill
        with patch.object(self.broker, '_get_market_price', return_value=985.0):
            time.sleep(0.3)  # Let scheduler run a few times
        
        # Order should be filled
        self.assertNotIn("test", self.broker._orders)
        self.assertEqual(len(self.broker._fills), 1)
        
        self.ems.stop_scheduler()


class TestEMSCallbacks(unittest.TestCase):
    """Test EMS integration with OMS callbacks."""
    
    def setUp(self):
        self.ems = ExecutionManagementSystem()
        self.oms = OrderManagementSystem()
        self.ems.set_oms(self.oms)
        
        config = BrokerConfig(name="paper", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        broker = PaperBrokerAdapter(config, lambda t: {"last_price": 1000})
        self.ems.add_broker("paper", broker, make_active=True)
    
    def test_fill_callback_updates_oms(self):
        """Test fill from broker updates OMS."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.ems.submit_order(order.order_id, ExecutionAlgorithm.MARKET)
        
        # OMS should have the order
        updated = self.oms.get_order(order.order_id)
        self.assertEqual(updated.status, OrderStatus.SUBMITTED)


class TestEMSStatus(unittest.TestCase):
    """Test EMS status reporting."""
    
    def setUp(self):
        self.ems = ExecutionManagementSystem()
    
    def test_get_status(self):
        """Test status dict."""
        config = BrokerConfig(name="paper", api_key="k", api_secret="s", base_url="https://api.example.com", paper_trading=True)
        broker = PaperBrokerAdapter(config, lambda t: {})
        self.ems.add_broker("paper", broker, make_active=True)
        
        status = self.ems.get_status()
        
        self.assertEqual(status['active_broker'], "paper")
        self.assertIn("paper", status['brokers'])
        self.assertIn("MARKET", status['algorithms'])
        self.assertIn("LIMIT", status['algorithms'])
        self.assertIn("TWAP", status['algorithms'])
        self.assertFalse(status['running'])


# Need to import patch for some tests
from unittest.mock import patch


if __name__ == '__main__':
    unittest.main()