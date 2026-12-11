"""
Tests for Order Management System (OMS)
"""

import sys
import os
import unittest
from datetime import datetime
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_bot_enhanced.oms import (
    OrderManagementSystem,
    Order,
    Fill,
    Position,
    OrderStatus,
    OrderSide,
    OrderType,
    TimeInForce,
)


class TestOMSInitialization(unittest.TestCase):
    """Test OMS initialization."""
    
    def test_empty_initialization(self):
        """Test OMS starts empty."""
        oms = OrderManagementSystem()
        self.assertEqual(len(oms._orders), 0)
        self.assertEqual(len(oms._fills), 0)
        self.assertEqual(len(oms._positions), 0)
    
    def test_callbacks_registered(self):
        """Test callback registration."""
        oms = OrderManagementSystem()
        
        order_cb = lambda o: None
        fill_cb = lambda f: None
        pos_cb = lambda p: None
        
        oms.register_order_callback(order_cb)
        oms.register_fill_callback(fill_cb)
        oms.register_position_callback(pos_cb)
        
        self.assertEqual(len(oms._on_order_update), 1)
        self.assertEqual(len(oms._on_fill), 1)
        self.assertEqual(len(oms._on_position_update), 1)


class TestOrderCreation(unittest.TestCase):
    """Test order creation."""
    
    def setUp(self):
        self.oms = OrderManagementSystem()
    
    def test_create_market_order(self):
        """Test creating a market order."""
        order = self.oms.create_order(
            ticker="RELIANCE.NS",
            side=OrderSide.BUY,
            quantity=100,
            order_type=OrderType.MARKET,
            price=None,
            strategy="test_strategy",
            sector="Energy",
        )
        
        self.assertEqual(order.ticker, "RELIANCE.NS")
        self.assertEqual(order.side, OrderSide.BUY)
        self.assertEqual(order.quantity, 100)
        self.assertEqual(order.order_type, OrderType.MARKET)
        self.assertIsNone(order.price)
        self.assertEqual(order.status, OrderStatus.NEW)
        self.assertEqual(order.filled_quantity, 0)
        self.assertEqual(order.strategy, "test_strategy")
        self.assertEqual(order.sector, "Energy")
    
    def test_create_limit_order(self):
        """Test creating a limit order."""
        order = self.oms.create_order(
            ticker="TCS.NS",
            side=OrderSide.SELL,
            quantity=50,
            order_type=OrderType.LIMIT,
            price=3500.0,
        )
        
        self.assertEqual(order.order_type, OrderType.LIMIT)
        self.assertEqual(order.price, 3500.0)
        self.assertEqual(order.side, OrderSide.SELL)
    
    def test_create_stop_order(self):
        """Test creating a stop order."""
        order = self.oms.create_order(
            ticker="INFY.NS",
            side=OrderSide.BUY,
            quantity=25,
            order_type=OrderType.STOP,
            price=0.0,
            stop_price=1500.0,
        )
        
        self.assertEqual(order.order_type, OrderType.STOP)
        self.assertEqual(order.stop_price, 1500.0)
    
    def test_create_stop_limit_order(self):
        """Test creating a stop-limit order."""
        order = self.oms.create_order(
            ticker="HDFCBANK.NS",
            side=OrderSide.SELL,
            quantity=30,
            order_type=OrderType.STOP_LIMIT,
            price=1600.0,
            stop_price=1550.0,
        )
        
        self.assertEqual(order.order_type, OrderType.STOP_LIMIT)
        self.assertEqual(order.price, 1600.0)
        self.assertEqual(order.stop_price, 1550.0)
    
    def test_order_id_generation(self):
        """Test unique order IDs are generated."""
        order1 = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 10)
        order2 = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 10)
        
        self.assertNotEqual(order1.order_id, order2.order_id)
        self.assertTrue(len(order1.order_id) > 20)  # UUID
    
    def test_client_order_id(self):
        """Test custom client order ID."""
        order = self.oms.create_order(
            "RELIANCE.NS", OrderSide.BUY, 10,
            client_order_id="MY_CUSTOM_ID"
        )
        
        self.assertEqual(order.client_order_id, "MY_CUSTOM_ID")
        self.assertEqual(self.oms._order_by_client_id["MY_CUSTOM_ID"], order.order_id)
    
    def test_duplicate_client_order_id_raises(self):
        """Test duplicate client order ID raises error."""
        self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 10, client_order_id="DUPLICATE")
        
        with self.assertRaises(ValueError):
            self.oms.create_order("TCS.NS", OrderSide.BUY, 10, client_order_id="DUPLICATE")


class TestOrderLifecycle(unittest.TestCase):
    """Test order lifecycle transitions."""
    
    def setUp(self):
        self.oms = OrderManagementSystem()
    
    def test_submit_order(self):
        """Test submitting order changes status."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.assertEqual(order.status, OrderStatus.NEW)
        
        submitted = self.oms.submit_order(order.order_id)
        self.assertEqual(submitted.status, OrderStatus.SUBMITTED)
        self.assertTrue(submitted.is_active)
    
    def test_submit_non_new_order_fails(self):
        """Test submitting non-NEW order fails."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        
        with self.assertRaises(ValueError):
            self.oms.submit_order(order.order_id)
    
    def test_cancel_order(self):
        """Test cancelling active order."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        
        cancelled = self.oms.cancel_order(order.order_id)
        self.assertEqual(cancelled.status, OrderStatus.CANCELLED)
        self.assertTrue(cancelled.is_terminal)
        self.assertFalse(cancelled.is_active)
    
    def test_cancel_non_active_fails(self):
        """Test cancelling non-active order fails."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        # Don't submit, just cancel
        with self.assertRaises(ValueError):
            self.oms.cancel_order(order.order_id)
    
    def test_modify_order(self):
        """Test modifying active order."""
        order = self.oms.create_order(
            "RELIANCE.NS", OrderSide.BUY, 100, order_type=OrderType.LIMIT, price=1000
        )
        self.oms.submit_order(order.order_id)
        
        modified = self.oms.modify_order(order.order_id, quantity=150, price=1010)
        self.assertEqual(modified.quantity, 150)
        self.assertEqual(modified.price, 1010)
        self.assertEqual(modified.status, OrderStatus.SUBMITTED)
    
    def test_modify_partial(self):
        """Test partial modification (only quantity or price)."""
        order = self.oms.create_order(
            "RELIANCE.NS", OrderSide.BUY, 100, order_type=OrderType.LIMIT, price=1000
        )
        self.oms.submit_order(order.order_id)
        
        # Only modify quantity
        modified = self.oms.modify_order(order.order_id, quantity=150)
        self.assertEqual(modified.quantity, 150)
        self.assertEqual(modified.price, 1000)  # Unchanged
        
        # Only modify price
        modified = self.oms.modify_order(order.order_id, price=1020)
        self.assertEqual(modified.price, 1020)
        self.assertEqual(modified.quantity, 150)  # Unchanged


class TestFillProcessing(unittest.TestCase):
    """Test fill processing and position updates."""
    
    def setUp(self):
        self.oms = OrderManagementSystem()
    
    def test_process_full_fill(self):
        """Test processing a complete fill."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        
        updated_order, fill = self.oms.process_fill(
            order_id=order.order_id,
            fill_quantity=100,
            fill_price=1000.0,
        )
        
        self.assertEqual(updated_order.status, OrderStatus.FILLED)
        self.assertEqual(updated_order.filled_quantity, 100)
        self.assertEqual(updated_order.avg_fill_price, 1000.0)
        self.assertEqual(fill.quantity, 100)
        self.assertEqual(fill.price, 1000.0)
    
    def test_process_partial_fill(self):
        """Test processing a partial fill."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        
        # First partial fill
        updated_order, fill1 = self.oms.process_fill(
            order_id=order.order_id,
            fill_quantity=30,
            fill_price=1000.0,
        )
        self.assertEqual(updated_order.status, OrderStatus.PARTIAL_FILL)
        self.assertEqual(updated_order.filled_quantity, 30)
        self.assertEqual(updated_order.avg_fill_price, 1000.0)
        
        # Second partial fill at different price
        updated_order, fill2 = self.oms.process_fill(
            order_id=order.order_id,
            fill_quantity=70,
            fill_price=1010.0,
        )
        self.assertEqual(updated_order.status, OrderStatus.FILLED)
        self.assertEqual(updated_order.filled_quantity, 100)
        # Average price = (30*1000 + 70*1010) / 100 = 1007
        self.assertAlmostEqual(updated_order.avg_fill_price, 1007.0, places=1)
    
    def test_fill_exceeds_remaining_fails(self):
        """Test fill exceeding remaining quantity fails."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        
        with self.assertRaises(ValueError):
            self.oms.process_fill(order.order_id, 150, 1000.0)
    
    def test_fill_non_active_fails(self):
        """Test fill on non-active order fails."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        # Not submitted
        
        with self.assertRaises(ValueError):
            self.oms.process_fill(order.order_id, 50, 1000.0)
    
    def test_sell_fill_creates_short_position(self):
        """Test sell order fill creates short position."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.SELL, 100)
        self.oms.submit_order(order.order_id)
        
        self.oms.process_fill(order.order_id, 100, 1000.0)
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertIsNotNone(position)
        self.assertEqual(position.quantity, -100)  # Short
        self.assertEqual(position.avg_entry_price, 1000.0)
        self.assertEqual(position.side, "SHORT")
    
    def test_buy_then_sell_flattens_position(self):
        """Test buy then sell flattens position."""
        # Buy 100
        buy_order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(buy_order.order_id)
        self.oms.process_fill(buy_order.order_id, 100, 1000.0)
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertEqual(position.quantity, 100)
        self.assertEqual(position.side, "LONG")
        
        # Sell 100
        sell_order = self.oms.create_order("RELIANCE.NS", OrderSide.SELL, 100)
        self.oms.submit_order(sell_order.order_id)
        self.oms.process_fill(sell_order.order_id, 100, 1010.0)
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertIsNone(position)  # Should be flat
    
    def test_buy_then_partial_sell(self):
        """Test buy then partial sell reduces position."""
        buy_order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(buy_order.order_id)
        self.oms.process_fill(buy_order.order_id, 100, 1000.0)
        
        sell_order = self.oms.create_order("RELIANCE.NS", OrderSide.SELL, 30)
        self.oms.submit_order(sell_order.order_id)
        self.oms.process_fill(sell_order.order_id, 30, 1010.0)
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertEqual(position.quantity, 70)
        self.assertEqual(position.avg_entry_price, 1000.0)  # Unchanged for long reduction
        self.assertEqual(position.realized_pnl, 300.0)  # (1010-1000)*30
    
    def test_sell_then_buy_flattens_short(self):
        """Test sell then buy flattens short position."""
        sell_order = self.oms.create_order("RELIANCE.NS", OrderSide.SELL, 100)
        self.oms.submit_order(sell_order.order_id)
        self.oms.process_fill(sell_order.order_id, 100, 1000.0)
        
        buy_order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(buy_order.order_id)
        self.oms.process_fill(buy_order.order_id, 100, 990.0)
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertIsNone(position)  # Flat
    
    def test_flip_long_to_short(self):
        """Test selling more than long position flips to short."""
        buy_order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(buy_order.order_id)
        self.oms.process_fill(buy_order.order_id, 100, 1000.0)
        
        # Sell 150 (100 to close long, 50 short)
        sell_order = self.oms.create_order("RELIANCE.NS", OrderSide.SELL, 150)
        self.oms.submit_order(sell_order.order_id)
        self.oms.process_fill(sell_order.order_id, 150, 1010.0)
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertEqual(position.quantity, -50)  # Short 50
        self.assertEqual(position.side, "SHORT")
        self.assertEqual(position.avg_entry_price, 1010.0)  # New short at fill price
        # Realized PnL on closed 100: (1010-1000)*100 = 1000
        self.assertEqual(position.realized_pnl, 1000.0)


class TestPositionTracking(unittest.TestCase):
    """Test position tracking and P&L."""
    
    def setUp(self):
        self.oms = OrderManagementSystem()
    
    def test_update_position_market_value(self):
        """Test updating unrealized P&L with market price."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        self.oms.process_fill(order.order_id, 100, 1000.0)
        
        # Update market price to 1050
        self.oms.update_position_market_value("RELIANCE.NS", 1050.0)
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertEqual(position.unrealized_pnl, 5000.0)  # (1050-1000)*100
    
    def test_update_short_position_market_value(self):
        """Test updating unrealized P&L for short position."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.SELL, 100)
        self.oms.submit_order(order.order_id)
        self.oms.process_fill(order.order_id, 100, 1000.0)
        
        # Price drops to 950 (good for short)
        self.oms.update_position_market_value("RELIANCE.NS", 950.0)
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertEqual(position.unrealized_pnl, 5000.0)  # (1000-950)*100
    
    def test_get_all_positions(self):
        """Test getting all positions."""
        for ticker, qty in [("RELIANCE.NS", 100), ("TCS.NS", 50), ("INFY.NS", -30)]:
            order = self.oms.create_order(ticker, OrderSide.BUY if qty > 0 else OrderSide.SELL, abs(qty))
            self.oms.submit_order(order.order_id)
            self.oms.process_fill(order.order_id, abs(qty), 1000.0)
        
        positions = self.oms.get_all_positions()
        self.assertEqual(len(positions), 3)
        self.assertEqual(positions["RELIANCE.NS"].quantity, 100)
        self.assertEqual(positions["TCS.NS"].quantity, 50)
        self.assertEqual(positions["INFY.NS"].quantity, -30)
    
    def test_get_net_exposure(self):
        """Test net exposure calculation."""
        # Long 100 @ 1000 = 100000
        # Short 50 @ 2000 = -100000
        # Net = 0
        buy_order = self.oms.create_order("STOCK1.NS", OrderSide.BUY, 100)
        self.oms.submit_order(buy_order.order_id)
        self.oms.process_fill(buy_order.order_id, 100, 1000.0)
        
        sell_order = self.oms.create_order("STOCK2.NS", OrderSide.SELL, 50)
        self.oms.submit_order(sell_order.order_id)
        self.oms.process_fill(sell_order.order_id, 50, 2000.0)
        
        self.assertEqual(self.oms.get_net_exposure(), 0.0)
    
    def test_get_gross_exposure(self):
        """Test gross exposure calculation."""
        buy_order = self.oms.create_order("STOCK1.NS", OrderSide.BUY, 100)
        self.oms.submit_order(buy_order.order_id)
        self.oms.process_fill(buy_order.order_id, 100, 1000.0)
        
        sell_order = self.oms.create_order("STOCK2.NS", OrderSide.SELL, 50)
        self.oms.submit_order(sell_order.order_id)
        self.oms.process_fill(sell_order.order_id, 50, 2000.0)
        
        # Gross = 100*1000 + 50*2000 = 200000
        self.assertEqual(self.oms.get_gross_exposure(), 200000.0)


class TestOrderQueries(unittest.TestCase):
    """Test order query methods."""
    
    def setUp(self):
        self.oms = OrderManagementSystem()
    
    def test_get_order(self):
        """Test getting order by ID."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        fetched = self.oms.get_order(order.order_id)
        self.assertEqual(fetched.order_id, order.order_id)
        
        # Non-existent
        self.assertIsNone(self.oms.get_order("NONEXISTENT"))
    
    def test_get_order_by_client_id(self):
        """Test getting order by client order ID."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100, client_order_id="MY_ID")
        fetched = self.oms.get_order_by_client_id("MY_ID")
        self.assertEqual(fetched.order_id, order.order_id)
    
    def test_get_active_orders(self):
        """Test getting active orders."""
        order1 = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        order2 = self.oms.create_order("TCS.NS", OrderSide.BUY, 50)
        
        self.oms.submit_order(order1.order_id)
        # order2 stays NEW
        
        active = self.oms.get_active_orders()
        self.assertEqual(len(active), 2)
        
        # Filter by ticker
        active_reliance = self.oms.get_active_orders(ticker="RELIANCE.NS")
        self.assertEqual(len(active_reliance), 1)
        self.assertEqual(active_reliance[0].ticker, "RELIANCE.NS")
    
    def test_get_order_history(self):
        """Test order history retrieval."""
        for i in range(15):
            order = self.oms.create_order(f"STOCK{i}.NS", OrderSide.BUY, 10)
            self.oms.submit_order(order.order_id)
            self.oms.process_fill(order.order_id, 10, 1000.0)
        
        history = self.oms.get_order_history(limit=10)
        self.assertEqual(len(history), 10)
        
        # Should be sorted by creation time descending
        for i in range(len(history) - 1):
            self.assertGreaterEqual(history[i].created_at, history[i+1].created_at)
    
    def test_get_fills(self):
        """Test fill retrieval."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        self.oms.process_fill(order.order_id, 100, 1000.0)
        
        fills = self.oms.get_fills(order_id=order.order_id)
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0].order_id, order.order_id)
        self.assertEqual(fills[0].quantity, 100)


class TestReconciliation(unittest.TestCase):
    """Test broker reconciliation."""
    
    def setUp(self):
        self.oms = OrderManagementSystem()
    
    def test_reconcile_positions_match(self):
        """Test reconciliation when positions match."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        self.oms.process_fill(order.order_id, 100, 1000.0)
        
        broker_positions = {
            "RELIANCE.NS": {"quantity": 100, "avg_price": 1000.0}
        }
        
        self.oms.reconcile_with_broker(broker_positions, [])
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertEqual(position.quantity, 100)
    
    def test_reconcile_quantity_mismatch(self):
        """Test reconciliation fixes quantity mismatch."""
        order = self.oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        self.oms.submit_order(order.order_id)
        self.oms.process_fill(order.order_id, 100, 1000.0)
        
        # Broker says 80
        broker_positions = {
            "RELIANCE.NS": {"quantity": 80, "avg_price": 1000.0}
        }
        
        self.oms.reconcile_with_broker(broker_positions, [])
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertEqual(position.quantity, 80)  # Synced to broker
    
    def test_reconcile_missing_in_oms(self):
        """Test reconciliation adds position missing in OMS."""
        broker_positions = {
            "RELIANCE.NS": {"quantity": 50, "avg_price": 1000.0, "sector": "Energy"}
        }
        
        self.oms.reconcile_with_broker(broker_positions, [])
        
        position = self.oms.get_position("RELIANCE.NS")
        self.assertIsNotNone(position)
        self.assertEqual(position.quantity, 50)
        self.assertEqual(position.sector, "Energy")


class TestMetrics(unittest.TestCase):
    """Test OMS metrics."""
    
    def setUp(self):
        self.oms = OrderManagementSystem()
    
    def test_get_metrics(self):
        """Test metrics calculation."""
        # Create some orders
        for i in range(10):
            order = self.oms.create_order(f"STOCK{i}.NS", OrderSide.BUY, 10)
            self.oms.submit_order(order.order_id)
            if i < 8:
                self.oms.process_fill(order.order_id, 10, 1000.0)
            else:
                self.oms.cancel_order(order.order_id)
        
        metrics = self.oms.get_metrics()
        
        self.assertEqual(metrics['total_orders'], 10)
        self.assertEqual(metrics['filled_orders'], 8)
        self.assertEqual(metrics['cancelled_orders'], 2)
        self.assertEqual(metrics['active_orders'], 0)
        self.assertAlmostEqual(metrics['fill_rate'], 0.8)
        self.assertEqual(metrics['open_positions'], 8)


class TestThreadSafety(unittest.TestCase):
    """Test thread-safe operations."""
    
    def test_concurrent_order_creation(self):
        """Test creating orders from multiple threads."""
        oms = OrderManagementSystem()
        errors = []
        
        def create_orders():
            try:
                for i in range(100):
                    oms.create_order(f"STOCK{i}.NS", OrderSide.BUY, 10)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=create_orders) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        self.assertEqual(len(errors), 0)
        self.assertEqual(len(oms._orders), 1000)
    
    def test_concurrent_fill_processing(self):
        """Test processing fills from multiple threads."""
        oms = OrderManagementSystem()
        order = oms.create_order("RELIANCE.NS", OrderSide.BUY, 1000)
        oms.submit_order(order.order_id)
        
        errors = []
        
        def process_fills():
            try:
                for i in range(10):
                    oms.process_fill(order.order_id, 10, 1000.0 + i)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=process_fills) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        self.assertEqual(len(errors), 0)
        # Total fills should be 100 (10 threads * 10 fills * 10 qty)
        # But order only has 1000 qty, so should fill completely
        final_order = oms.get_order(order.order_id)
        self.assertEqual(final_order.filled_quantity, 1000)
        self.assertEqual(final_order.status, OrderStatus.FILLED)


class TestCallbacks(unittest.TestCase):
    """Test callback notifications."""
    
    def test_order_callback_fired(self):
        """Test order update callback is fired."""
        oms = OrderManagementSystem()
        events = []
        
        def on_order(order):
            events.append(('order', order.order_id, order.status))
        
        oms.register_order_callback(on_order)
        
        order = oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        oms.submit_order(order.order_id)
        oms.process_fill(order.order_id, 100, 1000.0)
        
        # Should have events for NEW, SUBMITTED, FILLED
        order_events = [e for e in events if e[0] == 'order']
        statuses = [e[2] for e in order_events]
        self.assertIn(OrderStatus.NEW.value, statuses)
        self.assertIn(OrderStatus.SUBMITTED.value, statuses)
        self.assertIn(OrderStatus.FILLED.value, statuses)
    
    def test_fill_callback_fired(self):
        """Test fill callback is fired."""
        oms = OrderManagementSystem()
        fills = []
        
        def on_fill(fill):
            fills.append(fill)
        
        oms.register_fill_callback(on_fill)
        
        order = oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        oms.submit_order(order.order_id)
        oms.process_fill(order.order_id, 100, 1000.0)
        
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0].quantity, 100)
    
    def test_position_callback_fired(self):
        """Test position update callback is fired."""
        oms = OrderManagementSystem()
        positions = []
        
        def on_position(pos):
            positions.append(pos)
        
        oms.register_position_callback(on_position)
        
        order = oms.create_order("RELIANCE.NS", OrderSide.BUY, 100)
        oms.submit_order(order.order_id)
        oms.process_fill(order.order_id, 100, 1000.0)
        
        self.assertGreater(len(positions), 0)
        # Should have position updates
        final_positions = [p for p in positions if p.ticker == "RELIANCE.NS"]
        self.assertGreater(len(final_positions), 0)


if __name__ == '__main__':
    unittest.main()