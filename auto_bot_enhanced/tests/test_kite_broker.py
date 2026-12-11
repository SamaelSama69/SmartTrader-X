"""
Tests for Kite Connect (Zerodha) Broker Integration
"""

import os
import sys
import unittest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_bot_enhanced.kite_broker import (
    KiteBroker,
    create_kite_broker,
    Instrument,
    Quote,
    Order,
    OrderType,
    ProductType,
    TransactionType,
    OrderStatus,
    Exchange,
)


class TestKiteBrokerInitialization(unittest.TestCase):
    """Test KiteBroker initialization."""
    
    def test_init_with_env_vars(self):
        """Test initialization with environment variables."""
        with patch.dict(os.environ, {
            'ZERODHA_API_KEY': 'test_key',
            'ZERODHA_API_SECRET': 'test_secret',
        }):
            broker = KiteBroker(paper_trading=True)
            self.assertEqual(broker.api_key, 'test_key')
            self.assertEqual(broker.api_secret, 'test_secret')
            self.assertTrue(broker.paper_trading)
    
    def test_init_with_explicit_params(self):
        """Test initialization with explicit parameters."""
        broker = KiteBroker(
            api_key='explicit_key',
            api_secret='explicit_secret',
            paper_trading=False,
        )
        self.assertEqual(broker.api_key, 'explicit_key')
        self.assertEqual(broker.api_secret, 'explicit_secret')
        self.assertFalse(broker.paper_trading)
    
    def test_paper_trading_mode_default(self):
        """Test paper trading mode defaults to True."""
        broker = KiteBroker(api_key='key', api_secret='secret')
        self.assertTrue(broker.paper_trading)


class TestKiteBrokerPaperTrading(unittest.TestCase):
    """Test paper trading functionality."""
    
    def setUp(self):
        self.broker = create_kite_broker(paper_trading=True)
    
    def test_place_paper_market_order(self):
        """Test placing a paper market order."""
        # Mock market data
        with patch.object(self.broker, 'get_quotes', return_value={
            'RELIANCE': Mock(last_price=2500.0)
        }):
            order = self.broker.place_order(
                tradingsymbol="RELIANCE",
                exchange="NSE",
                transaction_type="BUY",
                quantity=10,
                order_type="MARKET",
                product="CNC",
            )
        
        self.assertIsNotNone(order.order_id)
        self.assertTrue(order.order_id.startswith('PAPER_'))
        self.assertEqual(order.status, OrderStatus.COMPLETE.value)
        self.assertEqual(order.filled_quantity, 10)
        self.assertEqual(order.tradingsymbol, "RELIANCE")
        self.assertEqual(order.transaction_type, "BUY")
    
    def test_place_paper_limit_order(self):
        """Test placing a paper limit order."""
        order = self.broker.place_order(
            tradingsymbol="RELIANCE",
            exchange="NSE",
            transaction_type="SELL",
            quantity=5,
            order_type="LIMIT",
            product="CNC",
            price=2600.0,
        )
        
        self.assertEqual(order.order_type, "LIMIT")
        self.assertEqual(order.price, 2600.0)
        self.assertEqual(order.transaction_type, "SELL")
    
    def test_paper_positions_tracking(self):
        """Test paper positions are tracked correctly."""
        # In paper trading mode, get_quotes returns simulated data
        # We'll directly test the position tracking by placing orders
        # The fill price will be 1000.0 (default simulated price)
        
        # Buy 10
        self.broker.place_order(
            tradingsymbol="RELIANCE",
            exchange="NSE",
            transaction_type="BUY",
            quantity=10,
            order_type="MARKET",
            product="CNC",
        )
        
        # Sell 5
        self.broker.place_order(
            tradingsymbol="RELIANCE",
            exchange="NSE",
            transaction_type="SELL",
            quantity=5,
            order_type="MARKET",
            product="CNC",
        )
        
        positions = self.broker.get_positions()
        self.assertIn('net', positions)
        
        reliance_pos = next((p for p in positions['net'] if p['tradingsymbol'] == 'RELIANCE'), None)
        self.assertIsNotNone(reliance_pos)
        self.assertEqual(reliance_pos['quantity'], 5)  # 10 - 5 = 5 long
    
    def test_paper_order_history(self):
        """Test paper order history retrieval."""
        with patch.object(self.broker, 'get_quotes', return_value={
            'RELIANCE': Mock(last_price=2500.0)
        }):
            order1 = self.broker.place_order(
                tradingsymbol="RELIANCE",
                exchange="NSE",
                transaction_type="BUY",
                quantity=10,
                order_type="MARKET",
                product="CNC",
            )
            
            order2 = self.broker.place_order(
                tradingsymbol="TCS",
                exchange="NSE",
                transaction_type="BUY",
                quantity=5,
                order_type="MARKET",
                product="CNC",
            )
        
        # Get all orders
        all_orders = self.broker.get_order_history()
        self.assertEqual(len(all_orders), 2)
        
        # Get specific order
        specific_order = self.broker.get_order_history(order_id=order1.order_id)
        self.assertEqual(len(specific_order), 1)
        self.assertEqual(specific_order[0].order_id, order1.order_id)
    
    def test_paper_trades(self):
        """Test paper trade history."""
        with patch.object(self.broker, 'get_quotes', return_value={
            'RELIANCE': Mock(last_price=2500.0)
        }):
            self.broker.place_order(
                tradingsymbol="RELIANCE",
                exchange="NSE",
                transaction_type="BUY",
                quantity=10,
                order_type="MARKET",
                product="CNC",
            )
        
        trades = self.broker.get_trades()
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]['tradingsymbol'], 'RELIANCE')
        self.assertEqual(trades[0]['transaction_type'], 'BUY')
        self.assertEqual(trades[0]['quantity'], 10)


class TestKiteBrokerDataClasses(unittest.TestCase):
    """Test data class structures."""
    
    def test_instrument_dataclass(self):
        """Test Instrument dataclass."""
        inst = Instrument(
            instrument_token=12345,
            exchange_token=67890,
            tradingsymbol="RELIANCE",
            name="Reliance Industries Ltd",
            last_price=2500.0,
            expiry=None,
            strike=0.0,
            tick_size=0.05,
            lot_size=1,
            instrument_type="EQ",
            segment="NSE",
            exchange="NSE",
        )
        self.assertEqual(inst.tradingsymbol, "RELIANCE")
        self.assertEqual(inst.instrument_token, 12345)
    
    def test_quote_dataclass(self):
        """Test Quote dataclass."""
        quote = Quote(
            instrument_token=12345,
            last_price=2500.0,
            last_quantity=100,
            average_price=2495.0,
            volume=1000000,
            buy_quantity=50000,
            sell_quantity=60000,
            ohlc={'open': 2480, 'high': 2520, 'low': 2470, 'close': 2500},
            change=0.8,
            last_trade_time=datetime.now(),
            oi=0,
            oi_day_high=0,
            oi_day_low=0,
            timestamp=datetime.now(),
        )
        self.assertEqual(quote.last_price, 2500.0)
        self.assertEqual(quote.change, 0.8)
    
    def test_order_dataclass(self):
        """Test Order dataclass."""
        order = Order(
            order_id="ORDER_123",
            parent_order_id=None,
            exchange_order_id="EXCH_123",
            tradingsymbol="RELIANCE",
            exchange="NSE",
            transaction_type="BUY",
            order_type="MARKET",
            product="CNC",
            variety="regular",
            quantity=10,
            price=0.0,
            trigger_price=0.0,
            average_price=2500.0,
            filled_quantity=10,
            pending_quantity=0,
            status="COMPLETE",
            status_message="",
            status_message_raw="",
            order_timestamp=datetime.now(),
            exchange_timestamp=datetime.now(),
            tags={},
        )
        self.assertEqual(order.order_id, "ORDER_123")
        self.assertEqual(order.remaining_quantity, 0)
        self.assertTrue(order.is_complete)
        self.assertTrue(order.is_terminal)


class TestKiteBrokerAdapter(unittest.TestCase):
    """Test KiteBrokerAdapter for EMS integration."""
    
    def setUp(self):
        from auto_bot_enhanced.ems import BrokerConfig, OrderType
        from auto_bot_enhanced.kite_adapter import KiteBrokerAdapter
        
        config = BrokerConfig(
            name="zerodha",
            api_key="test_key",
            api_secret="test_secret",
            base_url="https://api.kite.trade",
            paper_trading=True,
        )
        
        # Mock KiteConnect to avoid initialization issues
        with patch('auto_bot_enhanced.kite_broker.KiteConnect') as mock_kite_class:
            mock_kite = Mock()
            mock_kite_class.return_value = mock_kite
            mock_kite.login_url.return_value = "https://kite.zerodha.com/connect/login?api_key=test_key"
            
            self.adapter = KiteBrokerAdapter(config)
        
        self.OrderType = OrderType
    
    def test_adapter_initialization(self):
        """Test adapter initializes correctly."""
        self.assertIsNotNone(self.adapter.kite_broker)
        self.assertTrue(self.adapter.kite_broker.paper_trading)
    
    def test_map_order_type(self):
        """Test order type mapping."""
        self.assertEqual(self.adapter._map_order_type(self.OrderType.MARKET), "MARKET")
        self.assertEqual(self.adapter._map_order_type(self.OrderType.LIMIT), "LIMIT")
        self.assertEqual(self.adapter._map_order_type(self.OrderType.STOP), "SL-M")
        self.assertEqual(self.adapter._map_order_type(self.OrderType.STOP_LIMIT), "SL")
    
    def test_get_login_url(self):
        """Test getting login URL."""
        url = self.adapter.get_login_url()
        self.assertIn("kite.zerodha.com/connect/login", url)
        self.assertIn("api_key=test_key", url)


class TestKiteBrokerAuthentication(unittest.TestCase):
    """Test authentication flow (mocked)."""
    
    def test_generate_session_mock(self):
        """Test session generation with mocked KiteConnect."""
        with patch('auto_bot_enhanced.kite_broker.KiteConnect') as mock_kite_class:
            mock_kite = Mock()
            mock_kite_class.return_value = mock_kite
            mock_kite.generate_session.return_value = {
                'access_token': 'test_access_token',
                'user_id': 'TEST123',
                'public_token': 'public_token_123',
            }
            
            broker = KiteBroker(
                api_key='test_key',
                api_secret='test_secret',
                paper_trading=False,
            )
            broker._kite = mock_kite
            
            result = broker.generate_session('test_request_token')
            
            self.assertEqual(result['access_token'], 'test_access_token')
            self.assertEqual(broker.access_token, 'test_access_token')
            self.assertTrue(broker.is_authenticated())
    
    def test_invalidate_token(self):
        """Test token invalidation."""
        with patch('auto_bot_enhanced.kite_broker.KiteConnect') as mock_kite_class:
            mock_kite = Mock()
            mock_kite_class.return_value = mock_kite
            
            broker = KiteBroker(
                api_key='test_key',
                api_secret='test_secret',
                access_token='existing_token',
                paper_trading=False,
            )
            broker._kite = mock_kite
            
            result = broker.invalidate_access_token()
            
            self.assertTrue(result)
            self.assertEqual(broker.access_token, "")
            self.assertIsNone(broker._credentials)
            mock_kite.invalidate_access_token.assert_called_once()


class TestKiteBrokerRateLimiting(unittest.TestCase):
    """Test rate limiting behavior."""
    
    def test_rate_limit_enforced(self):
        """Test that rate limiting is enforced."""
        broker = create_kite_broker(paper_trading=True)
        
        # Mock time to control rate limiting
        time_values = [0, 0.05, 0.15, 0.25]  # First call, second call (too fast), third call (OK), final
        call_count = 0
        
        def mock_time():
            nonlocal call_count
            val = time_values[call_count] if call_count < len(time_values) else time_values[-1]
            call_count += 1
            return val
        
        with patch('time.time', side_effect=mock_time):
            with patch('time.sleep') as mock_sleep:
                broker._rate_limit()  # First call - no wait
                broker._rate_limit()  # Second call - should wait
                broker._rate_limit()  # Third call - should wait
                
                # Should have called sleep at least once
                self.assertGreaterEqual(mock_sleep.call_count, 1)


class TestCreateKiteBrokerFactory(unittest.TestCase):
    """Test factory function."""
    
    def test_create_with_env(self):
        """Test factory with environment variables."""
        with patch.dict(os.environ, {
            'ZERODHA_API_KEY': 'env_key',
            'ZERODHA_API_SECRET': 'env_secret',
        }):
            broker = create_kite_broker(paper_trading=True)
            self.assertEqual(broker.api_key, 'env_key')
            self.assertEqual(broker.api_secret, 'env_secret')
    
    def test_create_with_explicit(self):
        """Test factory with explicit parameters."""
        broker = create_kite_broker(
            api_key='explicit_key',
            api_secret='explicit_secret',
            paper_trading=False,
        )
        self.assertEqual(broker.api_key, 'explicit_key')
        self.assertEqual(broker.api_secret, 'explicit_secret')
        self.assertFalse(broker.paper_trading)


class TestKiteBrokerEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""
    
    def test_get_quotes_unauthenticated(self):
        """Test get_quotes raises error when not authenticated."""
        broker = create_kite_broker(paper_trading=False)
        broker.access_token = ""  # Not authenticated
        
        with self.assertRaises(RuntimeError):
            broker.get_quotes(["RELIANCE"])
    
    def test_place_order_unauthenticated_live(self):
        """Test place_order raises error when not authenticated in live mode."""
        broker = create_kite_broker(paper_trading=False)
        broker.access_token = ""  # Not authenticated
        
        with self.assertRaises(RuntimeError):
            broker.place_order(
                tradingsymbol="RELIANCE",
                exchange="NSE",
                transaction_type="BUY",
                quantity=10,
            )
    
    def test_get_instrument_token_not_found(self):
        """Test get_instrument_token returns None for unknown symbol."""
        broker = create_kite_broker(paper_trading=True)
        # Mock _fetch_instruments to return empty list
        with patch.object(broker, '_fetch_instruments', return_value=[]):
            # Also clear the cache
            broker._instruments_cache = {}
            token = broker.get_instrument_token("UNKNOWN_SYMBOL")
            self.assertIsNone(token)
    
    def test_search_instruments(self):
        """Test instrument search."""
        broker = create_kite_broker(paper_trading=True)
        
        mock_inst = Instrument(
            instrument_token=123,
            exchange_token=456,
            tradingsymbol="RELIANCE",
            name="Reliance Industries Ltd",
            last_price=2500,
            expiry=None,
            strike=0,
            tick_size=0.05,
            lot_size=1,
            instrument_type="EQ",
            segment="NSE",
            exchange="NSE",
        )
        
        with patch.object(broker, '_fetch_instruments', return_value=[mock_inst]):
            results = broker.search_instruments("RELI")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].tradingsymbol, "RELIANCE")


if __name__ == '__main__':
    unittest.main()