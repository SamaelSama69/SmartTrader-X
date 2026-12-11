"""
Kite Connect Adapter for EMS (Execution Management System)

Implements the BrokerAdapter protocol for Kite Connect (Zerodha) integration.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any
from datetime import datetime
import logging
import threading

from auto_bot_enhanced.ems import BaseBrokerAdapter, BrokerConfig, Order, OrderStatus, OrderSide, OrderType, TimeInForce, Fill
from auto_bot_enhanced.kite_broker import KiteBroker

logger = logging.getLogger(__name__)


class KiteBrokerAdapter(BaseBrokerAdapter):
    """
    Kite Connect (Zerodha) broker adapter for EMS.
    
    Wraps KiteBroker to provide EMS-compatible interface.
    """
    
    def __init__(self, config: BrokerConfig):
        """
        Initialize Kite adapter.
        
        Args:
            config: BrokerConfig with api_key, api_secret, access_token, paper_trading
        """
        # Create KiteBroker instance
        self.kite_broker = KiteBroker(
            api_key=config.api_key,
            api_secret=config.api_secret,
            access_token=config.api_key,  # This should be access_token, but using api_key as placeholder
            paper_trading=config.paper_trading,
        )
        
        # Override access_token if provided separately
        if hasattr(config, 'access_token') and config.access_token:
            self.kite_broker.access_token = config.access_token
            if self.kite_broker._kite:
                self.kite_broker._kite.set_access_token(config.access_token)
        
        super().__init__(config)
        self._order_mapping: Dict[str, str] = {}  # EMS order_id -> Kite order_id
        self._reverse_mapping: Dict[str, str] = {}  # Kite order_id -> EMS order_id
        self._lock = threading.Lock()
    
    def _do_connect(self) -> bool:
        """Connect to Kite API."""
        try:
            if self.kite_broker.paper_trading:
                logger.info("Kite adapter connected (paper trading mode)")
                return True
            
            # For live trading, check if we have valid auth
            if self.kite_broker.is_authenticated():
                profile = self.kite_broker.get_profile()
                if profile:
                    logger.info(f"Kite adapter connected for user: {profile.get('user_id')}")
                    return True
            
            logger.warning("Kite adapter: Not authenticated for live trading")
            return False
        except Exception as e:
            logger.error(f"Kite connection failed: {e}")
            return False
    
    def _do_disconnect(self) -> bool:
        """Disconnect from Kite API."""
        # Nothing special to do for Kite
        logger.info("Kite adapter disconnected")
        return True
    
    def _do_place_order(self, order: Order) -> Dict[str, Any]:
        """Place order via Kite."""
        try:
            # Map EMS order types to Kite
            kite_order_type = self._map_order_type(order.order_type)
            kite_product = self._map_product(order.time_in_force)
            kite_variety = "regular"  # Default to regular
            
            kite_order = self.kite_broker.place_order(
                tradingsymbol=order.ticker.replace('.NS', '').replace('.BO', ''),
                exchange="NSE",
                transaction_type=order.side.value,
                quantity=order.quantity,
                order_type=kite_order_type,
                product=kite_product,
                variety=kite_variety,
                price=order.price or 0.0,
                trigger_price=order.stop_price or 0.0,
            )
            
            kite_order_id = kite_order.order_id
            
            # Store mapping
            with self._lock:
                self._order_mapping[order.order_id] = kite_order_id
                self._reverse_mapping[kite_order_id] = order.order_id
            
            return {
                'status': 'submitted' if kite_order.status != 'COMPLETE' else 'filled',
                'order_id': kite_order_id,
                'filled_qty': kite_order.filled_quantity,
                'avg_price': kite_order.average_price,
            }
        except Exception as e:
            logger.error(f"Kite place order failed: {e}")
            return {'status': 'rejected', 'reason': str(e)}
    
    def _do_cancel_order(self, order_id: str) -> bool:
        """Cancel order via Kite."""
        try:
            with self._lock:
                kite_order_id = self._order_mapping.get(order_id)
            
            if not kite_order_id:
                logger.warning(f"No Kite order mapping for EMS order: {order_id}")
                return False
            
            success = self.kite_broker.cancel_order(kite_order_id)
            return success
        except Exception as e:
            logger.error(f"Kite cancel order failed: {e}")
            return False
    
    def _do_modify_order(self, order_id: str, quantity: int, price: float) -> bool:
        """Modify order via Kite."""
        try:
            with self._lock:
                kite_order_id = self._order_mapping.get(order_id)
            
            if not kite_order_id:
                logger.warning(f"No Kite order mapping for EMS order: {order_id}")
                return False
            
            self.kite_broker.modify_order(
                order_id=kite_order_id,
                quantity=quantity,
                price=price,
            )
            return True
        except Exception as e:
            logger.error(f"Kite modify order failed: {e}")
            return False
    
    def _do_get_order_status(self, order_id: str) -> Dict[str, Any]:
        """Get order status from Kite."""
        try:
            with self._lock:
                kite_order_id = self._order_mapping.get(order_id)
            
            if not kite_order_id:
                return {'status': 'unknown'}
            
            orders = self.kite_broker.get_order_history(order_id=kite_order_id)
            if not orders:
                return {'status': 'unknown'}
            
            kite_order = orders[0]
            return {
                'status': kite_order.status.lower(),
                'filled_qty': kite_order.filled_quantity,
                'avg_price': kite_order.average_price,
            }
        except Exception as e:
            logger.error(f"Kite get order status failed: {e}")
            return {'status': 'error', 'reason': str(e)}
    
    def _do_get_positions(self) -> Dict[str, Dict]:
        """Get positions from Kite."""
        try:
            positions_data = self.kite_broker.get_positions()
            net_positions = positions_data.get('net', [])
            
            result = {}
            for pos in net_positions:
                symbol = pos['tradingsymbol']
                result[symbol] = {
                    'quantity': pos['quantity'],
                    'avg_price': pos['average_price'],
                    'last_price': pos['last_price'],
                    'pnl': pos['pnl'],
                }
            return result
        except Exception as e:
            logger.error(f"Kite get positions failed: {e}")
            return {}
    
    def _do_get_fills(self, order_id: Optional[str] = None) -> List[Dict]:
        """Get fills from Kite."""
        try:
            kite_order_id = None
            if order_id:
                with self._lock:
                    kite_order_id = self._order_mapping.get(order_id)
            
            trades = self.kite_broker.get_trades(order_id=kite_order_id)
            
            result = []
            for trade in trades:
                result.append({
                    'fill_id': trade.get('trade_id', ''),
                    'order_id': trade.get('order_id', ''),
                    'ticker': trade['tradingsymbol'],
                    'side': trade['transaction_type'].lower(),
                    'quantity': trade['quantity'],
                    'price': trade['price'],
                    'timestamp': trade['trade_timestamp'].isoformat() if isinstance(trade['trade_timestamp'], datetime) else trade['trade_timestamp'],
                    'commission': 0.0,
                })
            return result
        except Exception as e:
            logger.error(f"Kite get fills failed: {e}")
            return []
    
    def _map_order_type(self, order_type: OrderType) -> str:
        """Map EMS order type to Kite order type."""
        mapping = {
            OrderType.MARKET: "MARKET",
            OrderType.LIMIT: "LIMIT",
            OrderType.STOP: "SL-M",
            OrderType.STOP_LIMIT: "SL",
        }
        return mapping.get(order_type, "MARKET")
    
    def _map_product(self, time_in_force: TimeInForce) -> str:
        """Map time in force to Kite product type."""
        # For simplicity, default to CNC (delivery) for day orders
        # In production, this would be more sophisticated
        return "CNC"
    
    def get_kite_broker(self) -> KiteBroker:
        """Get the underlying KiteBroker instance."""
        return self.kite_broker
    
    def authenticate(self, request_token: str) -> bool:
        """Authenticate with request token (for live trading)."""
        try:
            self.kite_broker.generate_session(request_token)
            return True
        except Exception as e:
            logger.error(f"Kite authentication failed: {e}")
            return False
    
    def get_login_url(self) -> str:
        """Get Kite login URL for OAuth flow."""
        return self.kite_broker.get_login_url()