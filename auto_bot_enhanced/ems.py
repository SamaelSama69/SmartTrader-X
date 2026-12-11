"""
Execution Management System (EMS) - Handles order routing and execution.

The EMS is responsible for:
- Smart order routing (SOR) to venues
- Execution algorithms (TWAP, VWAP, POV, Implementation Shortfall)
- Market impact minimization
- Broker API integration
- Fill reporting back to OMS

Designed with pluggable broker adapters and execution algorithms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Protocol, Any
from datetime import datetime, time
from enum import Enum
import logging
import threading
import random
import time as time_module
from abc import ABC, abstractmethod

from auto_bot_enhanced.oms import Order, OrderStatus, OrderSide, OrderType, TimeInForce, Fill

logger = logging.getLogger(__name__)


class Venue(Enum):
    NSE = "NSE"
    BSE = "BSE"


class ExecutionAlgorithm(Enum):
    MARKET = "market"           # Immediate market order
    LIMIT = "limit"             # Passive limit order
    TWAP = "twap"               # Time-weighted average price
    VWAP = "vwap"               # Volume-weighted average price
    POV = "pov"                 # Percentage of volume
    IS = "implementation_shortfall"  # Minimize implementation shortfall
    SNIPER = "sniper"           # Opportunistic limit order


@dataclass(frozen=True)
class ExecutionPlan:
    """Plan for executing an order."""
    algorithm: ExecutionAlgorithm
    slices: List[Dict]  # Each slice: {qty, price_limit, time_window, venue}
    parameters: Dict[str, Any]  # Algorithm-specific params


@dataclass
class BrokerConfig:
    """Broker connection configuration."""
    name: str
    api_key: str
    api_secret: str
    base_url: str
    paper_trading: bool = True
    rate_limit_rps: int = 10
    timeout_seconds: float = 30.0


class BrokerAdapter(Protocol):
    """Protocol for broker adapters."""
    
    def connect(self) -> bool: ...
    def disconnect(self) -> bool: ...
    def place_order(self, order: Order) -> Dict[str, Any]: ...
    def cancel_order(self, order_id: str) -> bool: ...
    def modify_order(self, order_id: str, quantity: int, price: float) -> bool: ...
    def get_order_status(self, order_id: str) -> Dict[str, Any]: ...
    def get_positions(self) -> Dict[str, Dict]: ...
    def get_fills(self, order_id: Optional[str] = None) -> List[Dict]: ...


class BaseBrokerAdapter(ABC):
    """Base class for broker adapters."""
    
    def __init__(self, config: BrokerConfig):
        self.config = config
        self._connected = False
        self._lock = threading.Lock()
    
    @abstractmethod
    def _do_connect(self) -> bool: ...
    
    @abstractmethod
    def _do_disconnect(self) -> bool: ...
    
    @abstractmethod
    def _do_place_order(self, order: Order) -> Dict[str, Any]: ...
    
    @abstractmethod
    def _do_cancel_order(self, order_id: str) -> bool: ...
    
    @abstractmethod
    def _do_modify_order(self, order_id: str, quantity: int, price: float) -> bool: ...
    
    @abstractmethod
    def _do_get_order_status(self, order_id: str) -> Dict[str, Any]: ...
    
    @abstractmethod
    def _do_get_positions(self) -> Dict[str, Dict]: ...
    
    @abstractmethod
    def _do_get_fills(self, order_id: Optional[str] = None) -> List[Dict]: ...
    
    def connect(self) -> bool:
        with self._lock:
            if self._connected:
                return True
            result = self._do_connect()
            self._connected = result
            return result
    
    def disconnect(self) -> bool:
        with self._lock:
            if not self._connected:
                return True
            result = self._do_disconnect()
            self._connected = not result
            return result
    
    def place_order(self, order: Order) -> Dict[str, Any]:
        if not self._connected:
            raise RuntimeError("Broker not connected")
        return self._do_place_order(order)
    
    def cancel_order(self, order_id: str) -> bool:
        if not self._connected:
            raise RuntimeError("Broker not connected")
        return self._do_cancel_order(order_id)
    
    def modify_order(self, order_id: str, quantity: int, price: float) -> bool:
        if not self._connected:
            raise RuntimeError("Broker not connected")
        return self._do_modify_order(order_id, quantity, price)
    
    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        if not self._connected:
            raise RuntimeError("Broker not connected")
        return self._do_get_order_status(order_id)
    
    def get_positions(self) -> Dict[str, Dict]:
        if not self._connected:
            raise RuntimeError("Broker not connected")
        return self._do_get_positions()
    
    def get_fills(self, order_id: Optional[str] = None) -> List[Dict]:
        if not self._connected:
            raise RuntimeError("Broker not connected")
        return self._do_get_fills(order_id)


class PaperBrokerAdapter(BaseBrokerAdapter):
    """Paper trading broker adapter - simulates fills locally."""
    
    def __init__(self, config: BrokerConfig, market_data_provider: Callable):
        super().__init__(config)
        self.market_data = market_data_provider
        self._orders: Dict[str, Order] = {}
        self._fills: List[Fill] = []
        self._fill_id_counter = 0
    
    def _do_connect(self) -> bool:
        logger.info(f"Paper broker connected: {self.config.name}")
        return True
    
    def _do_disconnect(self) -> bool:
        logger.info(f"Paper broker disconnected: {self.config.name}")
        return True
    
    def _do_place_order(self, order: Order) -> Dict[str, Any]:
        # Simulate immediate fill for market orders, queue for limit orders
        if order.order_type == OrderType.MARKET:
            price = self._get_market_price(order.ticker)
            if price:
                self._simulate_fill(order, price)
                return {'status': 'filled', 'order_id': order.order_id}
            else:
                return {'status': 'rejected', 'reason': 'No market data'}
        else:
            # Queue limit order
            self._orders[order.order_id] = order
            return {'status': 'submitted', 'order_id': order.order_id}
    
    def _do_cancel_order(self, order_id: str) -> bool:
        if order_id in self._orders:
            del self._orders[order_id]
            return True
        return False
    
    def _do_modify_order(self, order_id: str, quantity: int, price: float) -> bool:
        if order_id in self._orders:
            order = self._orders[order_id]
            self._orders[order_id] = Order(
                **{**order.__dict__, 'quantity': quantity, 'price': price, 'updated_at': datetime.now()}
            )
            return True
        return False
    
    def _do_get_order_status(self, order_id: str) -> Dict[str, Any]:
        if order_id in self._orders:
            order = self._orders[order_id]
            return {'status': order.status.value, 'filled_qty': order.filled_quantity}
        # Check fills
        for fill in self._fills:
            if fill.order_id == order_id:
                return {'status': 'filled', 'filled_qty': fill.quantity}
        return {'status': 'unknown'}
    
    def _do_get_positions(self) -> Dict[str, Dict]:
        # Aggregate from fills
        positions = {}
        for fill in self._fills:
            ticker = fill.ticker
            side_mult = 1 if fill.side == OrderSide.BUY else -1
            qty = side_mult * fill.quantity
            if ticker not in positions:
                positions[ticker] = {'quantity': qty, 'avg_price': fill.price}
            else:
                pos = positions[ticker]
                new_qty = pos['quantity'] + qty
                if new_qty != 0:
                    pos['avg_price'] = (
                        (pos['avg_price'] * pos['quantity'] + fill.price * qty) / new_qty
                    )
                pos['quantity'] = new_qty
        return positions
    
    def _do_get_fills(self, order_id: Optional[str] = None) -> List[Dict]:
        fills = self._fills
        if order_id:
            fills = [f for f in fills if f.order_id == order_id]
        return [
            {
                'fill_id': f.fill_id,
                'order_id': f.order_id,
                'ticker': f.ticker,
                'side': f.side.value,
                'quantity': f.quantity,
                'price': f.price,
                'timestamp': f.timestamp.isoformat(),
                'commission': f.commission,
            }
            for f in fills
        ]
    
    def _get_market_price(self, ticker: str) -> Optional[float]:
        try:
            data = self.market_data(ticker)
            if data and 'last_price' in data:
                return data['last_price']
        except Exception as e:
            logger.debug(f"Market data error for {ticker}: {e}")
        return None
    
    def _simulate_fill(self, order: Order, price: float):
        """Simulate a fill with slippage."""
        # Add random slippage (0-10 bps)
        slippage_bps = random.uniform(0, 10)
        if order.side == OrderSide.BUY:
            fill_price = price * (1 + slippage_bps / 10000)
        else:
            fill_price = price * (1 - slippage_bps / 10000)
        
        fill_price = round(fill_price, 2)
        
        self._fill_id_counter += 1
        fill = Fill(
            fill_id=f"paper_{self._fill_id_counter}",
            order_id=order.order_id,
            ticker=order.ticker,
            side=order.side,
            quantity=order.quantity,
            price=fill_price,
            timestamp=datetime.now(),
            commission=0.0,
            exchange="NSE",
        )
        self._fills.append(fill)
        
        # Update order
        self._orders[order.order_id] = Order(
            **{
                **order.__dict__,
                'filled_quantity': order.quantity,
                'avg_fill_price': fill_price,
                'status': OrderStatus.FILLED,
                'updated_at': datetime.now(),
            }
        )
    
    def process_limit_orders(self):
        """Check limit orders against market - call periodically."""
        for order_id, order in list(self._orders.items()):
            if order.order_type == OrderType.LIMIT:
                price = self._get_market_price(order.ticker)
                if price:
                    can_fill = False
                    if order.side == OrderSide.BUY and price <= order.price:
                        can_fill = True
                    elif order.side == OrderSide.SELL and price >= order.price:
                        can_fill = True
                    
                    if can_fill:
                        self._simulate_fill(order, order.price)
                        del self._orders[order_id]


class ExecutionAlgorithmBase(ABC):
    """Base class for execution algorithms."""
    
    @abstractmethod
    def create_plan(self, order: Order, market_data: Dict) -> ExecutionPlan:
        """Create execution plan for an order."""
        pass
    
    @abstractmethod
    def execute(self, plan: ExecutionPlan, ems: 'ExecutionManagementSystem') -> List[Fill]:
        """Execute the plan, return fills."""
        pass


class MarketAlgorithm(ExecutionAlgorithmBase):
    """Immediate market order execution."""
    
    def create_plan(self, order: Order, market_data: Dict) -> ExecutionPlan:
        return ExecutionPlan(
            algorithm=ExecutionAlgorithm.MARKET,
            slices=[{
                'qty': order.remaining_quantity,
                'price_limit': None,
                'time_window': None,
                'venue': Venue.NSE,
            }],
            parameters={},
        )
    
    def execute(self, plan: ExecutionPlan, ems: 'ExecutionManagementSystem') -> List[Fill]:
        # Delegate to broker
        return []


class LimitAlgorithm(ExecutionAlgorithmBase):
    """Passive limit order execution."""
    
    def create_plan(self, order: Order, market_data: Dict) -> ExecutionPlan:
        return ExecutionPlan(
            algorithm=ExecutionAlgorithm.LIMIT,
            slices=[{
                'qty': order.remaining_quantity,
                'price_limit': order.price,
                'time_window': None,
                'venue': Venue.NSE,
            }],
            parameters={'post_only': True},
        )
    
    def execute(self, plan: ExecutionPlan, ems: 'ExecutionManagementSystem') -> List[Fill]:
        return []


class TWAPAlgorithm(ExecutionAlgorithmBase):
    """Time-Weighted Average Price execution."""
    
    def __init__(self, duration_minutes: int = 60, slice_interval_minutes: int = 5):
        self.duration_minutes = duration_minutes
        self.slice_interval = slice_interval_minutes
    
    def create_plan(self, order: Order, market_data: Dict) -> ExecutionPlan:
        num_slices = max(1, self.duration_minutes // self.slice_interval)
        slice_qty = order.remaining_quantity // num_slices
        remainder = order.remaining_quantity % num_slices
        
        slices = []
        for i in range(num_slices):
            qty = slice_qty + (1 if i < remainder else 0)
            slices.append({
                'qty': qty,
                'price_limit': None,  # Market orders for each slice
                'time_window': {
                    'start': i * self.slice_interval,
                    'end': (i + 1) * self.slice_interval,
                },
                'venue': Venue.NSE,
            })
        
        return ExecutionPlan(
            algorithm=ExecutionAlgorithm.TWAP,
            slices=slices,
            parameters={
                'duration_minutes': self.duration_minutes,
                'slice_interval_minutes': self.slice_interval,
            },
        )
    
    def execute(self, plan: ExecutionPlan, ems: 'ExecutionManagementSystem') -> List[Fill]:
        # In production, this would schedule slices over time
        # For now, return empty - actual execution handled by EMS scheduler
        return []


class VWAPAlgorithm(ExecutionAlgorithmBase):
    """Volume-Weighted Average Price execution."""
    
    def __init__(self, participation_rate: float = 0.1):
        self.participation_rate = participation_rate  # Max % of volume
    
    def create_plan(self, order: Order, market_data: Dict) -> ExecutionPlan:
        # Estimate volume profile for the day
        avg_volume = market_data.get('avg_daily_volume', 1_000_000)
        target_volume = avg_volume * self.participation_rate
        
        # Simple: slice into 12 intervals (30 min each)
        num_slices = 12
        slice_qty = min(order.remaining_quantity // num_slices, int(target_volume / num_slices))
        
        slices = []
        for i in range(num_slices):
            if order.remaining_quantity - sum(s['qty'] for s in slices) <= slice_qty:
                break
            slices.append({
                'qty': slice_qty,
                'price_limit': None,
                'time_window': {
                    'start': i * 30,
                    'end': (i + 1) * 30,
                },
                'venue': Venue.NSE,
            })
        
        # Add remainder
        remaining = order.remaining_quantity - sum(s['qty'] for s in slices)
        if remaining > 0:
            slices.append({
                'qty': remaining,
                'price_limit': None,
                'time_window': {'start': len(slices) * 30, 'end': (len(slices) + 1) * 30},
                'venue': Venue.NSE,
            })
        
        return ExecutionPlan(
            algorithm=ExecutionAlgorithm.VWAP,
            slices=slices,
            parameters={'participation_rate': self.participation_rate},
        )
    
    def execute(self, plan: ExecutionPlan, ems: 'ExecutionManagementSystem') -> List[Fill]:
        return []


class SniperAlgorithm(ExecutionAlgorithmBase):
    """Opportunistic limit order - places limit orders at favorable prices."""
    
    def __init__(self, max_spread_bps: float = 10, patience_seconds: int = 30):
        self.max_spread_bps = max_spread_bps
        self.patience_seconds = patience_seconds
    
    def create_plan(self, order: Order, market_data: Dict) -> ExecutionPlan:
        bid = market_data.get('bid', 0)
        ask = market_data.get('ask', 0)
        mid = (bid + ask) / 2 if bid and ask else market_data.get('last', 0)
        
        if order.side == OrderSide.BUY:
            # Place limit at bid or slightly below
            limit_price = round(bid * (1 - self.max_spread_bps / 10000), 2) if bid else round(mid * 0.999, 2)
        else:
            # Place limit at ask or slightly above
            limit_price = round(ask * (1 + self.max_spread_bps / 10000), 2) if ask else round(mid * 1.001, 2)
        
        return ExecutionPlan(
            algorithm=ExecutionAlgorithm.SNIPER,
            slices=[{
                'qty': order.remaining_quantity,
                'price_limit': limit_price,
                'time_window': {'start': 0, 'end': self.patience_seconds / 60},
                'venue': Venue.NSE,
            }],
            parameters={
                'max_spread_bps': self.max_spread_bps,
                'patience_seconds': self.patience_seconds,
                'limit_price': limit_price,
            },
        )
    
    def execute(self, plan: ExecutionPlan, ems: 'ExecutionManagementSystem') -> List[Fill]:
        return []


class ExecutionManagementSystem:
    """
    Execution Management System - routes orders to brokers and executes algorithms.
    
    Features:
    - Multi-broker support with failover
    - Pluggable execution algorithms
    - Smart order routing (SOR)
    - Real-time fill callbacks to OMS
    - Execution quality monitoring
    """
    
    def __init__(self):
        self._brokers: Dict[str, BaseBrokerAdapter] = {}
        self._active_broker: Optional[str] = None
        self._algorithms: Dict[ExecutionAlgorithm, ExecutionAlgorithmBase] = {
            ExecutionAlgorithm.MARKET: MarketAlgorithm(),
            ExecutionAlgorithm.LIMIT: LimitAlgorithm(),
            ExecutionAlgorithm.TWAP: TWAPAlgorithm(),
            ExecutionAlgorithm.VWAP: VWAPAlgorithm(),
            ExecutionAlgorithm.SNIPER: SniperAlgorithm(),
        }
        self._oms = None  # Will be set by OMS
        self._market_data_provider: Optional[Callable] = None
        self._lock = threading.Lock()
        self._running = False
        self._scheduler_thread: Optional[threading.Thread] = None
    
    def set_oms(self, oms):
        """Set reference to OMS for callbacks."""
        self._oms = oms
    
    def set_market_data_provider(self, provider: Callable):
        """Set market data provider function(ticker) -> dict."""
        self._market_data_provider = provider
    
    def add_broker(self, name: str, adapter: BaseBrokerAdapter, make_active: bool = False):
        """Add a broker adapter."""
        with self._lock:
            self._brokers[name] = adapter
            if make_active or self._active_broker is None:
                self._active_broker = name
                adapter.connect()
    
    def remove_broker(self, name: str):
        """Remove a broker adapter."""
        with self._lock:
            if name in self._brokers:
                self._brokers[name].disconnect()
                del self._brokers[name]
                if self._active_broker == name:
                    self._active_broker = next(iter(self._brokers.keys()), None)
    
    def set_active_broker(self, name: str):
        """Switch active broker."""
        with self._lock:
            if name in self._brokers:
                if self._active_broker:
                    self._brokers[self._active_broker].disconnect()
                self._active_broker = name
                self._brokers[name].connect()
    
    def register_algorithm(self, algorithm: ExecutionAlgorithm, impl: ExecutionAlgorithmBase):
        """Register custom execution algorithm."""
        self._algorithms[algorithm] = impl
    
    def get_market_data(self, ticker: str) -> Dict:
        """Get market data for a ticker."""
        if self._market_data_provider:
            try:
                return self._market_data_provider(ticker) or {}
            except Exception as e:
                logger.error(f"Market data error for {ticker}: {e}")
        return {}
    
    def submit_order(self, order: Order, algorithm: ExecutionAlgorithm = ExecutionAlgorithm.MARKET) -> bool:
        """Submit order for execution using specified algorithm."""
        with self._lock:
            if not self._active_broker:
                logger.error("EMS: No active broker")
                return False
            
            broker = self._brokers[self._active_broker]
            market_data = self.get_market_data(order.ticker)
            
            # Create execution plan
            algo = self._algorithms.get(algorithm)
            if not algo:
                logger.error(f"EMS: Unknown algorithm {algorithm}")
                return False
            
            plan = algo.create_plan(order, market_data)
            
            # For now, simple routing - in production would use SOR
            # Submit to broker
            if algorithm in (ExecutionAlgorithm.MARKET, ExecutionAlgorithm.LIMIT):
                result = broker.place_order(order)
                if result.get('status') in ('filled', 'submitted'):
                    # Update order status in OMS
                    if self._oms:
                        self._oms.submit_order(order.order_id)
                    return True
            
            return False
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""
        with self._lock:
            if not self._active_broker:
                return False
            return self._brokers[self._active_broker].cancel_order(order_id)
    
    def modify_order(self, order_id: str, quantity: int, price: float) -> bool:
        """Modify an order."""
        with self._lock:
            if not self._active_broker:
                return False
            return self._brokers[self._active_broker].modify_order(order_id, quantity, price)
    
    def reconcile(self):
        """Reconcile with broker state."""
        with self._lock:
            if not self._active_broker or not self._oms:
                return
            
            broker = self._brokers[self._active_broker]
            try:
                positions = broker.get_positions()
                # Get broker orders (would need broker-specific implementation)
                broker_orders = []
                self._oms.reconcile_with_broker(positions, broker_orders)
            except Exception as e:
                logger.error(f"EMS Reconciliation error: {e}")
    
    def start_scheduler(self, interval_seconds: int = 30):
        """Start background scheduler for algo execution and reconciliation."""
        if self._running:
            return
        
        self._running = True
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop, args=(interval_seconds,), daemon=True)
        self._scheduler_thread.start()
        logger.info("EMS Scheduler started")
    
    def stop_scheduler(self):
        """Stop background scheduler."""
        self._running = False
        if self._scheduler_thread:
            self._scheduler_thread.join(timeout=5)
        logger.info("EMS Scheduler stopped")
    
    def _scheduler_loop(self, interval: int):
        while self._running:
            try:
                # Process paper broker limit orders
                if self._active_broker and isinstance(self._brokers.get(self._active_broker), PaperBrokerAdapter):
                    self._brokers[self._active_broker].process_limit_orders()
                
                # Reconcile periodically
                self.reconcile()
                
            except Exception as e:
                logger.error(f"EMS Scheduler error: {e}")
            
            time_module.sleep(interval)
    
    def get_status(self) -> Dict:
        """Get EMS status."""
        with self._lock:
            return {
                'active_broker': self._active_broker,
                'brokers': list(self._brokers.keys()),
                'algorithms': [a.value for a in self._algorithms.keys()],
                'running': self._running,
            }