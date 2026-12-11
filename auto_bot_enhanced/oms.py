"""
Order Management System (OMS) - Tracks order lifecycle from creation to fill.

The OMS is the system of record for all orders. It manages:
- Order creation, modification, cancellation
- Order state machine (NEW -> SUBMITTED -> PARTIAL_FILL -> FILLED/CANCELLED/REJECTED)
- Position tracking and reconciliation
- Fill processing and P&L calculation
- Audit trail and compliance reporting

Designed to be broker-agnostic with clean interfaces for EMS integration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any
from datetime import datetime
from enum import Enum
import uuid
import threading
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class OrderStatus(Enum):
    NEW = "new"
    SUBMITTED = "submitted"
    PARTIAL_FILL = "partial_fill"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class TimeInForce(Enum):
    DAY = "day"
    GTC = "gtc"  # Good till cancelled
    IOC = "ioc"  # Immediate or cancel
    FOK = "fok"  # Fill or kill


@dataclass(frozen=True)
class Order:
    """Immutable order representation."""
    order_id: str
    client_order_id: str  # User-defined identifier
    ticker: str
    side: OrderSide
    order_type: OrderType
    quantity: int
    price: Optional[float]  # Limit price (None for market)
    stop_price: Optional[float]  # For stop orders
    time_in_force: TimeInForce
    status: OrderStatus
    created_at: datetime
    updated_at: datetime
    filled_quantity: int = 0
    avg_fill_price: float = 0.0
    commission: float = 0.0
    tags: Dict[str, str] = field(default_factory=dict)
    strategy: str = ""
    sector: str = ""
    regime: str = ""
    parent_order_id: Optional[str] = None  # For bracket/OCO orders
    
    @property
    def remaining_quantity(self) -> int:
        return self.quantity - self.filled_quantity
    
    @property
    def is_active(self) -> bool:
        return self.status in (OrderStatus.NEW, OrderStatus.SUBMITTED, OrderStatus.PARTIAL_FILL)
    
    @property
    def is_terminal(self) -> bool:
        return self.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.EXPIRED)
    
    @property
    def is_complete(self) -> bool:
        return self.filled_quantity >= self.quantity


@dataclass(frozen=True)
class Fill:
    """Immutable fill/execution representation."""
    fill_id: str
    order_id: str
    ticker: str
    side: OrderSide
    quantity: int
    price: float
    timestamp: datetime
    commission: float = 0.0
    exchange: str = "NSE"
    trade_id: Optional[str] = None
    liquidity_flag: str = ""  # "maker" or "taker"


@dataclass
class Position:
    """Current position from fills."""
    ticker: str
    quantity: int  # Positive for long, negative for short
    avg_entry_price: float
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    last_update: datetime = field(default_factory=datetime.now)
    sector: str = ""
    
    @property
    def market_value(self) -> float:
        return abs(self.quantity) * self.avg_entry_price
    
    @property
    def side(self) -> str:
        if self.quantity > 0:
            return "LONG"
        elif self.quantity < 0:
            return "SHORT"
        return "FLAT"


class OrderManagementSystem:
    """
    Central order management system.
    
    Thread-safe, event-driven architecture. Provides:
    - Order lifecycle management
    - Fill processing and position updates
    - Real-time position tracking
    - Order history and audit trail
    - Callback hooks for EMS/risk engine integration
    """
    
    def __init__(self):
        self._orders: Dict[str, Order] = {}
        self._fills: Dict[str, Fill] = {}
        self._positions: Dict[str, Position] = {}
        self._order_by_client_id: Dict[str, str] = {}  # client_order_id -> order_id
        self._lock = threading.RLock()
        
        # Event callbacks
        self._on_order_update: List[Callable[[Order], None]] = []
        self._on_fill: List[Callable[[Fill], None]] = []
        self._on_position_update: List[Callable[[Position], None]] = []
    
    # ------------------------------------------------------------------ Callbacks
    def register_order_callback(self, callback: Callable[[Order], None]):
        """Register callback for order status changes."""
        self._on_order_update.append(callback)
    
    def register_fill_callback(self, callback: Callable[[Fill], None]):
        """Register callback for fills."""
        self._on_fill.append(callback)
    
    def register_position_callback(self, callback: Callable[[Position], None]):
        """Register callback for position updates."""
        self._on_position_update.append(callback)
    
    def _emit_order_update(self, order: Order):
        for cb in self._on_order_update:
            try:
                cb(order)
            except Exception as e:
                logger.error(f"Order callback error: {e}")
    
    def _emit_fill(self, fill: Fill):
        for cb in self._on_fill:
            try:
                cb(fill)
            except Exception as e:
                logger.error(f"Fill callback error: {e}")
    
    def _emit_position_update(self, position: Position):
        for cb in self._on_position_update:
            try:
                cb(position)
            except Exception as e:
                logger.error(f"Position callback error: {e}")
    
    # ------------------------------------------------------------------ Order Creation
    def create_order(
        self,
        ticker: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType = OrderType.MARKET,
        price: Optional[float] = None,
        stop_price: Optional[float] = None,
        time_in_force: TimeInForce = TimeInForce.DAY,
        client_order_id: Optional[str] = None,
        strategy: str = "",
        sector: str = "",
        regime: str = "",
        tags: Optional[Dict[str, str]] = None,
        parent_order_id: Optional[str] = None,
    ) -> Order:
        """Create a new order."""
        with self._lock:
            order_id = str(uuid.uuid4())
            cid = client_order_id or f"{ticker}_{side.value}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            if cid in self._order_by_client_id:
                raise ValueError(f"Duplicate client_order_id: {cid}")
            
            now = datetime.now()
            order = Order(
                order_id=order_id,
                client_order_id=cid,
                ticker=ticker,
                side=side,
                order_type=order_type,
                quantity=quantity,
                price=price,
                stop_price=stop_price,
                time_in_force=time_in_force,
                status=OrderStatus.NEW,
                created_at=now,
                updated_at=now,
                strategy=strategy,
                sector=sector,
                regime=regime,
                tags=tags or {},
                parent_order_id=parent_order_id,
            )
            
            self._orders[order_id] = order
            self._order_by_client_id[cid] = order_id
            
            self._emit_order_update(order)
            logger.info(f"OMS: Created order {order_id[:8]} {side.value} {quantity} {ticker} @ {price or 'MKT'}")
            return order
    
    # ------------------------------------------------------------------ Order Lifecycle
    def submit_order(self, order_id: str) -> Order:
        """Mark order as submitted to exchange/EMS."""
        with self._lock:
            order = self._orders.get(order_id)
            if not order:
                raise KeyError(f"Order not found: {order_id}")
            
            if order.status != OrderStatus.NEW:
                raise ValueError(f"Cannot submit order in status {order.status}")
            
            updated = Order(
                **{**order.__dict__, 'status': OrderStatus.SUBMITTED, 'updated_at': datetime.now()}
            )
            self._orders[order_id] = updated
            self._emit_order_update(updated)
            return updated
    
    def cancel_order(self, order_id: str, reason: str = "User cancelled") -> Order:
        """Cancel an active order."""
        with self._lock:
            order = self._orders.get(order_id)
            if not order:
                raise KeyError(f"Order not found: {order_id}")
            
            if not order.is_active:
                raise ValueError(f"Cannot cancel order in status {order.status}")
            
            updated = Order(
                **{**order.__dict__, 'status': OrderStatus.CANCELLED, 'updated_at': datetime.now()}
            )
            self._orders[order_id] = updated
            self._emit_order_update(updated)
            logger.info(f"OMS: Cancelled order {order_id[:8]} - {reason}")
            return updated
    
    def modify_order(
        self,
        order_id: str,
        quantity: Optional[int] = None,
        price: Optional[float] = None,
    ) -> Order:
        """Modify an active order (cancel/replace)."""
        with self._lock:
            order = self._orders.get(order_id)
            if not order:
                raise KeyError(f"Order not found: {order_id}")
            
            if not order.is_active:
                raise ValueError(f"Cannot modify order in status {order.status}")
            
            new_qty = quantity if quantity is not None else order.quantity
            new_price = price if price is not None else order.price
            
            updated = Order(
                **{
                    **order.__dict__,
                    'quantity': new_qty,
                    'price': new_price,
                    'updated_at': datetime.now(),
                }
            )
            self._orders[order_id] = updated
            self._emit_order_update(updated)
            logger.info(f"OMS: Modified order {order_id[:8]} -> qty={new_qty}, price={new_price}")
            return updated
    
    # ------------------------------------------------------------------ Fill Processing
    def process_fill(
        self,
        order_id: str,
        fill_quantity: int,
        fill_price: float,
        timestamp: Optional[datetime] = None,
        commission: float = 0.0,
        exchange: str = "NSE",
        trade_id: Optional[str] = None,
        liquidity_flag: str = "",
    ) -> tuple[Order, Fill]:
        """Process a fill/execution from EMS/broker."""
        with self._lock:
            order = self._orders.get(order_id)
            if not order:
                raise KeyError(f"Order not found: {order_id}")
            
            if not order.is_active:
                raise ValueError(f"Cannot fill order in status {order.status}")
            
            if fill_quantity <= 0:
                raise ValueError("Fill quantity must be positive")
            
            if fill_quantity > order.remaining_quantity:
                raise ValueError(f"Fill quantity {fill_quantity} exceeds remaining {order.remaining_quantity}")
            
            fill_id = str(uuid.uuid4())
            ts = timestamp or datetime.now()
            
            fill = Fill(
                fill_id=fill_id,
                order_id=order_id,
                ticker=order.ticker,
                side=order.side,
                quantity=fill_quantity,
                price=fill_price,
                timestamp=ts,
                commission=commission,
                exchange=exchange,
                trade_id=trade_id,
                liquidity_flag=liquidity_flag,
            )
            self._fills[fill_id] = fill
            
            # Update order
            new_filled = order.filled_quantity + fill_quantity
            new_avg_price = (
                (order.avg_fill_price * order.filled_quantity + fill_price * fill_quantity)
                / new_filled
            )
            
            new_status = (
                OrderStatus.FILLED if new_filled >= order.quantity
                else OrderStatus.PARTIAL_FILL
            )
            
            updated_order = Order(
                **{
                    **order.__dict__,
                    'filled_quantity': new_filled,
                    'avg_fill_price': new_avg_price,
                    'commission': order.commission + commission,
                    'status': new_status,
                    'updated_at': ts,
                }
            )
            self._orders[order_id] = updated_order
            
            # Update position
            self._update_position_from_fill(fill)
            
            self._emit_order_update(updated_order)
            self._emit_fill(fill)
            
            logger.info(f"OMS: Fill {fill_id[:8]} {fill_quantity} {order.ticker} @ {fill_price:.2f} (Order: {order_id[:8]})")
            return updated_order, fill
    
    def _update_position_from_fill(self, fill: Fill):
        """Update position from a fill."""
        ticker = fill.ticker
        side_mult = 1 if fill.side == OrderSide.BUY else -1
        qty_change = side_mult * fill.quantity
        
        if ticker not in self._positions:
            self._positions[ticker] = Position(
                ticker=ticker,
                quantity=qty_change,
                avg_entry_price=fill.price,
                sector="",
            )
        else:
            pos = self._positions[ticker]
            new_qty = pos.quantity + qty_change
            
            if new_qty == 0:
                # Position closed
                del self._positions[ticker]
            elif (pos.quantity > 0 and new_qty > 0) or (pos.quantity < 0 and new_qty < 0):
                # Adding to position - update average
                total_cost = pos.avg_entry_price * abs(pos.quantity) + fill.price * fill.quantity
                new_avg = total_cost / abs(new_qty)
                pos = Position(
                    ticker=ticker,
                    quantity=new_qty,
                    avg_entry_price=new_avg,
                    realized_pnl=pos.realized_pnl,
                    unrealized_pnl=pos.unrealized_pnl,
                    sector=pos.sector,
                )
                self._positions[ticker] = pos
            else:
                # Reducing/flipping position
                closed_qty = min(abs(pos.quantity), fill.quantity)
                # Realized P&L on closed portion
                if pos.quantity > 0:  # Was long
                    realized = (fill.price - pos.avg_entry_price) * closed_qty
                else:  # Was short
                    realized = (pos.avg_entry_price - fill.price) * closed_qty
                
                remaining_qty = new_qty
                if remaining_qty != 0:
                    # Remaining becomes new position at fill price
                    new_avg = fill.price
                else:
                    new_avg = 0
                
                pos = Position(
                    ticker=ticker,
                    quantity=remaining_qty,
                    avg_entry_price=new_avg,
                    realized_pnl=pos.realized_pnl + realized,
                    unrealized_pnl=0,
                    sector=pos.sector,
                )
                if remaining_qty == 0:
                    del self._positions[ticker]
                else:
                    self._positions[ticker] = pos
        
        self._emit_position_update(self._positions.get(ticker) or Position(
            ticker=ticker, quantity=0, avg_entry_price=0, sector=""
        ))
    
    # ------------------------------------------------------------------ Position Management
    def update_position_market_value(self, ticker: str, current_price: float):
        """Update unrealized P&L with current market price."""
        with self._lock:
            if ticker in self._positions:
                pos = self._positions[ticker]
                if pos.quantity > 0:
                    unrealized = (current_price - pos.avg_entry_price) * pos.quantity
                elif pos.quantity < 0:
                    unrealized = (pos.avg_entry_price - current_price) * abs(pos.quantity)
                else:
                    unrealized = 0
                
                updated = Position(
                    **{**pos.__dict__, 'unrealized_pnl': unrealized, 'last_update': datetime.now()}
                )
                self._positions[ticker] = updated
                self._emit_position_update(updated)
    
    def get_position(self, ticker: str) -> Optional[Position]:
        """Get current position for a ticker."""
        with self._lock:
            return self._positions.get(ticker)
    
    def get_all_positions(self) -> Dict[str, Position]:
        """Get all current positions."""
        with self._lock:
            return dict(self._positions)
    
    def get_net_exposure(self) -> float:
        """Get net portfolio exposure (long - short)."""
        with self._lock:
            long_val = sum(p.avg_entry_price * p.quantity for p in self._positions.values() if p.quantity > 0)
            short_val = sum(p.avg_entry_price * abs(p.quantity) for p in self._positions.values() if p.quantity < 0)
            return long_val - short_val
    
    def get_gross_exposure(self) -> float:
        """Get gross portfolio exposure (long + short)."""
        with self._lock:
            return sum(p.avg_entry_price * abs(p.quantity) for p in self._positions.values())
    
    # ------------------------------------------------------------------ Query Methods
    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID."""
        with self._lock:
            return self._orders.get(order_id)
    
    def get_order_by_client_id(self, client_order_id: str) -> Optional[Order]:
        """Get order by client order ID."""
        with self._lock:
            oid = self._order_by_client_id.get(client_order_id)
            return self._orders.get(oid) if oid else None
    
    def get_active_orders(self, ticker: Optional[str] = None) -> List[Order]:
        """Get all active orders, optionally filtered by ticker."""
        with self._lock:
            orders = [o for o in self._orders.values() if o.is_active]
            if ticker:
                orders = [o for o in orders if o.ticker == ticker]
            return orders
    
    def get_order_history(self, limit: int = 100) -> List[Order]:
        """Get recent order history."""
        with self._lock:
            sorted_orders = sorted(self._orders.values(), key=lambda o: o.created_at, reverse=True)
            return sorted_orders[:limit]
    
    def get_fills(self, order_id: Optional[str] = None, ticker: Optional[str] = None) -> List[Fill]:
        """Get fills, optionally filtered."""
        with self._lock:
            fills = list(self._fills.values())
            if order_id:
                fills = [f for f in fills if f.order_id == order_id]
            if ticker:
                fills = [f for f in fills if f.ticker == ticker]
            return sorted(fills, key=lambda f: f.timestamp, reverse=True)
    
    # ------------------------------------------------------------------ Reconciliation
    def reconcile_with_broker(self, broker_positions: Dict[str, Dict], broker_orders: List[Dict]):
        """
        Reconcile OMS state with broker-reported state.
        
        Args:
            broker_positions: {ticker: {quantity, avg_price, ...}}
            broker_orders: List of broker order dicts
        """
        with self._lock:
            # Reconcile positions
            oms_tickers = set(self._positions.keys())
            broker_tickers = set(broker_positions.keys())
            
            for ticker in oms_tickers - broker_tickers:
                logger.warning(f"OMS Reconciliation: Position {ticker} in OMS but not at broker")
            
            for ticker in broker_tickers - oms_tickers:
                logger.warning(f"OMS Reconciliation: Position {ticker} at broker but not in OMS")
                bp = broker_positions[ticker]
                self._positions[ticker] = Position(
                    ticker=ticker,
                    quantity=bp.get('quantity', 0),
                    avg_entry_price=bp.get('avg_price', 0),
                    sector=bp.get('sector', ''),
                )
                self._emit_position_update(self._positions[ticker])
            
            for ticker in oms_tickers & broker_tickers:
                pos = self._positions[ticker]
                bp = broker_positions[ticker]
                if pos.quantity != bp.get('quantity', 0):
                    logger.warning(f"OMS Reconciliation: Quantity mismatch for {ticker}: OMS={pos.quantity}, Broker={bp.get('quantity')}")
                    # Force sync to broker
                    self._positions[ticker] = Position(
                        ticker=ticker,
                        quantity=bp.get('quantity', 0),
                        avg_entry_price=bp.get('avg_price', pos.avg_entry_price),
                        sector=pos.sector,
                    )
                    self._emit_position_update(self._positions[ticker])
    
    # ------------------------------------------------------------------ Metrics
    def get_metrics(self) -> Dict:
        """Get OMS operational metrics."""
        with self._lock:
            total_orders = len(self._orders)
            active_orders = sum(1 for o in self._orders.values() if o.is_active)
            filled_orders = sum(1 for o in self._orders.values() if o.status == OrderStatus.FILLED)
            cancelled_orders = sum(1 for o in self._orders.values() if o.status == OrderStatus.CANCELLED)
            rejected_orders = sum(1 for o in self._orders.values() if o.status == OrderStatus.REJECTED)
            
            return {
                'total_orders': total_orders,
                'active_orders': active_orders,
                'filled_orders': filled_orders,
                'cancelled_orders': cancelled_orders,
                'rejected_orders': rejected_orders,
                'fill_rate': filled_orders / total_orders if total_orders > 0 else 0,
                'open_positions': len(self._positions),
                'net_exposure': self.get_net_exposure(),
                'gross_exposure': self.get_gross_exposure(),
                'total_fills': len(self._fills),
            }