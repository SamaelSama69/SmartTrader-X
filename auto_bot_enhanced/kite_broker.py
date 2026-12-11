"""
Kite Connect (Zerodha) Broker Integration with OAuth2

Provides live market data access and order execution via Kite Connect API.
Supports both paper trading and live trading modes with OAuth2 authentication.
"""

from __future__ import annotations

import os
import logging
import json
import webbrowser
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import threading
import time

try:
    from kiteconnect import KiteConnect
except ImportError:
    KiteConnect = None

logger = logging.getLogger(__name__)


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    SL = "SL"
    SL_M = "SL-M"


class ProductType(Enum):
    CNC = "CNC"  # Cash and Carry (Delivery)
    MIS = "MIS"  # Margin Intraday Square-off
    NRML = "NRML"  # Normal (F&O overnight)
    CO = "CO"  # Cover Order
    BO = "BO"  # Bracket Order


class TransactionType(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(Enum):
    COMPLETE = "COMPLETE"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"
    OPEN = "OPEN"
    PENDING = "PENDING"
    VALIDATION_PENDING = "VALIDATION_PENDING"


class Exchange(Enum):
    NSE = "NSE"
    BSE = "BSE"
    NFO = "NFO"
    CDS = "CDS"
    BFO = "BFO"
    MCX = "MCX"


class Variety(Enum):
    REGULAR = "regular"
    CO = "co"
    BO = "bo"
    AMO = "amo"


@dataclass(frozen=True)
class KiteCredentials:
    """Kite Connect API credentials."""
    api_key: str
    api_secret: str
    access_token: Optional[str] = None
    user_id: Optional[str] = None
    public_token: Optional[str] = None


@dataclass(frozen=True)
class Instrument:
    """Instrument/token representation."""
    instrument_token: int
    exchange_token: int
    tradingsymbol: str
    name: str
    last_price: float
    expiry: Optional[str]
    strike: float
    tick_size: float
    lot_size: int
    instrument_type: str
    segment: str
    exchange: str


@dataclass(frozen=True)
class Quote:
    """Market quote data."""
    instrument_token: int
    last_price: float
    last_quantity: int
    average_price: float
    volume: int
    buy_quantity: int
    sell_quantity: int
    ohlc: Dict[str, float]
    change: float
    last_trade_time: Optional[datetime]
    oi: int
    oi_day_high: int
    oi_day_low: int
    timestamp: datetime


@dataclass
class Order:
    """Order representation."""
    order_id: str
    parent_order_id: Optional[str]
    exchange_order_id: Optional[str]
    tradingsymbol: str
    exchange: str
    transaction_type: str
    order_type: str
    product: str
    variety: str
    quantity: int
    price: float
    trigger_price: float
    average_price: float
    filled_quantity: int
    pending_quantity: int
    status: str
    status_message: str
    status_message_raw: str
    order_timestamp: Optional[datetime]
    exchange_timestamp: Optional[datetime]
    tags: Dict[str, str]

    @property
    def remaining_quantity(self) -> int:
        """Alias for pending_quantity for compatibility."""
        return self.pending_quantity

    @property
    def is_complete(self) -> bool:
        """Check if order is completely filled."""
        return self.status == OrderStatus.COMPLETE.value and self.filled_quantity == self.quantity

    @property
    def is_terminal(self) -> bool:
        """Check if order is in a terminal state."""
        return self.status in (OrderStatus.COMPLETE.value, OrderStatus.REJECTED.value, OrderStatus.CANCELLED.value)


class KiteBroker:
    """
    Kite Connect (Zerodha) Broker Integration.
    
    Features:
    - OAuth2 authentication flow
    - Live market data (quotes, OHLC, historical)
    - Order management (place, modify, cancel)
    - Position and holding tracking
    - Paper trading mode with simulated fills
    - Token management and auto-refresh
    
    Usage:
        broker = KiteBroker(
            api_key="your_api_key",
            api_secret="your_api_secret",
            paper_trading=True  # Set False for live
        )
        
        # For live trading, authenticate first
        if not broker.is_authenticated():
            auth_url = broker.get_login_url()
            # Open auth_url in browser, get request_token from redirect
            broker.generate_session(request_token)
        
        # Get live quotes
        quotes = broker.get_quotes(["RELIANCE", "TCS"])
        
        # Place order (paper or live)
        order = broker.place_order(
            tradingsymbol="RELIANCE",
            exchange="NSE",
            transaction_type="BUY",
            quantity=10,
            order_type="MARKET",
            product="CNC"
        )
    """
    
    # OAuth2 endpoints
    LOGIN_URL = "https://kite.zerodha.com/connect/login"
    TOKEN_URL = "https://api.kite.trade/session/token"
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        access_token: Optional[str] = None,
        paper_trading: bool = True,
        token_cache_path: Optional[str] = None,
    ):
        """
        Initialize Kite Broker.
        
        Args:
            api_key: Kite Connect API key (from env if not provided)
            api_secret: Kite Connect API secret (from env if not provided)
            access_token: Existing access token (from env if not provided)
            paper_trading: If True, simulate orders without real execution
            token_cache_path: Path to cache access tokens
        """
        self.api_key = api_key or os.getenv("ZERODHA_API_KEY", "")
        self.api_secret = api_secret or os.getenv("ZERODHA_API_SECRET", "")
        self.access_token = access_token or os.getenv("ZERODHA_ACCESS_TOKEN", "")
        self.paper_trading = paper_trading
        
        self._kite: Optional[KiteConnect] = None
        self._credentials: Optional[KiteCredentials] = None
        self._instruments_cache: Dict[str, Instrument] = {}
        self._instruments_cache_time: Optional[datetime] = None
        self._lock = threading.RLock()
        
        # Token cache
        self.token_cache_path = Path(token_cache_path or "data/kite_tokens.json")
        self.token_cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Rate limiting
        self._last_request_time = 0
        self._min_request_interval = 0.1  # 10 requests/second max
        
        # Paper trading state
        self._paper_orders: Dict[str, Order] = {}
        self._paper_positions: Dict[str, Dict] = {}
        self._paper_order_counter = 0
        
        # Initialize KiteConnect if available
        if KiteConnect and self.api_key:
            self._kite = KiteConnect(api_key=self.api_key)
            if self.access_token:
                self._kite.set_access_token(self.access_token)
                self._credentials = KiteCredentials(
                    api_key=self.api_key,
                    api_secret=self.api_secret,
                    access_token=self.access_token,
                )
        
        logger.info(f"KiteBroker initialized (paper_trading={paper_trading})")

    # ------------------------------------------------------------------ Authentication
    def get_login_url(self) -> str:
        """Get the Kite Connect login URL for OAuth2 flow."""
        if not self._kite:
            raise RuntimeError("KiteConnect not initialized. Check API key.")
        return self._kite.login_url()

    def generate_session(self, request_token: str) -> Dict:
        """
        Generate access token from request_token (obtained after login redirect).
        
        Args:
            request_token: The request_token from the redirect URL
            
        Returns:
            Session data including access_token
        """
        if not self._kite:
            raise RuntimeError("KiteConnect not initialized")
        
        try:
            data = self._kite.generate_session(request_token, api_secret=self.api_secret)
            
            self.access_token = data["access_token"]
            self._kite.set_access_token(self.access_token)
            
            self._credentials = KiteCredentials(
                api_key=self.api_key,
                api_secret=self.api_secret,
                access_token=self.access_token,
                user_id=data.get("user_id"),
                public_token=data.get("public_token"),
            )
            
            self._save_token_cache()
            logger.info(f"Kite session generated for user: {data.get('user_id')}")
            return data
            
        except Exception as e:
            logger.error(f"Session generation failed: {e}")
            raise

    def invalidate_access_token(self) -> bool:
        """Invalidate current access token (logout)."""
        if not self._kite or not self.access_token:
            return False
        
        try:
            self._kite.invalidate_access_token()
            self.access_token = ""
            self._credentials = None
            self._clear_token_cache()
            logger.info("Access token invalidated")
            return True
        except Exception as e:
            logger.error(f"Token invalidation failed: {e}")
            return False

    def is_authenticated(self) -> bool:
        """Check if broker has valid authentication."""
        return bool(self.access_token and self._kite)

    def get_profile(self) -> Optional[Dict]:
        """Get user profile info."""
        if not self.is_authenticated():
            return None
        try:
            return self._kite.profile()
        except Exception as e:
            logger.error(f"Profile fetch failed: {e}")
            return None

    def get_margins(self, segment: str = "equity") -> Optional[Dict]:
        """Get available margins."""
        if not self.is_authenticated():
            return None
        try:
            return self._kite.margins(segment)
        except Exception as e:
            logger.error(f"Margins fetch failed: {e}")
            return None

    # ------------------------------------------------------------------ Token Cache
    def _save_token_cache(self):
        """Save access token to cache file."""
        try:
            if self._credentials:
                cache = {
                    "access_token": self._credentials.access_token,
                    "user_id": self._credentials.user_id,
                    "public_token": self._credentials.public_token,
                    "saved_at": datetime.now().isoformat(),
                }
                with open(self.token_cache_path, 'w') as f:
                    json.dump(cache, f, indent=2)
        except Exception as e:
            logger.error(f"Token cache save failed: {e}")

    def _load_token_cache(self) -> bool:
        """Load access token from cache file."""
        try:
            if self.token_cache_path.exists():
                with open(self.token_cache_path, 'r') as f:
                    cache = json.load(f)
                
                self.access_token = cache.get("access_token", "")
                if self.access_token and self._kite:
                    self._kite.set_access_token(self.access_token)
                    self._credentials = KiteCredentials(
                        api_key=self.api_key,
                        api_secret=self.api_secret,
                        access_token=self.access_token,
                        user_id=cache.get("user_id"),
                        public_token=cache.get("public_token"),
                    )
                    logger.info("Loaded access token from cache")
                    return True
        except Exception as e:
            logger.error(f"Token cache load failed: {e}")
        return False

    def _clear_token_cache(self):
        """Clear token cache file."""
        try:
            if self.token_cache_path.exists():
                self.token_cache_path.unlink()
        except Exception:
            pass

    # ------------------------------------------------------------------ Rate Limiting
    def _rate_limit(self):
        """Enforce minimum request interval."""
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._min_request_interval:
            time.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time.time()

    # ------------------------------------------------------------------ Instruments
    def _fetch_instruments(self, exchange: Optional[str] = None) -> List[Instrument]:
        """Fetch and cache instrument list from Kite."""
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        # Check cache (valid for 24 hours)
        if (self._instruments_cache and self._instruments_cache_time and
            datetime.now() - self._instruments_cache_time < timedelta(hours=24)):
            instruments = list(self._instruments_cache.values())
            if exchange:
                instruments = [i for i in instruments if i.exchange == exchange]
            return instruments
        
        with self._lock:
            self._rate_limit()
            try:
                raw_instruments = self._kite.instruments(exchange)
                self._instruments_cache = {}
                for inst in raw_instruments:
                    instrument = Instrument(
                        instrument_token=inst["instrument_token"],
                        exchange_token=inst["exchange_token"],
                        tradingsymbol=inst["tradingsymbol"],
                        name=inst["name"],
                        last_price=inst.get("last_price", 0.0),
                        expiry=inst.get("expiry"),
                        strike=inst.get("strike", 0.0),
                        tick_size=inst.get("tick_size", 0.0),
                        lot_size=inst.get("lot_size", 1),
                        instrument_type=inst.get("instrument_type", ""),
                        segment=inst.get("segment", ""),
                        exchange=inst.get("exchange", ""),
                    )
                    key = f"{instrument.exchange}:{instrument.tradingsymbol}"
                    self._instruments_cache[key] = instrument
                
                self._instruments_cache_time = datetime.now()
                logger.info(f"Cached {len(self._instruments_cache)} instruments")
                
            except Exception as e:
                logger.error(f"Instruments fetch failed: {e}")
                raise
        
        instruments = list(self._instruments_cache.values())
        if exchange:
            instruments = [i for i in instruments if i.exchange == exchange]
        return instruments

    def get_instrument_token(self, tradingsymbol: str, exchange: str = "NSE") -> Optional[int]:
        """Get instrument token for a tradingsymbol."""
        instruments = self._fetch_instruments(exchange)
        key = f"{exchange}:{tradingsymbol}"
        inst = self._instruments_cache.get(key)
        return inst.instrument_token if inst else None

    def search_instruments(self, query: str, exchange: Optional[str] = None) -> List[Instrument]:
        """Search instruments by tradingsymbol or name."""
        query = query.upper()
        instruments = self._fetch_instruments(exchange)
        results = []
        for inst in instruments:
            if query in inst.tradingsymbol.upper() or query in inst.name.upper():
                results.append(inst)
        return results

    # ------------------------------------------------------------------ Market Data
    def get_quotes(self, instruments: List[str], exchange: str = "NSE") -> Dict[str, Quote]:
        """
        Get live quotes for multiple instruments.
        
        Args:
            instruments: List of tradingsymbols (e.g., ["RELIANCE", "TCS"])
            exchange: Exchange (default NSE)
            
        Returns:
            Dict mapping tradingsymbol to Quote
        """
        # In paper trading mode, return simulated quotes
        if self.paper_trading:
            quotes = {}
            for sym in instruments:
                quotes[sym] = Quote(
                    instrument_token=0,
                    last_price=1000.0,  # Default simulated price
                    last_quantity=0,
                    average_price=1000.0,
                    volume=0,
                    buy_quantity=0,
                    sell_quantity=0,
                    ohlc={'open': 1000.0, 'high': 1010.0, 'low': 990.0, 'close': 1000.0},
                    change=0.0,
                    last_trade_time=datetime.now(),
                    oi=0,
                    oi_day_high=0,
                    oi_day_low=0,
                    timestamp=datetime.now(),
                )
            return quotes
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        # Format instrument keys
        instrument_keys = [f"{exchange}:{sym}" for sym in instruments]
        
        with self._lock:
            self._rate_limit()
            try:
                raw_quotes = self._kite.quote(instrument_keys)
            except Exception as e:
                logger.error(f"Quote fetch failed: {e}")
                return {}
        
        quotes = {}
        for key, data in raw_quotes.items():
            symbol = key.split(":")[-1]
            quotes[symbol] = Quote(
                instrument_token=data["instrument_token"],
                last_price=data["last_price"],
                last_quantity=data["last_quantity"],
                average_price=data["average_price"],
                volume=data["volume"],
                buy_quantity=data["buy_quantity"],
                sell_quantity=data["sell_quantity"],
                ohlc=data["ohlc"],
                change=data["change"],
                last_trade_time=data.get("last_trade_time"),
                oi=data.get("oi", 0),
                oi_day_high=data.get("oi_day_high", 0),
                oi_day_low=data.get("oi_day_low", 0),
                timestamp=datetime.now(),
            )
        return quotes

    def get_ltp(self, instruments: List[str], exchange: str = "NSE") -> Dict[str, float]:
        """Get last traded price for instruments."""
        # In paper trading mode, return simulated prices
        if self.paper_trading:
            return {sym: 1000.0 for sym in instruments}
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        instrument_keys = [f"{exchange}:{sym}" for sym in instruments]
        
        with self._lock:
            self._rate_limit()
            try:
                raw_ltp = self._kite.ltp(instrument_keys)
            except Exception as e:
                logger.error(f"LTP fetch failed: {e}")
                return {}
        
        return {key.split(":")[-1]: data["last_price"] for key, data in raw_ltp.items()}

    def get_ohlc(self, instruments: List[str], exchange: str = "NSE") -> Dict[str, Dict]:
        """Get OHLC data for instruments."""
        # In paper trading mode, return simulated OHLC
        if self.paper_trading:
            return {
                sym: {'open': 1000.0, 'high': 1010.0, 'low': 990.0, 'close': 1000.0}
                for sym in instruments
            }
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        instrument_keys = [f"{exchange}:{sym}" for sym in instruments]
        
        with self._lock:
            self._rate_limit()
            try:
                raw_ohlc = self._kite.ohlc(instrument_keys)
            except Exception as e:
                logger.error(f"OHLC fetch failed: {e}")
                return {}
        
        return {key.split(":")[-1]: data["ohlc"] for key, data in raw_ohlc.items()}

    def get_historical_data(
        self,
        tradingsymbol: str,
        exchange: str = "NSE",
        interval: str = "day",
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        continuous: bool = False,
        oi: bool = False,
    ) -> List[Dict]:
        """
        Get historical candle data.
        
        Args:
            tradingsymbol: Instrument symbol
            exchange: Exchange
            interval: "minute", "3minute", "5minute", "15minute", "30minute", 
                     "60minute", "day"
            from_date: Start date (default: 30 days ago)
            to_date: End date (default: now)
            continuous: Continuous data for futures
            oi: Include open interest
            
        Returns:
            List of candles with date, open, high, low, close, volume
        """
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        instrument_token = self.get_instrument_token(tradingsymbol, exchange)
        if not instrument_token:
            logger.error(f"Instrument not found: {tradingsymbol}")
            return []
        
        if from_date is None:
            from_date = datetime.now() - timedelta(days=30)
        if to_date is None:
            to_date = datetime.now()
        
        with self._lock:
            self._rate_limit()
            try:
                candles = self._kite.historical_data(
                    instrument_token=instrument_token,
                    from_date=from_date,
                    to_date=to_date,
                    interval=interval,
                    continuous=continuous,
                    oi=oi,
                )
            except Exception as e:
                logger.error(f"Historical data fetch failed: {e}")
                return []
        
        return candles

    # ------------------------------------------------------------------ Order Management
    def place_order(
        self,
        tradingsymbol: str,
        exchange: str = "NSE",
        transaction_type: str = "BUY",
        quantity: int = 1,
        order_type: str = "MARKET",
        product: str = "CNC",
        variety: str = "regular",
        price: float = 0.0,
        trigger_price: float = 0.0,
        validity: str = "DAY",
        disclosed_quantity: int = 0,
        tag: Optional[str] = None,
    ) -> Order:
        """
        Place an order (paper or live).
        
        Args:
            tradingsymbol: Instrument symbol
            exchange: Exchange
            transaction_type: "BUY" or "SELL"
            quantity: Number of shares
            order_type: "MARKET", "LIMIT", "SL", "SL-M"
            product: "CNC", "MIS", "NRML", "CO", "BO"
            variety: "regular", "co", "bo", "amo"
            price: Limit price (required for LIMIT, SL)
            trigger_price: Trigger price (required for SL, SL-M)
            validity: "DAY", "IOC"
            disclosed_quantity: Disclosed quantity
            tag: Custom tag for order identification
            
        Returns:
            Order object with order_id and status
        """
        if self.paper_trading:
            return self._place_paper_order(
                tradingsymbol=tradingsymbol,
                exchange=exchange,
                transaction_type=transaction_type,
                quantity=quantity,
                order_type=order_type,
                product=product,
                variety=variety,
                price=price,
                trigger_price=trigger_price,
                tag=tag,
            )
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated for live trading")
        
        with self._lock:
            self._rate_limit()
            try:
                order_id = self._kite.place_order(
                    variety=variety,
                    exchange=exchange,
                    tradingsymbol=tradingsymbol,
                    transaction_type=transaction_type,
                    quantity=quantity,
                    product=product,
                    order_type=order_type,
                    price=price,
                    trigger_price=trigger_price,
                    validity=validity,
                    disclosed_quantity=disclosed_quantity,
                    tag=tag,
                )
            except Exception as e:
                logger.error(f"Order placement failed: {e}")
                raise
        
        # Fetch order details
        return self.get_order_history(order_id=order_id)[0]

    def _place_paper_order(
        self,
        tradingsymbol: str,
        exchange: str,
        transaction_type: str,
        quantity: int,
        order_type: str,
        product: str,
        variety: str,
        price: float,
        trigger_price: float,
        tag: Optional[str],
    ) -> Order:
        """Simulate order placement in paper trading mode."""
        self._paper_order_counter += 1
        order_id = f"PAPER_{self._paper_order_counter}_{int(time.time() * 1000)}"
        
        # Get current market price for market orders
        if order_type == "MARKET":
            quotes = self.get_quotes([tradingsymbol], exchange)
            fill_price = quotes.get(tradingsymbol, Quote(0,0,0,0,0,0,0,{},0,None,0,0,0,datetime.now())).last_price
            if fill_price == 0:
                fill_price = price if price > 0 else 100.0
        else:
            fill_price = price
        
        order = Order(
            order_id=order_id,
            parent_order_id=None,
            exchange_order_id=None,
            tradingsymbol=tradingsymbol,
            exchange=exchange,
            transaction_type=transaction_type,
            order_type=order_type,
            product=product,
            variety=variety,
            quantity=quantity,
            price=price,
            trigger_price=trigger_price,
            average_price=fill_price,
            filled_quantity=quantity,
            pending_quantity=0,
            status=OrderStatus.COMPLETE.value,
            status_message="Paper trade simulated",
            status_message_raw="",
            order_timestamp=datetime.now(),
            exchange_timestamp=datetime.now(),
            tags={"tag": tag} if tag else {},
        )
        
        self._paper_orders[order_id] = order
        
        # Update paper positions
        self._update_paper_position(tradingsymbol, transaction_type, quantity, fill_price)
        
        logger.info(f"Paper order placed: {order_id} {transaction_type} {quantity} {tradingsymbol} @ {fill_price}")
        return order

    def modify_order(
        self,
        order_id: str,
        quantity: Optional[int] = None,
        price: Optional[float] = None,
        trigger_price: Optional[float] = None,
        order_type: Optional[str] = None,
        validity: Optional[str] = None,
    ) -> Order:
        """Modify an existing order."""
        if self.paper_trading:
            if order_id not in self._paper_orders:
                raise ValueError(f"Order not found: {order_id}")
            order = self._paper_orders[order_id]
            # In paper trading, just update locally
            updated = Order(
                **{
                    **order.__dict__,
                    "quantity": quantity if quantity is not None else order.quantity,
                    "price": price if price is not None else order.price,
                    "trigger_price": trigger_price if trigger_price is not None else order.trigger_price,
                    "order_type": order_type if order_type is not None else order.order_type,
                }
            )
            self._paper_orders[order_id] = updated
            return updated
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        with self._lock:
            self._rate_limit()
            params = {}
            if quantity is not None: params["quantity"] = quantity
            if price is not None: params["price"] = price
            if trigger_price is not None: params["trigger_price"] = trigger_price
            if order_type is not None: params["order_type"] = order_type
            if validity is not None: params["validity"] = validity
            
            self._kite.modify_order(order_id=order_id, **params)
        
        return self.get_order_history(order_id=order_id)[0]

    def cancel_order(self, order_id: str, variety: str = "regular") -> bool:
        """Cancel an order."""
        if self.paper_trading:
            if order_id in self._paper_orders:
                self._paper_orders[order_id] = Order(
                    **{**self._paper_orders[order_id].__dict__, "status": OrderStatus.CANCELLED.value}
                )
                return True
            return False
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        with self._lock:
            self._rate_limit()
            try:
                self._kite.cancel_order(order_id=order_id, variety=variety)
                return True
            except Exception as e:
                logger.error(f"Order cancellation failed: {e}")
                return False

    def get_order_history(self, order_id: Optional[str] = None) -> List[Order]:
        """Get order history."""
        if self.paper_trading:
            if order_id:
                return [self._paper_orders[order_id]] if order_id in self._paper_orders else []
            return list(self._paper_orders.values())
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        with self._lock:
            self._rate_limit()
            try:
                raw_orders = self._kite.orders()
            except Exception as e:
                logger.error(f"Order history fetch failed: {e}")
                return []
        
        orders = []
        for o in raw_orders:
            if order_id and o["order_id"] != order_id:
                continue
            orders.append(Order(
                order_id=o["order_id"],
                parent_order_id=o.get("parent_order_id"),
                exchange_order_id=o.get("exchange_order_id"),
                tradingsymbol=o["tradingsymbol"],
                exchange=o["exchange"],
                transaction_type=o["transaction_type"],
                order_type=o["order_type"],
                product=o["product"],
                variety=o["variety"],
                quantity=o["quantity"],
                price=o["price"],
                trigger_price=o["trigger_price"],
                average_price=o["average_price"],
                filled_quantity=o["filled_quantity"],
                pending_quantity=o["pending_quantity"],
                status=o["status"],
                status_message=o["status_message"],
                status_message_raw=o["status_message_raw"],
                order_timestamp=o.get("order_timestamp"),
                exchange_timestamp=o.get("exchange_timestamp"),
                tags=o.get("tags", {}),
            ))
        return orders

    def get_trades(self, order_id: Optional[str] = None) -> List[Dict]:
        """Get trade history (fills)."""
        if self.paper_trading:
            # Simulate trades from paper orders
            trades = []
            for order in self._paper_orders.values():
                if order.status == OrderStatus.COMPLETE.value:
                    if not order_id or order.order_id == order_id:
                        trades.append({
                            "trade_id": f"PAPER_TRADE_{order.order_id}",
                            "order_id": order.order_id,
                            "tradingsymbol": order.tradingsymbol,
                            "exchange": order.exchange,
                            "transaction_type": order.transaction_type,
                            "quantity": order.filled_quantity,
                            "price": order.average_price,
                            "trade_timestamp": order.exchange_timestamp,
                        })
            return trades
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        with self._lock:
            self._rate_limit()
            try:
                raw_trades = self._kite.trades()
            except Exception as e:
                logger.error(f"Trade history fetch failed: {e}")
                return []
        
        if order_id:
            raw_trades = [t for t in raw_trades if t["order_id"] == order_id]
        
        return raw_trades

    # ------------------------------------------------------------------ Positions & Holdings
    def get_positions(self) -> Dict:
        """Get current positions."""
        if self.paper_trading:
            return {
                "net": list(self._paper_positions.values()),
                "day": [],
            }
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        with self._lock:
            self._rate_limit()
            try:
                return self._kite.positions()
            except Exception as e:
                logger.error(f"Positions fetch failed: {e}")
                return {"net": [], "day": []}

    def get_holdings(self) -> List[Dict]:
        """Get current holdings."""
        if self.paper_trading:
            return list(self._paper_positions.values())
        
        if not self.is_authenticated():
            raise RuntimeError("Not authenticated")
        
        with self._lock:
            self._rate_limit()
            try:
                return self._kite.holdings()
            except Exception as e:
                logger.error(f"Holdings fetch failed: {e}")
                return []

    def _update_paper_position(self, tradingsymbol: str, transaction_type: str, quantity: int, price: float):
        """Update paper trading positions."""
        if tradingsymbol not in self._paper_positions:
            self._paper_positions[tradingsymbol] = {
                "tradingsymbol": tradingsymbol,
                "exchange": "NSE",
                "quantity": 0,
                "average_price": 0.0,
                "last_price": price,
                "pnl": 0.0,
                "day_change": 0.0,
            }
        
        pos = self._paper_positions[tradingsymbol]
        if transaction_type == "BUY":
            new_qty = pos["quantity"] + quantity
            if pos["quantity"] >= 0:
                # Adding to long position
                pos["average_price"] = (
                    (pos["average_price"] * pos["quantity"] + price * quantity) / new_qty
                )
                pos["quantity"] = new_qty
            else:
                # Reducing short position
                closed = min(-pos["quantity"], quantity)
                pnl = (pos["average_price"] - price) * closed
                pos["pnl"] += pnl
                pos["quantity"] = new_qty
        else:  # SELL
            new_qty = pos["quantity"] - quantity
            if pos["quantity"] <= 0:
                # Adding to short position
                pos["average_price"] = (
                    (pos["average_price"] * abs(pos["quantity"]) + price * quantity) / abs(new_qty)
                )
                pos["quantity"] = new_qty
            else:
                # Reducing long position
                closed = min(pos["quantity"], quantity)
                pnl = (price - pos["average_price"]) * closed
                pos["pnl"] += pnl
                pos["quantity"] = new_qty
        
        pos["last_price"] = price
        if pos["quantity"] == 0:
            pos["average_price"] = 0.0

    # ------------------------------------------------------------------ Utility
    def set_paper_trading(self, enabled: bool):
        """Enable/disable paper trading mode."""
        self.paper_trading = enabled
        logger.info(f"Paper trading mode: {'enabled' if enabled else 'disabled'}")

    def get_status(self) -> Dict:
        """Get broker connection status."""
        return {
            "authenticated": self.is_authenticated(),
            "paper_trading": self.paper_trading,
            "api_key": self.api_key[:8] + "..." if self.api_key else "not set",
            "user_id": self._credentials.user_id if self._credentials else None,
            "instruments_cached": len(self._instruments_cache),
            "paper_orders": len(self._paper_orders),
            "paper_positions": len(self._paper_positions),
        }


# ------------------------------------------------------------------ Convenience Functions
def create_kite_broker(
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    access_token: Optional[str] = None,
    paper_trading: bool = True,
) -> KiteBroker:
    """
    Factory function to create KiteBroker with environment fallbacks.
    
    Reads from env vars: ZERODHA_API_KEY, ZERODHA_API_SECRET, ZERODHA_ACCESS_TOKEN
    """
    return KiteBroker(
        api_key=api_key,
        api_secret=api_secret,
        access_token=access_token,
        paper_trading=paper_trading,
    )


def authenticate_kite_broker(broker: KiteBroker) -> bool:
    """
    Interactive authentication flow.
    
    Opens browser for login, waits for callback, generates session.
    """
    if not broker.api_key or not broker.api_secret:
        logger.error("API key and secret required")
        return False
    
    # Get login URL
    login_url = broker.get_login_url()
    print(f"\nPlease login at: {login_url}")
    print("After login, you'll be redirected to a URL with 'request_token' parameter.")
    print("Copy the request_token from the URL and paste it here.\n")
    
    # Open browser
    try:
        webbrowser.open(login_url)
    except Exception:
        pass
    
    request_token = input("Enter request_token: ").strip()
    if not request_token:
        print("No request_token provided")
        return False
    
    try:
        broker.generate_session(request_token)
        print("Authentication successful!")
        return True
    except Exception as e:
        print(f"Authentication failed: {e}")
        return False