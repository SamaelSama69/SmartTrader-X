"""
Pre-Trade Risk Engine - Standalone risk validation before order submission.

This module implements a comprehensive pre-trade risk engine that enforces:
- Position limits (per stock, per sector, aggregate)
- Capital allocation limits
- Drawdown circuit breakers
- Daily loss limits
- Leverage/exposure limits
- Concentration limits
- Order validation (fat-finger checks, price bands)

Designed as a separate service with clean interface for the OMS/EMS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from datetime import datetime, date, timedelta
from enum import Enum
import logging
import threading

from config import (
    MAX_PORTFOLIO_VALUE_CASH, MAX_STOCK_EXPOSURE_PCT, MAX_SECTOR_EXPOSURE_PCT,
    MAX_TRADE_VALUE_CASH, MAX_POSITION_PCT, MAX_DRAWDOWN_PCT, INITIAL_CAPITAL,
)
from utils.bot_settings import load_settings


logger = logging.getLogger(__name__)


class RiskAction(Enum):
    ALLOW = "allow"
    REDUCE = "reduce"
    BLOCK = "block"
    KILL_SWITCH = "kill_switch"


class RiskCategory(Enum):
    POSITION_LIMIT = "position_limit"
    SECTOR_LIMIT = "sector_limit"
    PORTFOLIO_LIMIT = "portfolio_limit"
    TRADE_SIZE_LIMIT = "trade_size_limit"
    DAILY_LOSS_LIMIT = "daily_loss_limit"
    DRAWDOWN_LIMIT = "drawdown_limit"
    MAX_POSITIONS = "max_positions"
    FAT_FINGER = "fat_finger"
    PRICE_BAND = "price_band"
    KILL_SWITCH = "kill_switch"
    CONSECUTIVE_LOSSES = "consecutive_losses"


@dataclass(frozen=True)
class RiskCheckResult:
    """Result of a pre-trade risk check."""
    action: RiskAction
    category: RiskCategory
    message: str
    allowed_quantity: int = 0
    original_quantity: int = 0
    details: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def is_allowed(self) -> bool:
        return self.action in (RiskAction.ALLOW, RiskAction.REDUCE)

    @property
    def is_blocked(self) -> bool:
        return self.action in (RiskAction.BLOCK, RiskAction.KILL_SWITCH)


@dataclass
class Position:
    """Internal position representation for risk calculations."""
    ticker: str
    shares: int
    entry_price: float
    side: str  # 'LONG' or 'SHORT'
    sector: str
    cap_eligible: bool = True
    opened_at: Optional[datetime] = None


@dataclass
class RiskLimits:
    """Configurable risk limits."""
    max_portfolio_value_cash: float = MAX_PORTFOLIO_VALUE_CASH
    max_stock_exposure_pct: float = MAX_STOCK_EXPOSURE_PCT
    max_sector_exposure_pct: float = MAX_SECTOR_EXPOSURE_PCT
    max_trade_value_cash: float = MAX_TRADE_VALUE_CASH
    max_position_pct: float = MAX_POSITION_PCT
    max_drawdown_pct: float = MAX_DRAWDOWN_PCT
    daily_loss_limit_pct: float = 0.02
    max_open_positions: int = 10
    max_consecutive_losses: int = 3
    fat_finger_threshold_pct: float = 0.10  # 10% from reference price
    price_band_pct: float = 0.05  # 5% from last close

    @classmethod
    def from_settings(cls) -> 'RiskLimits':
        """Load limits from dashboard settings with config fallbacks."""
        settings = load_settings()
        return cls(
            max_portfolio_value_cash=float(settings.get('max_portfolio_value_cash', MAX_PORTFOLIO_VALUE_CASH)),
            max_stock_exposure_pct=float(settings.get('max_stock_exposure_pct', MAX_STOCK_EXPOSURE_PCT)),
            max_sector_exposure_pct=float(settings.get('max_sector_exposure_pct', MAX_SECTOR_EXPOSURE_PCT)),
            max_trade_value_cash=float(settings.get('max_trade_value_cash', MAX_TRADE_VALUE_CASH)),
            max_position_pct=float(settings.get('max_position_pct', MAX_POSITION_PCT)),
            max_drawdown_pct=float(settings.get('max_drawdown_pct', MAX_DRAWDOWN_PCT)),
        )


class PreTradeRiskEngine:
    """
    Pre-trade risk validation engine.
    
    Thread-safe implementation with atomic checks. Every order passes through
    this engine before reaching the OMS.
    
    Usage:
        engine = PreTradeRiskEngine()
        result = engine.check_order(
            ticker="RELIANCE.NS",
            shares=100,
            price=2500,
            side="BUY",
            sector="Energy",
            portfolio_value=100000,
        )
        if result.is_allowed:
            # Submit to OMS
            pass
    """

    def __init__(self, limits: Optional[RiskLimits] = None, initial_capital: float = INITIAL_CAPITAL):
        self.limits = limits or RiskLimits.from_settings()
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.peak_capital = initial_capital
        self.daily_start_capital = initial_capital
        self.last_reset_date = date.today()
        
        # Position tracking
        self._positions: Dict[str, Position] = {}
        self._lock = threading.RLock()
        
        # Trade history for circuit breakers
        self._trade_history: List[Dict] = []
        self._consecutive_losses = 0
        
        # Kill switch state
        self._trading_enabled = True
        self._kill_switch_reason: Optional[str] = None
        self._reenable_after: Optional[datetime] = None

    # ------------------------------------------------------------------ Position Management
    def update_position(
        self,
        ticker: str,
        shares: int,
        price: float,
        side: str,
        sector: str = "UNKNOWN",
        cap_eligible: bool = True,
        is_exit: bool = False,
    ):
        """Update internal position state after a fill."""
        with self._lock:
            side = side.upper()
            
            if is_exit or shares == 0:
                if ticker in self._positions:
                    del self._positions[ticker]
                return
            
            self._positions[ticker] = Position(
                ticker=ticker,
                shares=shares,
                entry_price=price,
                side='LONG' if side == 'BUY' else 'SHORT',
                sector=sector,
                cap_eligible=cap_eligible,
                opened_at=datetime.now(),
            )

    def remove_position(self, ticker: str):
        """Remove a position (e.g., after close)."""
        with self._lock:
            self._positions.pop(ticker, None)

    def sync_positions(self, positions: List[Dict]):
        """Bulk sync from paper trade manager or broker."""
        with self._lock:
            self._positions = {}
            for pos in positions:
                self._positions[pos['ticker']] = Position(
                    ticker=pos['ticker'],
                    shares=pos['shares'],
                    entry_price=pos['entry_price'],
                    side=pos.get('signal', 'BUY'),
                    sector=pos.get('sector', 'UNKNOWN'),
                    cap_eligible=bool(pos.get('cap_eligible', True)),
                )

    def get_eligible_positions(self) -> Dict[str, Position]:
        """Get only cap-eligible positions (excludes grandfathered)."""
        with self._lock:
            return {
                ticker: pos for ticker, pos in self._positions.items()
                if pos.cap_eligible
            }

    # ------------------------------------------------------------------ Capital & Drawdown
    def apply_realized_pnl(self, pnl_fraction: float):
        """Update capital with realized P&L."""
        with self._lock:
            self.current_capital *= (1.0 + pnl_fraction)
            if self.current_capital > self.peak_capital:
                self.peak_capital = self.current_capital

    def _check_daily_reset(self):
        """Reset daily baseline if new trading day."""
        today = date.today()
        if today > self.last_reset_date:
            self.daily_start_capital = self.current_capital
            self.last_reset_date = today
            self._consecutive_losses = 0
            logger.info("Risk Engine: Daily capital baseline reset.")

    def get_drawdown(self) -> float:
        """Current drawdown as fraction."""
        with self._lock:
            if self.peak_capital <= 0:
                return 0.0
            return (self.peak_capital - self.current_capital) / self.peak_capital

    # ------------------------------------------------------------------ Core Risk Check
    def check_order(
        self,
        ticker: str,
        shares: int,
        price: float,
        side: str,
        sector: str = "UNKNOWN",
        reference_price: Optional[float] = None,
        last_close: Optional[float] = None,
    ) -> RiskCheckResult:
        """
        Comprehensive pre-trade risk check.
        
        Returns RiskCheckResult with action, allowed quantity, and details.
        """
        with self._lock:
            self._check_daily_reset()
            
            if shares <= 0:
                return RiskCheckResult(
                    action=RiskAction.BLOCK,
                    category=RiskCategory.FAT_FINGER,
                    message="Invalid quantity: must be positive",
                    allowed_quantity=0,
                    original_quantity=shares,
                )
            
            if price <= 0:
                return RiskCheckResult(
                    action=RiskAction.BLOCK,
                    category=RiskCategory.FAT_FINGER,
                    message="Invalid price: must be positive",
                    allowed_quantity=0,
                    original_quantity=shares,
                )
            
            side = side.upper()
            
            # 1. Kill switch check
            if not self._trading_enabled:
                return RiskCheckResult(
                    action=RiskAction.KILL_SWITCH,
                    category=RiskCategory.KILL_SWITCH,
                    message=f"Trading disabled: {self._kill_switch_reason or 'kill switch active'}",
                    allowed_quantity=0,
                    original_quantity=shares,
                )
            
            # Auto-reenable after cooldown
            if self._reenable_after and datetime.now() >= self._reenable_after:
                self._trading_enabled = True
                self._reenable_after = None
                self._kill_switch_reason = None
                self.daily_start_capital = self.current_capital
                logger.info("Risk Engine: Trading re-enabled after cooldown")
            
            # 2. Fat-finger check (price vs reference)
            if reference_price and reference_price > 0:
                deviation = abs(price - reference_price) / reference_price
                if deviation > self.limits.fat_finger_threshold_pct:
                    return RiskCheckResult(
                        action=RiskAction.BLOCK,
                        category=RiskCategory.FAT_FINGER,
                        message=f"Price deviation {deviation:.1%} exceeds threshold {self.limits.fat_finger_threshold_pct:.1%}",
                        allowed_quantity=0,
                        original_quantity=shares,
                        details={'deviation_pct': deviation, 'reference_price': reference_price},
                    )
            
            # 3. Price band check (vs last close)
            if last_close and last_close > 0:
                deviation = abs(price - last_close) / last_close
                if deviation > self.limits.price_band_pct:
                    return RiskCheckResult(
                        action=RiskAction.BLOCK,
                        category=RiskCategory.PRICE_BAND,
                        message=f"Price {price:.2f} outside {self.limits.price_band_pct:.1%} band from close {last_close:.2f}",
                        allowed_quantity=0,
                        original_quantity=shares,
                        details={'deviation_pct': deviation, 'last_close': last_close},
                    )
            
            eligible = self.get_eligible_positions()
            invested = sum(p.shares * p.entry_price for p in eligible.values())
            portfolio_cap = self.limits.max_portfolio_value_cash
            
            # 4. Portfolio aggregate cap
            trade_value = shares * price
            portfolio_room = portfolio_cap - invested
            if portfolio_room <= 0:
                return RiskCheckResult(
                    action=RiskAction.BLOCK,
                    category=RiskCategory.PORTFOLIO_LIMIT,
                    message=f'Portfolio cash cap reached (₹{portfolio_cap:,.0f} already invested)',
                    allowed_quantity=0,
                    original_quantity=shares,
                    details={'invested': invested, 'cap': portfolio_cap},
                )
            
            max_portfolio_shares = int(portfolio_room / price)
            if shares > max_portfolio_shares:
                return RiskCheckResult(
                    action=RiskAction.REDUCE,
                    category=RiskCategory.PORTFOLIO_LIMIT,
                    message=f'Reduced to fit portfolio cap: {max_portfolio_shares} shares',
                    allowed_quantity=max_portfolio_shares,
                    original_quantity=shares,
                    details={'portfolio_room': portfolio_room, 'max_shares': max_portfolio_shares},
                )
            
            # 5. Per-stock exposure limit
            stock_value = sum(
                p.shares * p.entry_price
                for p in eligible.values() if p.ticker == ticker
            )
            stock_limit = self.limits.max_stock_exposure_pct * portfolio_cap
            stock_room = stock_limit - stock_value
            
            if stock_room <= 0:
                return RiskCheckResult(
                    action=RiskAction.BLOCK,
                    category=RiskCategory.POSITION_LIMIT,
                    message=f'Stock [{ticker}] limit reached ({self.limits.max_stock_exposure_pct*100:.0f}% of portfolio)',
                    allowed_quantity=0,
                    original_quantity=shares,
                    details={'stock_value': stock_value, 'limit': stock_limit},
                )
            
            max_stock_shares = int(stock_room / price)
            if shares > max_stock_shares:
                return RiskCheckResult(
                    action=RiskAction.REDUCE,
                    category=RiskCategory.POSITION_LIMIT,
                    message=f'Reduced to fit stock cap: {max_stock_shares} shares',
                    allowed_quantity=max_stock_shares,
                    original_quantity=shares,
                    details={'stock_room': stock_room, 'max_shares': max_stock_shares},
                )
            
            # 6. Sector exposure limit
            if sector and sector != "UNKNOWN":
                sector_value = sum(
                    p.shares * p.entry_price for p in eligible.values() if p.sector == sector
                )
                sector_limit = self.limits.max_sector_exposure_pct * portfolio_cap
                sector_room = sector_limit - sector_value
                
                if sector_room <= 0:
                    return RiskCheckResult(
                        action=RiskAction.BLOCK,
                        category=RiskCategory.SECTOR_LIMIT,
                        message=f'Sector [{sector}] limit reached ({self.limits.max_sector_exposure_pct*100:.0f}% of portfolio)',
                        allowed_quantity=0,
                        original_quantity=shares,
                        details={'sector_value': sector_value, 'limit': sector_limit},
                    )
                
                max_sector_shares = int(sector_room / price)
                if shares > max_sector_shares:
                    return RiskCheckResult(
                        action=RiskAction.REDUCE,
                        category=RiskCategory.SECTOR_LIMIT,
                        message=f'Reduced to fit sector cap: {max_sector_shares} shares',
                        allowed_quantity=max_sector_shares,
                        original_quantity=shares,
                        details={'sector_room': sector_room, 'max_shares': max_sector_shares},
                    )
            
            # 7. Per-trade cash cap
            cash_cap_shares = int(self.limits.max_trade_value_cash / price)
            if shares > cash_cap_shares:
                return RiskCheckResult(
                    action=RiskAction.REDUCE,
                    category=RiskCategory.TRADE_SIZE_LIMIT,
                    message=f'Reduced to per-trade cash cap: {cash_cap_shares} shares (max ₹{self.limits.max_trade_value_cash:,.0f})',
                    allowed_quantity=cash_cap_shares,
                    original_quantity=shares,
                    details={'cash_cap': self.limits.max_trade_value_cash, 'max_shares': cash_cap_shares},
                )
            
            # 8. Max open positions
            if len(self._positions) >= self.limits.max_open_positions and ticker not in self._positions:
                return RiskCheckResult(
                    action=RiskAction.BLOCK,
                    category=RiskCategory.MAX_POSITIONS,
                    message=f'Max positions ({self.limits.max_open_positions}) reached',
                    allowed_quantity=0,
                    original_quantity=shares,
                    details={'open_positions': len(self._positions)},
                )
            
            # 9. Daily loss limit
            daily_pnl = self.current_capital - self.daily_start_capital
            daily_limit = self.limits.daily_loss_limit_pct * self.initial_capital
            if daily_pnl < -daily_limit:
                return RiskCheckResult(
                    action=RiskAction.BLOCK,
                    category=RiskCategory.DAILY_LOSS_LIMIT,
                    message=f'Daily loss limit ({self.limits.daily_loss_limit_pct*100:.0f}%) hit',
                    allowed_quantity=0,
                    original_quantity=shares,
                    details={'daily_pnl': daily_pnl, 'limit': -daily_limit},
                )
            
            # 10. Max drawdown check
            drawdown = self.get_drawdown()
            if drawdown >= 0.05:  # 5% hard kill-switch
                self._activate_kill_switch(f"Critical drawdown: {drawdown*100:.1f}%")
                return RiskCheckResult(
                    action=RiskAction.KILL_SWITCH,
                    category=RiskCategory.DRAWDOWN_LIMIT,
                    message=f'CRITICAL DRAWDOWN ({drawdown*100:.1f}%) - Trading Halted',
                    allowed_quantity=0,
                    original_quantity=shares,
                    details={'drawdown_pct': drawdown * 100},
                )
            
            if drawdown > self.limits.max_drawdown_pct:
                self._activate_kill_switch(f"Max drawdown exceeded: {drawdown*100:.2f}%")
                return RiskCheckResult(
                    action=RiskAction.KILL_SWITCH,
                    category=RiskCategory.DRAWDOWN_LIMIT,
                    message=f'Max drawdown ({self.limits.max_drawdown_pct*100:.0f}%) exceeded: {drawdown*100:.2f}%',
                    allowed_quantity=0,
                    original_quantity=shares,
                    details={'drawdown_pct': drawdown * 100},
                )
            
            # 11. Consecutive losses circuit breaker
            if self._consecutive_losses >= self.limits.max_consecutive_losses:
                return RiskCheckResult(
                    action=RiskAction.BLOCK,
                    category=RiskCategory.CONSECUTIVE_LOSSES,
                    message=f'{self._consecutive_losses} consecutive losses - pausing new entries',
                    allowed_quantity=0,
                    original_quantity=shares,
                    details={'consecutive_losses': self._consecutive_losses},
                )
            
            # All checks passed - determine final allowed quantity
            allowed = min(
                shares,
                max_portfolio_shares,
                max_stock_shares,
                max_sector_shares if sector != "UNKNOWN" else shares,
                cash_cap_shares,
            )
            
            if allowed <= 0:
                return RiskCheckResult(
                    action=RiskAction.BLOCK,
                    category=RiskCategory.TRADE_SIZE_LIMIT,
                    message='Risk limits reduced position to 0 shares',
                    allowed_quantity=0,
                    original_quantity=shares,
                )
            
            action = RiskAction.ALLOW if allowed == shares else RiskAction.REDUCE
            return RiskCheckResult(
                action=action,
                category=RiskCategory.POSITION_LIMIT,
                message='Order allowed' if action == RiskAction.ALLOW else 'Order reduced by risk limits',
                allowed_quantity=allowed,
                original_quantity=shares,
                details={
                    'invested': invested,
                    'portfolio_cap': portfolio_cap,
                    'drawdown_pct': drawdown * 100,
                },
            )

    def _activate_kill_switch(self, reason: str):
        """Activate emergency kill switch."""
        self._trading_enabled = False
        self._kill_switch_reason = reason
        logger.critical(f"RISK ENGINE KILL SWITCH: {reason}")

    def kill_switch(self, reason: str = "Manual activation") -> Dict:
        """Manual kill switch activation."""
        with self._lock:
            self._activate_kill_switch(reason)
            return {
                'status': 'disabled',
                'reason': reason,
                'open_positions': list(self._positions.keys()),
            }

    def enable_trading(self, cooldown_minutes: int = 30):
        """Schedule re-enable after cooldown."""
        with self._lock:
            self._reenable_after = datetime.now() + timedelta(minutes=cooldown_minutes)
            logger.info(f"Risk Engine: Trading will re-enable at {self._reenable_after.strftime('%H:%M:%S')}")

    def record_trade_outcome(self, pnl: float):
        """Record trade result for consecutive loss tracking."""
        with self._lock:
            self._trade_history.append({
                'pnl': pnl,
                'timestamp': datetime.now().isoformat(),
            })
            self._trade_history = self._trade_history[-50:]
            
            if pnl < 0:
                self._consecutive_losses += 1
            else:
                self._consecutive_losses = 0

    def get_status(self) -> Dict:
        """Get current risk engine status."""
        with self._lock:
            return {
                'trading_enabled': self._trading_enabled,
                'kill_switch_reason': self._kill_switch_reason,
                'current_capital': self.current_capital,
                'peak_capital': self.peak_capital,
                'drawdown_pct': self.get_drawdown() * 100,
                'daily_pnl': self.current_capital - self.daily_start_capital,
                'open_positions': len(self._positions),
                'eligible_positions': len(self.get_eligible_positions()),
                'consecutive_losses': self._consecutive_losses,
                'limits': {
                    'max_portfolio_value_cash': self.limits.max_portfolio_value_cash,
                    'max_stock_exposure_pct': self.limits.max_stock_exposure_pct,
                    'max_sector_exposure_pct': self.limits.max_sector_exposure_pct,
                    'max_trade_value_cash': self.limits.max_trade_value_cash,
                    'max_open_positions': self.limits.max_open_positions,
                },
            }