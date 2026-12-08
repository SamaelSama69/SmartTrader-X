"""
Risk Manager - Enforces risk limits across all trading operations
Reads risk parameters from config and validates every trade
"""
import logging
from typing import Dict, List, Optional
from datetime import datetime, date, timedelta
from config import (
    MAX_POSITION_PCT, MAX_DRAWDOWN_PCT, INITIAL_CAPITAL,
    TRANSACTION_COST_BPS, MAX_TRADE_VALUE_CASH,
    MAX_PORTFOLIO_VALUE_CASH, MAX_STOCK_EXPOSURE_PCT, MAX_SECTOR_EXPOSURE_PCT,
)
from utils.bot_settings import load_settings

logger = logging.getLogger(__name__)


class RiskManager:
    """Centralized risk management for all trading operations"""

    def __init__(self, initial_capital: float = None, max_trade_value_cash: float = None,
                 max_portfolio_value_cash: float = None,
                 max_stock_exposure_pct: float = None,
                 max_sector_exposure_pct: float = None):
        self.initial_capital = initial_capital or INITIAL_CAPITAL
        self.current_capital = self.initial_capital
        self.max_position_pct = MAX_POSITION_PCT
        self.max_drawdown_pct = MAX_DRAWDOWN_PCT
        if max_trade_value_cash is None:
            try:
                max_trade_value_cash = float(load_settings()["max_trade_value_cash"])
            except Exception:
                max_trade_value_cash = MAX_TRADE_VALUE_CASH
        self.max_trade_value_cash = max_trade_value_cash
        self.max_portfolio_value_cash = (
            float(max_portfolio_value_cash) if max_portfolio_value_cash is not None
            else MAX_PORTFOLIO_VALUE_CASH
        )
        self.max_stock_exposure_pct = (
            float(max_stock_exposure_pct) if max_stock_exposure_pct is not None
            else MAX_STOCK_EXPOSURE_PCT
        )
        self.max_sector_exposure_pct = (
            float(max_sector_exposure_pct) if max_sector_exposure_pct is not None
            else MAX_SECTOR_EXPOSURE_PCT
        )
        # Explicit constructor limits (used by tests and the backtester) take
        # precedence over the live dashboard settings; otherwise settings win.
        self._explicit_limits = {
            'max_trade_value_cash': max_trade_value_cash is not None,
            'max_portfolio_value_cash': max_portfolio_value_cash is not None,
            'max_stock_exposure_pct': max_stock_exposure_pct is not None,
            'max_sector_exposure_pct': max_sector_exposure_pct is not None,
        }
        self.daily_loss_limit_pct = 0.02  # 2% daily loss limit
        self.max_open_positions = 10

        self.daily_start_capital = self.current_capital
        self.last_reset_date = date.today()
        self.open_positions = {}  # ticker -> {shares, entry_price, side, sector, cap_eligible}
        self.trade_history = []   # rolling history for circuit breakers
        self.peak_capital = self.initial_capital
        self.trading_enabled = True

    @staticmethod
    def _is_cap_eligible(position: Dict) -> bool:
        """Whether a position counts toward the new bot exposure caps.

        Positions opened before the cap overhaul have no marker and are
        grandfathered. Directly-injected positions in tests/callers that omit
        the marker are treated as eligible.
        """
        return bool(position.get('cap_eligible', True))

    def _eligible_positions(self) -> Dict[str, Dict]:
        return {
            ticker: pos for ticker, pos in self.open_positions.items()
            if self._is_cap_eligible(pos)
        }

    def seed_cap_eligible_positions(self, positions: List[Dict]):
        """Seed risk state from the ledger after a restart.

        Every open position is tracked so the max-open-positions guard stays
        correct, but only those explicitly flagged ``cap_eligible`` count toward
        the new exposure caps. Older trades stay grandfathered.
        ``current_capital`` is intentionally left untouched.
        """
        for pos in positions or []:
            self.open_positions[pos['ticker']] = {
                'shares': pos['shares'],
                'entry_price': pos['entry_price'],
                'side': pos.get('signal', 'BUY'),
                'sector': pos.get('sector', 'UNKNOWN'),
                'cap_eligible': bool(pos.get('cap_eligible')),
            }
        if self.open_positions:
            eligible = len(self._eligible_positions())
            logger.info(
                "Risk Manager seeded %d open position(s), %d cap-eligible.",
                len(self.open_positions), eligible,
            )

    def sync_with_manager(self, paper_mgr_positions: List[Dict]):
        """Synchronize risk monitor state with actual open paper trades"""
        self.open_positions = {}
        for pos in paper_mgr_positions:
            self.open_positions[pos['ticker']] = {
                'shares': pos['shares'],
                'entry_price': pos['entry_price'],
                'side': pos['signal'],
                'sector': pos.get('sector', 'UNKNOWN'),
                'cap_eligible': bool(pos.get('cap_eligible', False)),
            }
        # Recalculate current capital based on initial minus invested
        invested = sum(p['shares'] * p['entry_price'] for p in self.open_positions.values())
        # Simplified: assumes cash = initial - invested (in production, track cash explicitly)
        self.current_capital = self.initial_capital - invested 
        logger.info(f"Risk Monitor synced: {len(self.open_positions)} positions tracked.")

    def cap_shares_to_cash(self, shares: int, price: float) -> int:
        """Cap a share count so its trade value stays within the cash limit."""
        if price is None or price <= 0:
            return 0
        try:
            cash_cap_shares = int(self.max_trade_value_cash / float(price))
        except (TypeError, ValueError, ZeroDivisionError):
            return 0
        return max(min(int(shares), cash_cap_shares), 0)

    def check_trade(self, ticker: str, shares: int, price: float, sector: str = "UNKNOWN") -> Dict:
        """Check if a trade is allowed under risk rules"""
        # Daily reset logic
        if date.today() > self.last_reset_date:
            self.daily_start_capital = self.current_capital
            self.last_reset_date = date.today()
            logger.info("Risk Manager: Daily capital baseline reset.")

        result = {'allowed': True, 'reason': '', 'adjusted_shares': shares}

        if not self.trading_enabled:
            return {'allowed': False, 'reason': 'Trading is disabled (kill-switch active)'}

        # Check max positions
        if len(self.open_positions) >= self.max_open_positions and ticker not in self.open_positions:
            return {'allowed': False, 'reason': f'Max positions ({self.max_open_positions}) reached'}

        # Load the live, dashboard-editable limits. Reading them on every call is
        # what makes Settings changes apply without restarting the bot.
        settings = load_settings()
        def _limit(key: str, fallback):
            if self._explicit_limits.get(key):
                return getattr(self, key)
            return settings.get(key, fallback)

        max_trade_cash = float(_limit("max_trade_value_cash", self.max_trade_value_cash))
        max_portfolio = float(_limit("max_portfolio_value_cash", self.max_portfolio_value_cash))
        max_stock_pct = float(_limit("max_stock_exposure_pct", self.max_stock_exposure_pct))
        max_sector_pct = float(_limit("max_sector_exposure_pct", self.max_sector_exposure_pct))
        # Keep the attribute current so diagnostics and cap_shares_to_cash agree.
        self.max_trade_value_cash = max_trade_cash
        self.max_portfolio_value_cash = max_portfolio
        self.max_stock_exposure_pct = max_stock_pct
        self.max_sector_exposure_pct = max_sector_pct

        adjusted = max(int(shares), 0)
        reasons: List[str] = []
        eligible = self._eligible_positions()
        invested = sum(p['shares'] * p['entry_price'] for p in eligible.values())

        def _block(reason: str) -> Dict:
            return {'allowed': False, 'reason': reason, 'adjusted_shares': 0}

        if price is None or price <= 0:
            return _block('Invalid price for risk check')

        # 1. Aggregate portfolio cap. Only positions opened after the cap was
        #    introduced count, so the existing book is grandfathered.
        portfolio_room = max_portfolio - invested
        if portfolio_room <= 0:
            return _block(
                f'Portfolio cash cap reached (₹{max_portfolio:,.0f} already invested)'
            )
        portfolio_shares = int(portfolio_room / price)
        if adjusted > portfolio_shares:
            adjusted = max(portfolio_shares, 0)
            reasons.append(
                f'Portfolio cap: reduced to {adjusted} shares '
                f'(max ₹{max_portfolio:,.0f} total investment)'
            )

        # 2. Per-stock exposure (default 20% of the portfolio allocation).
        stock_value = sum(
            p['shares'] * p['entry_price']
            for key, p in eligible.items() if key == ticker
        )
        stock_room = max_stock_pct * max_portfolio - stock_value
        if stock_room <= 0:
            return _block(
                f'Stock [{ticker}] limit reached ({max_stock_pct*100:.0f}% of portfolio)'
            )
        stock_shares = int(stock_room / price)
        if adjusted > stock_shares:
            adjusted = max(stock_shares, 0)
            reasons.append(
                f'Stock cap: reduced to {adjusted} shares '
                f'(max {max_stock_pct*100:.0f}% in {ticker})'
            )

        # 3. Sector exposure (default 50% of the portfolio allocation).
        if sector and sector != "UNKNOWN":
            sector_value = sum(
                p['shares'] * p['entry_price'] for p in eligible.values() if p.get('sector') == sector
            )
            sector_room = max_sector_pct * max_portfolio - sector_value
            if sector_room <= 0:
                return _block(
                    f'Sector [{sector}] limit reached ({max_sector_pct*100:.0f}% of portfolio)'
                )
            sector_shares = int(sector_room / price)
            if adjusted > sector_shares:
                adjusted = max(sector_shares, 0)
                reasons.append(
                    f'Sector [{sector}] limit: reduced to {adjusted} shares '
                    f'(max {max_sector_pct*100:.0f}%)'
                )

        # 4. Hard per-trade cash cap, independent of capital size.
        cash_shares = int(max_trade_cash / price)
        if adjusted > cash_shares:
            adjusted = max(cash_shares, 0)
            reasons.append(
                f'Position reduced to {adjusted} shares '
                f'(max ₹{max_trade_cash:,.0f} cash per trade)'
            )

        if adjusted <= 0:
            return _block('; '.join(reasons) or 'Risk limits reduced position to 0 shares')

        result = {
            'allowed': True,
            'reason': '; '.join(reasons),
            'adjusted_shares': adjusted,
        }

        # Check daily loss limit
        daily_pnl = self.current_capital - self.daily_start_capital
        if daily_pnl < -(self.daily_loss_limit_pct * self.initial_capital):
            return {'allowed': False, 'reason': f'Daily loss limit ({self.daily_loss_limit_pct*100:.0f}%) hit'}

        return result

    def record_trade(self, ticker: str, shares: int, price: float, side: str,
                     sector: str = "UNKNOWN", cap_eligible: bool = True):
        """Record a trade for risk tracking."""
        side = side.upper()
        position = {
            'shares': shares,
            'entry_price': price,
            'side': 'LONG' if side == 'BUY' else 'SHORT',
            'sector': sector,
            'cap_eligible': bool(cap_eligible),
        }
        if side == 'BUY':
            self.open_positions[ticker] = position
        elif side == 'SHORT':
            self.open_positions[ticker] = position
        elif side == 'SELL' and ticker in self.open_positions:
            del self.open_positions[ticker]

        # NOTE: ``current_capital`` tracks account equity, not free cash. Buying
        # a position converts cash into holdings and is not a loss, so it must
        # not be deducted here — doing so previously tripped the 2% daily-loss
        # circuit breaker after the first couple of entries.
        if self.current_capital > self.peak_capital:
            self.peak_capital = self.current_capital

    def apply_realized_pnl(self, pnl_fraction: float):
        """Apply a closed trade's realized return to account equity."""
        try:
            pnl_fraction = float(pnl_fraction)
        except (TypeError, ValueError):
            return
        self.current_capital *= (1.0 + pnl_fraction)
        self.peak_capital = max(self.peak_capital, self.current_capital)

    def get_drawdown_stats(self) -> Dict:
        """Calculate real-time drawdown statistics."""
        if self.peak_capital == 0:
            return {'drawdown_pct': 0.0, 'status': 'HEALTHY'}
        
        drawdown = (self.peak_capital - self.current_capital) / self.peak_capital
        status = 'HEALTHY'
        if drawdown > 0.05: status = 'CRITICAL'
        elif drawdown > 0.03: status = 'WARNING'
        
        return {
            'drawdown_pct': drawdown * 100,
            'status': status,
            'peak': self.peak_capital,
            'current': self.current_capital
        }

    def check_drawdown(self) -> Dict:
        """Check if max drawdown is exceeded"""
        if self.peak_capital == 0:
            return {'allowed': True}

        drawdown = (self.peak_capital - self.current_capital) / self.peak_capital
        
        # User requested 5% hard limit for alerts
        if drawdown >= 0.05:
            self.trading_enabled = False
            return {
                'allowed': False,
                'reason': f'CRITICAL DRAWDOWN ({drawdown*100:.1f}%) - Trading Halted',
                'drawdown_pct': drawdown * 100
            }
            
        if drawdown > self.max_drawdown_pct:
            self.trading_enabled = False
            return {
                'allowed': False,
                'reason': f'Max drawdown ({self.max_drawdown_pct*100:.0f}%) exceeded: {drawdown*100:.2f}%',
                'drawdown_pct': drawdown * 100
            }
        return {'allowed': True, 'drawdown_pct': drawdown * 100}

    def kill_switch(self):
        """Emergency stop - cancel all trades, disable trading"""
        self.trading_enabled = False
        logger.critical("KILL-SWITCH ACTIVATED - All trading stopped")
        return {'status': 'disabled', 'open_positions': list(self.open_positions.keys())}

    def enable_trading(self, cooldown_minutes: int = 30):
        """Schedule re-enable after cooldown — non-blocking"""
        self._reenable_after = datetime.now() + timedelta(minutes=cooldown_minutes)
        logger.info(f"Trading will re-enable at {self._reenable_after.strftime('%H:%M:%S')} (cooldown: {cooldown_minutes}m)")

    def is_trading_enabled(self) -> bool:
        """Check trading status, auto-unblocking after cooldown"""
        if not self.trading_enabled and hasattr(self, '_reenable_after'):
            if datetime.now() >= self._reenable_after:
                self.trading_enabled = True
                self.daily_start_capital = self.current_capital
                logger.info("Trading re-enabled after cooldown")
        return self.trading_enabled

    @staticmethod
    def vix_risk_multiplier(vix: float) -> float:
        """
        Scale position size based on India VIX level.

        Thresholds tuned for India VIX (historical range 10–50):
          < 13  COMPLACENCY — calm markets precede shocks → 0.80x
          13–20 NORMAL — full conviction                  → 1.00x
          20–30 FEAR — reduce exposure                    → 0.60x
          > 30  CRISIS — capital preservation mode         → 0.30x
        """
        if vix is None or vix <= 0:
            return 1.0
        if vix < 13:
            return 0.80   # Complacency — slightly cautious
        if vix <= 20:
            return 1.00   # Normal
        if vix <= 30:
            return 0.60   # Fear
        return 0.30       # Crisis


    def size_position_kelly(self, price: float, confidence: float,
                             win_rate: float = 0.55, avg_win: float = 0.10,
                             avg_loss: float = 0.05,
                             vix: float = None) -> int:
        """
        Half-Kelly position sizing — scales investment with signal conviction.
        Returns number of shares to buy (capped at MAX_POSITION_PCT).
        If vix is provided, applies VIX-based risk multiplier.
        """
        import math
        if price is None or math.isnan(price) or price <= 0:
            return 0
        if confidence is None or math.isnan(confidence):
            confidence = 0.0

        b = avg_win / max(avg_loss, 1e-9)   # b = win/loss ratio
        kelly_f = (win_rate * b - (1 - win_rate)) / max(b, 1e-9)
        half_kelly = max(kelly_f, 0.0) * 0.5 * confidence          # Half-Kelly for safety
        
        # Apply VIX-based risk multiplier
        vix_mult = self.vix_risk_multiplier(vix)
        half_kelly *= vix_mult
        
        position_pct = min(half_kelly, self.max_position_pct)
        position_pct = max(position_pct, 0.01)            # Minimum 1% position
        
        shares = int(self.current_capital * position_pct / price)
        
        # Minimum Entry for High Conviction setups (Small Account friendly)
        if shares == 0 and self.current_capital >= price and confidence >= 0.65:
            shares = 1
            
        return shares

    def size_position_dynamic(self, price: float, confidence: float,
                               perf_stats: dict = None) -> int:
        """
        Kelly sizing using ACTUAL performance stats from StrategyPerformanceTracker.
        Falls back to defaults if no real stats available.
        perf_stats: dict with keys win_rate, avg_return, avg_loss (from perf_tracker.get_algorithm_stats)
        """
        import math
        if price is None or math.isnan(price) or price <= 0:
            return 0

        if perf_stats and perf_stats.get('win_rate') and perf_stats.get('avg_return'):
            win_rate = float(perf_stats['win_rate'])
            avg_win = float(perf_stats['avg_return']) if perf_stats['avg_return'] > 0 else 0.10
            avg_loss = float(perf_stats.get('avg_loss', 0.05)) or 0.05
        else:
            win_rate, avg_win, avg_loss = 0.55, 0.10, 0.05

        b = avg_win / max(avg_loss, 1e-9)
        kelly_f = (win_rate * b - (1 - win_rate)) / max(b, 1e-9)
        half_kelly = max(kelly_f, 0.0) * 0.5 * confidence
        position_pct = min(half_kelly, self.max_position_pct)
        position_pct = max(position_pct, 0.01)
        shares = int(self.current_capital * position_pct / price)
        
        # Minimum Entry for High Conviction setups
        if shares == 0 and self.current_capital >= price and confidence >= 0.65:
            shares = 1
            
        return max(shares, 0)

    def check_consecutive_losses(self, max_consecutive: int = 3) -> bool:
        """
        Return True if trading should pause after N consecutive losing trades.
        Caller should pause new entries and alert the user.
        """
        if not hasattr(self, 'trade_history'):
            self.trade_history = []
        if len(self.trade_history) < max_consecutive:
            return False
        recent = self.trade_history[-max_consecutive:]
        all_losses = all(t.get('pnl', 0) < 0 for t in recent)
        if all_losses:
            logger.warning(
                f"CIRCUIT BREAKER: {max_consecutive} consecutive losses detected. "
                "Pausing new entries."
            )
        return all_losses

    def record_trade_history(self, ticker: str, side: str, pnl: float):
        """Keep a rolling trade history for circuit breaker logic."""
        if not hasattr(self, 'trade_history'):
            self.trade_history = []
        self.trade_history.append({'ticker': ticker, 'side': side, 'pnl': pnl,
                                    'timestamp': datetime.now().isoformat()})
        self.trade_history = self.trade_history[-50:]   # Keep last 50 trades
