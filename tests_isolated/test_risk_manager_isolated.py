#!/usr/bin/env python
"""
ISOLATED TEST SUITE: Risk Manager
=================================
Tests RiskManager class in isolation.
Run: python -m pytest tests_isolated/test_risk_manager_isolated.py -v
"""

import sys
import pytest
from unittest.mock import patch, Mock, MagicMock
from datetime import date, datetime, timedelta

sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')

# Mock config before importing
with patch('utils.risk_manager.INITIAL_CAPITAL', 1000000), \
     patch('utils.risk_manager.MAX_POSITION_PCT', 0.10), \
     patch('utils.risk_manager.MAX_DRAWDOWN_PCT', 0.05), \
     patch('utils.risk_manager.TRANSACTION_COST_BPS', 10):
    from utils.risk_manager import RiskManager


class TestRiskManagerInitialization:
    """Test RiskManager initialization and basic state."""
    
    def test_default_initialization(self):
        """RiskManager initializes with default values."""
        rm = RiskManager()
        
        assert rm.initial_capital == 1000000
        assert rm.current_capital == 1000000
        assert rm.max_position_pct == 0.10
        # Config has MAX_DRAWDOWN_PCT = 0.20 (20%)
        assert rm.max_drawdown_pct == 0.20
        assert rm.daily_loss_limit_pct == 0.02
        assert rm.max_open_positions == 10
        assert rm.max_sector_exposure_pct == 0.50
        assert rm.max_stock_exposure_pct == 0.20
        assert rm.max_portfolio_value_cash == 80000
        assert rm.trading_enabled is True
        assert rm.peak_capital == 1000000
        assert len(rm.open_positions) == 0
        assert len(rm.trade_history) == 0
    
    def test_custom_initial_capital(self):
        """RiskManager accepts custom initial capital."""
        rm = RiskManager(initial_capital=500000)
        
        assert rm.initial_capital == 500000
        assert rm.current_capital == 500000
        assert rm.peak_capital == 500000


class TestSyncWithManager:
    """Test sync_with_manager method."""
    
    def test_sync_updates_positions(self):
        """Sync updates open_positions from paper manager data."""
        rm = RiskManager()
        
        paper_positions = [
            {'ticker': 'TCS.NS', 'shares': 100, 'entry_price': 3500, 'signal': 'BUY', 'sector': 'IT'},
            {'ticker': 'HDFCBANK.NS', 'shares': 50, 'entry_price': 1600, 'signal': 'BUY', 'sector': 'Banking'},
        ]
        
        rm.sync_with_manager(paper_positions)
        
        assert len(rm.open_positions) == 2
        assert rm.open_positions['TCS.NS']['shares'] == 100
        assert rm.open_positions['TCS.NS']['entry_price'] == 3500
        assert rm.open_positions['TCS.NS']['side'] == 'BUY'
        assert rm.open_positions['TCS.NS']['sector'] == 'IT'
        assert rm.open_positions['HDFCBANK.NS']['sector'] == 'Banking'
    
    def test_sync_recalculates_capital(self):
        """Sync recalculates current capital based on invested amount."""
        rm = RiskManager()
        
        paper_positions = [
            {'ticker': 'TCS.NS', 'shares': 100, 'entry_price': 3500, 'signal': 'BUY'},
        ]
        # Invested = 100 * 3500 = 350,000
        # Current capital = 1,000,000 - 350,000 = 650,000
        
        rm.sync_with_manager(paper_positions)
        
        assert rm.current_capital == 650000


class TestCheckTrade:
    """Test check_trade method - core risk validation."""
    
    def test_allows_valid_trade(self):
        """Allows trade within all limits."""
        rm = RiskManager()
        
        # At price 800, 20 shares = 16,000 — exactly the 20% stock slice of
        # the ₹80,000 total auto-bot investment.
        result = rm.check_trade('TCS.NS', 20, 800, 'IT')
        
        assert result['allowed'] is True
        assert result['adjusted_shares'] == 20
        assert result['reason'] == ''
    
    def test_blocks_trading_when_disabled(self):
        """Blocks trade when kill switch is active."""
        rm = RiskManager()
        rm.trading_enabled = False
        
        result = rm.check_trade('TCS.NS', 100, 3500, 'IT')
        
        assert result['allowed'] is False
        assert 'disabled' in result['reason'].lower()
    
    def test_blocks_exceeding_max_positions(self):
        """Blocks new trade when max positions reached."""
        rm = RiskManager()
        
        # Fill up to max positions (10)
        for i in range(10):
            ticker = f'STOCK{i}.NS'
            rm.open_positions[ticker] = {'shares': 10, 'entry_price': 1000, 'side': 'LONG', 'sector': 'IT'}
        
        result = rm.check_trade('NEW.NS', 100, 1000, 'IT')
        
        assert result['allowed'] is False
        assert 'max positions' in result['reason'].lower()
    
    def test_allows_existing_position_even_at_max(self):
        """Allows trade for ticker already in open positions."""
        rm = RiskManager()
        
        # Ten small positions (3 shares each = ₹30,000 total, all IT) stay under
        # the ₹40,000 sector slice and the ₹80,000 portfolio cap.
        for i in range(10):
            rm.open_positions[f'STOCK{i}.NS'] = {'shares': 3, 'entry_price': 1000, 'side': 'LONG', 'sector': 'IT', 'cap_eligible': True}
        
        # Adding to an existing position is allowed (no new ticker/position count).
        result = rm.check_trade('STOCK0.NS', 5, 1000, 'IT')
        
        assert result['allowed'] is True
        assert result['adjusted_shares'] == 5
    
    def test_enforces_sector_exposure_limit(self):
        """Enforces the 50% sector exposure limit (correlation guard)."""
        rm = RiskManager()
        rm.current_capital = 1000000
        
        # Existing IT position worth 30,000 (of the 40,000 sector slice).
        rm.open_positions['TCS.NS'] = {'shares': 30, 'entry_price': 1000, 'side': 'LONG', 'sector': 'IT', 'cap_eligible': True}
        
        # Try to add another IT position worth 200,000.
        # Portfolio slice: 80,000 - 30,000 = 50,000 -> 50 shares
        # Stock slice:     16,000 -> 16 shares
        # Sector slice:    40,000 - 30,000 = 10,000 -> 10 shares (binding)
        result = rm.check_trade('INFY.NS', 200, 1000, 'IT')
        
        assert result['allowed'] is True
        assert result['adjusted_shares'] == 10
        assert 'sector' in result['reason'].lower()
    
    def test_blocks_when_sector_limit_exceeded_no_room(self):
        """Blocks trade when the sector limit is fully used."""
        rm = RiskManager()
        rm.current_capital = 1000000
        
        # Add IT position at the 50% sector limit (40,000 of 80,000).
        rm.open_positions['TCS.NS'] = {'shares': 40, 'entry_price': 1000, 'side': 'LONG', 'sector': 'IT', 'cap_eligible': True}
        
        result = rm.check_trade('INFY.NS', 10, 1000, 'IT')
        
        assert result['allowed'] is False
        assert 'sector' in result['reason'].lower()
        assert 'limit reached' in result['reason'].lower()
    
    def test_enforces_stock_exposure_limit(self):
        """Enforces the 20% per-stock slice of the total investment."""
        rm = RiskManager()
        rm.current_capital = 1000000
        # Max stock value = 20% of 80,000 = 16,000 -> 16 shares at ₹1,000.
        
        result = rm.check_trade('TCS.NS', 200, 1000, 'IT')
        
        assert result['allowed'] is True
        assert result['adjusted_shares'] == 16
        assert 'stock' in result['reason'].lower()

    def test_enforces_per_trade_cash_cap(self):
        """Caps shares so a single trade never exceeds the cash limit."""
        # Isolate the per-trade cap by raising the portfolio/stock/sector limits.
        rm = RiskManager(
            max_trade_value_cash=80000,
            max_portfolio_value_cash=10_000_000,
            max_stock_exposure_pct=1.0,
            max_sector_exposure_pct=1.0,
        )
        rm.current_capital = 1000000

        result = rm.check_trade('TCS.NS', 200, 1000, 'IT')

        assert result['allowed'] is True
        assert result['adjusted_shares'] == 80  # 80,000 / 1,000
        assert 'cash' in result['reason'].lower()

    def test_enforces_total_portfolio_cap(self):
        """The sum of new bot positions never exceeds the portfolio cap."""
        rm = RiskManager(max_stock_exposure_pct=1.0, max_sector_exposure_pct=1.0)
        rm.record_trade('A.NS', 30, 1000, 'BUY', 'IT')
        rm.record_trade('B.NS', 40, 1000, 'BUY', 'BANKING')
        # 70,000 invested of 80,000; only 10,000 (10 shares) of room remains.

        result = rm.check_trade('C.NS', 100, 1000, 'FMCG')

        assert result['allowed'] is True
        assert result['adjusted_shares'] == 10
        assert 'portfolio' in result['reason'].lower()

    def test_grandfathered_positions_do_not_count(self):
        """Positions without the cap_eligible marker are ignored by the cap."""
        rm = RiskManager(max_stock_exposure_pct=1.0, max_sector_exposure_pct=1.0)
        rm.open_positions['OLD.NS'] = {
            'shares': 100, 'entry_price': 1000, 'side': 'LONG',
            'sector': 'IT', 'cap_eligible': False,
        }

        result = rm.check_trade('NEW.NS', 50, 1000, 'IT')

        assert result['allowed'] is True
        assert result['adjusted_shares'] == 50

    def test_runtime_settings_override_cap(self, monkeypatch):
        """Dashboard overrides are applied on the next check_trade call."""
        rm = RiskManager()
        monkeypatch.setattr(
            'utils.risk_manager.load_settings',
            lambda: {
                'max_trade_value_cash': 80000,
                'max_portfolio_value_cash': 80000,
                'max_stock_exposure_pct': 1.0,
                'max_sector_exposure_pct': 1.0,
            },
        )

        result = rm.check_trade('TCS.NS', 100, 1000, 'IT')

        # Portfolio cap (80,000) is now the only binding constraint.
        assert result['adjusted_shares'] == 80
    
    def test_enforces_daily_loss_limit(self):
        """Enforces daily loss limit."""
        rm = RiskManager()
        rm.daily_start_capital = 1000000
        rm.current_capital = 970000  # 3% loss (exceeds 2% limit)
        
        result = rm.check_trade('TCS.NS', 100, 1000, 'IT')
        
        assert result['allowed'] is False
        assert 'daily loss limit' in result['reason'].lower()
    
    def test_daily_reset(self):
        """Daily loss limit resets on new day."""
        rm = RiskManager()
        
        # Simulate previous day with large loss
        rm.daily_start_capital = 1000000
        rm.current_capital = 970000  # 3% loss
        rm.last_reset_date = date.today() - timedelta(days=1)
        
        # Check trade on new day - should reset
        result = rm.check_trade('TCS.NS', 100, 1000, 'IT')
        
        # Daily reset should happen, so trade allowed
        assert result['allowed'] is True
        assert rm.last_reset_date == date.today()


class TestRecordTrade:
    """Test record_trade method."""
    
    def test_record_buy_trade(self):
        """Records BUY trade correctly."""
        rm = RiskManager()
        
        rm.record_trade('TCS.NS', 100, 3500, 'BUY', 'IT')
        
        assert 'TCS.NS' in rm.open_positions
        assert rm.open_positions['TCS.NS']['shares'] == 100
        assert rm.open_positions['TCS.NS']['entry_price'] == 3500
        assert rm.open_positions['TCS.NS']['side'] == 'LONG'
        assert rm.open_positions['TCS.NS']['sector'] == 'IT'
        # Opening a position converts cash to holdings; equity is unchanged.
        assert rm.current_capital == 1000000
    
    def test_record_short_trade(self):
        """Records SHORT trade correctly."""
        rm = RiskManager()
        
        rm.record_trade('TCS.NS', 100, 3500, 'SHORT', 'IT')
        
        assert 'TCS.NS' in rm.open_positions
        assert rm.open_positions['TCS.NS']['side'] == 'SHORT'
    
    def test_record_sell_closes_position(self):
        """SELL removes position from open_positions."""
        rm = RiskManager()
        rm.open_positions['TCS.NS'] = {'shares': 100, 'entry_price': 3500, 'side': 'LONG', 'sector': 'IT'}
        
        rm.record_trade('TCS.NS', 100, 3600, 'SELL', 'IT')
        
        assert 'TCS.NS' not in rm.open_positions
        # Closing a position converts holdings back to cash; equity is unchanged.
        assert rm.current_capital == 1000000
    
    def test_updates_peak_capital(self):
        """Updates peak capital when new high reached."""
        rm = RiskManager()
        rm.current_capital = 1100000  # Profit
        
        rm.record_trade('TCS.NS', 100, 3600, 'SELL', 'IT')
        
        assert rm.peak_capital == 1100000


class TestDrawdownStats:
    """Test drawdown calculation methods."""
    
    def test_get_drawdown_stats_healthy(self):
        """Returns HEALTHY when no drawdown."""
        rm = RiskManager()
        rm.current_capital = 1000000
        rm.peak_capital = 1000000
        
        stats = rm.get_drawdown_stats()
        
        assert stats['drawdown_pct'] == 0.0
        assert stats['status'] == 'HEALTHY'
    
    def test_get_drawdown_stats_warning(self):
        """Returns WARNING when drawdown > 3%."""
        rm = RiskManager()
        rm.current_capital = 965000  # 3.5% drawdown
        rm.peak_capital = 1000000
        
        stats = rm.get_drawdown_stats()
        
        # Use approximate comparison for floating point
        assert abs(stats['drawdown_pct'] - 3.5) < 0.001
        assert stats['status'] == 'WARNING'
    
    def test_get_drawdown_stats_critical(self):
        """Returns CRITICAL when drawdown > 5%."""
        rm = RiskManager()
        rm.current_capital = 940000  # 6% drawdown
        rm.peak_capital = 1000000
        
        stats = rm.get_drawdown_stats()
        
        assert stats['drawdown_pct'] == 6.0
        assert stats['status'] == 'CRITICAL'
    
    def test_check_drawdown_halt_at_5_pct(self):
        """Trading halts at 5% drawdown (user requested hard limit)."""
        rm = RiskManager()
        rm.current_capital = 940000  # 6% drawdown
        rm.peak_capital = 1000000
        
        result = rm.check_drawdown()
        
        assert result['allowed'] is False
        assert result['drawdown_pct'] == 6.0
        assert 'CRITICAL DRAWDOWN' in result['reason']
        assert rm.trading_enabled is False
    
    def test_check_drawdown_halt_at_max_drawdown(self):
        """Trading halts when max_drawdown_pct exceeded."""
        rm = RiskManager()
        # Use 4.5% drawdown - exceeds 4% max but below 5% hard limit
        rm.current_capital = 955000  # 4.5% drawdown
        rm.peak_capital = 1000000
        rm.max_drawdown_pct = 0.04  # 4% max
        
        result = rm.check_drawdown()
        
        assert result['allowed'] is False
        # Since 4.5% > 4% max_drawdown but < 5% hard limit, should get max drawdown message
        assert 'Max drawdown' in result['reason']
        assert rm.trading_enabled is False


class TestKillSwitch:
    """Test kill switch functionality."""
    
    def test_kill_switch_disables_trading(self):
        """Kill switch disables trading and returns open positions."""
        rm = RiskManager()
        rm.open_positions = {'TCS.NS': {}, 'INFY.NS': {}}
        
        result = rm.kill_switch()
        
        assert rm.trading_enabled is False
        assert result['status'] == 'disabled'
        assert 'TCS.NS' in result['open_positions']
        assert 'INFY.NS' in result['open_positions']
    
    def test_enable_trading_schedules_reenable(self):
        """enable_trading schedules re-enable after cooldown."""
        rm = RiskManager()
        rm.trading_enabled = False
        
        rm.enable_trading(cooldown_minutes=30)
        
        assert hasattr(rm, '_reenable_after')
        assert rm._reenable_after > datetime.now()
    
    def test_is_trading_enabled_auto_unblocks(self):
        """is_trading_enabled unblocks after cooldown expires."""
        rm = RiskManager()
        rm.trading_enabled = False
        rm._reenable_after = datetime.now() - timedelta(minutes=1)  # Already expired
        rm.current_capital = 1000000
        
        result = rm.is_trading_enabled()
        
        assert result is True
        assert rm.trading_enabled is True
        assert rm.daily_start_capital == 1000000


class TestVIXRiskMultiplier:
    """Test vix_risk_multiplier static method."""
    
    def test_complacency_vix(self):
        """VIX < 13 returns 0.80 (complacency)."""
        assert RiskManager.vix_risk_multiplier(10) == 0.80
        assert RiskManager.vix_risk_multiplier(12) == 0.80
    
    def test_normal_vix(self):
        """VIX 13-20 returns 1.00 (normal)."""
        assert RiskManager.vix_risk_multiplier(13) == 1.00
        assert RiskManager.vix_risk_multiplier(15) == 1.00
        assert RiskManager.vix_risk_multiplier(20) == 1.00
    
    def test_fear_vix(self):
        """VIX 20-30 returns 0.60 (fear)."""
        assert RiskManager.vix_risk_multiplier(21) == 0.60
        assert RiskManager.vix_risk_multiplier(25) == 0.60
        assert RiskManager.vix_risk_multiplier(30) == 0.60
    
    def test_crisis_vix(self):
        """VIX > 30 returns 0.30 (crisis)."""
        assert RiskManager.vix_risk_multiplier(31) == 0.30
        assert RiskManager.vix_risk_multiplier(50) == 0.30
    
    def test_invalid_vix_returns_normal(self):
        """Invalid/zero VIX returns 1.0 (normal)."""
        assert RiskManager.vix_risk_multiplier(None) == 1.0
        assert RiskManager.vix_risk_multiplier(0) == 1.0
        assert RiskManager.vix_risk_multiplier(-5) == 1.0


class TestKellyPositionSizing:
    """Test Kelly position sizing methods."""
    
    def test_size_position_kelly_basic(self):
        """Basic Kelly sizing with default parameters."""
        rm = RiskManager()
        
        # Win rate 55%, avg win 10%, avg loss 5%, confidence 80%
        # b = 0.10/0.05 = 2
        # kelly_f = (0.55*2 - 0.45) / 2 = (1.1 - 0.45) / 2 = 0.325
        # half_kelly = 0.325 * 0.5 * 0.8 = 0.13
        # Capped at max_position_pct (0.10)
        # Position = 1,000,000 * 0.10 / 100 = 1000 shares
        shares = rm.size_position_kelly(price=100, confidence=0.8)
        
        assert shares == 1000
    
    def test_size_position_kelly_with_vix(self):
        """Kelly sizing applies VIX multiplier."""
        rm = RiskManager()
        
        # Normal VIX (15) = 1.0 multiplier
        shares_normal = rm.size_position_kelly(price=100, confidence=0.8, vix=15)
        
        # Crisis VIX (40) = 0.3 multiplier
        shares_crisis = rm.size_position_kelly(price=100, confidence=0.8, vix=40)
        
        assert shares_crisis < shares_normal
        # Note: min position_pct is 0.01 (1%), so crisis won't reduce below that
        # But it should still be less than normal
    
    def test_size_position_kelly_zero_price(self):
        """Returns 0 for zero/negative price."""
        rm = RiskManager()
        
        assert rm.size_position_kelly(price=0, confidence=0.8) == 0
        assert rm.size_position_kelly(price=-100, confidence=0.8) == 0
    
    def test_size_position_kelly_nan_confidence(self):
        """Handles NaN confidence gracefully - defaults to 0 confidence."""
        rm = RiskManager()
        
        import math
        shares = rm.size_position_kelly(price=100, confidence=float('nan'))
        
        # NaN confidence is treated as 0, but minimum 1% position still applies
        # So shares = 1,000,000 * 0.01 / 100 = 1000
        assert shares > 0  # Minimum position enforced
    
    def test_size_position_kelly_minimum_position(self):
        """Ensures minimum 1 share for high conviction with small capital."""
        rm = RiskManager(initial_capital=10000)  # Small account
        
        # High confidence should get at least 1 share if capital >= price
        shares = rm.size_position_kelly(price=100, confidence=0.7)
        
        assert shares >= 1
    
    def test_size_position_dynamic_with_perf_stats(self):
        """Dynamic sizing uses actual performance stats."""
        rm = RiskManager()
        
        perf_stats = {
            'win_rate': 0.65,
            'avg_return': 0.15,
            'avg_loss': 0.04
        }
        
        shares = rm.size_position_dynamic(price=100, confidence=0.8, perf_stats=perf_stats)
        
        assert shares > 0
    
    def test_size_position_dynamic_fallback(self):
        """Dynamic sizing falls back to defaults without perf stats."""
        rm = RiskManager()
        
        shares = rm.size_position_dynamic(price=100, confidence=0.8, perf_stats=None)
        
        # Should use default win_rate=0.55, avg_win=0.10, avg_loss=0.05
        assert shares > 0


class TestCircuitBreaker:
    """Test consecutive losses circuit breaker."""
    
    def test_no_break_with_insufficient_history(self):
        """No circuit break with less than max_consecutive trades."""
        rm = RiskManager()
        rm.trade_history = [{'pnl': -100}, {'pnl': -200}]  # Only 2 trades
        
        result = rm.check_consecutive_losses(max_consecutive=3)
        
        assert result is False
    
    def test_no_break_with_mixed_results(self):
        """No circuit break if recent trades not all losses."""
        rm = RiskManager()
        rm.trade_history = [
            {'pnl': -100}, {'pnl': 50}, {'pnl': -200}  # Not all losses
        ]
        
        result = rm.check_consecutive_losses(max_consecutive=3)
        
        assert result is False
    
    def test_break_on_consecutive_losses(self):
        """Circuit breaker triggers on consecutive losses."""
        rm = RiskManager()
        rm.trade_history = [
            {'pnl': -100}, {'pnl': -200}, {'pnl': -50}  # 3 consecutive losses
        ]
        
        result = rm.check_consecutive_losses(max_consecutive=3)
        
        assert result is True
    
    def test_record_trade_history(self):
        """Records trade history for circuit breaker."""
        rm = RiskManager()
        
        rm.record_trade_history('TCS.NS', 'BUY', -100)
        rm.record_trade_history('INFY.NS', 'SELL', 50)
        
        assert len(rm.trade_history) == 2
        assert rm.trade_history[0]['ticker'] == 'TCS.NS'
        assert rm.trade_history[0]['pnl'] == -100
        assert rm.trade_history[1]['pnl'] == 50
    
    def test_trade_history_limited_to_50(self):
        """Trade history keeps only last 50 trades."""
        rm = RiskManager()
        
        for i in range(60):
            rm.record_trade_history(f'STOCK{i}.NS', 'BUY', 100)
        
        assert len(rm.trade_history) == 50
        assert rm.trade_history[0]['ticker'] == 'STOCK10.NS'  # First 10 dropped


# ============================================================
# RUN SUMMARY
# ============================================================
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])