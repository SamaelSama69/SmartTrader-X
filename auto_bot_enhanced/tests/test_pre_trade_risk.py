"""
Tests for Pre-Trade Risk Engine
"""

import sys
import os
import unittest
from datetime import datetime, date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_bot_enhanced.pre_trade_risk import (
    PreTradeRiskEngine,
    RiskCheckResult,
    RiskAction,
    RiskCategory,
    RiskLimits,
    Position,
)


class TestPreTradeRiskEngineInitialization(unittest.TestCase):
    """Test risk engine initialization."""
    
    def test_default_initialization(self):
        """Test default limits are loaded."""
        engine = PreTradeRiskEngine()
        self.assertEqual(engine.limits.max_portfolio_value_cash, 80000)
        self.assertEqual(engine.limits.max_stock_exposure_pct, 0.20)
        self.assertEqual(engine.limits.max_sector_exposure_pct, 0.50)
        self.assertEqual(engine.limits.max_trade_value_cash, 80000)
        self.assertEqual(engine.limits.daily_loss_limit_pct, 0.02)
        self.assertEqual(engine.limits.max_open_positions, 10)
    
    def test_custom_limits(self):
        """Test custom limits."""
        limits = RiskLimits(
            max_portfolio_value_cash=100000,
            max_stock_exposure_pct=0.25,
            max_sector_exposure_pct=0.60,
            max_trade_value_cash=50000,
        )
        engine = PreTradeRiskEngine(limits=limits)
        self.assertEqual(engine.limits.max_portfolio_value_cash, 100000)
        self.assertEqual(engine.limits.max_stock_exposure_pct, 0.25)
        self.assertEqual(engine.limits.max_sector_exposure_pct, 0.60)
        self.assertEqual(engine.limits.max_trade_value_cash, 50000)
    
    def test_initial_capital(self):
        """Test initial capital setting."""
        engine = PreTradeRiskEngine(initial_capital=500000)
        self.assertEqual(engine.initial_capital, 500000)
        self.assertEqual(engine.current_capital, 500000)
        self.assertEqual(engine.peak_capital, 500000)


class TestBasicOrderChecks(unittest.TestCase):
    """Test basic order validation."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_zero_quantity_blocked(self):
        """Test zero quantity is blocked."""
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=0, price=1000, side="BUY"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.FAT_FINGER)
        self.assertEqual(result.allowed_quantity, 0)
    
    def test_negative_quantity_blocked(self):
        """Test negative quantity is blocked."""
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=-10, price=1000, side="BUY"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.FAT_FINGER)
    
    def test_zero_price_blocked(self):
        """Test zero price is blocked."""
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=0, side="BUY"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.FAT_FINGER)
    
    def test_negative_price_blocked(self):
        """Test negative price is blocked."""
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=-100, side="BUY"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.FAT_FINGER)


class TestFatFingerCheck(unittest.TestCase):
    """Test fat-finger price validation."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_price_deviation_blocked(self):
        """Test large price deviation from reference is blocked."""
        result = self.engine.check_order(
            ticker="RELIANCE.NS",
            shares=10,
            price=1200,  # 20% above reference
            side="BUY",
            reference_price=1000,
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.FAT_FINGER)
    
    def test_price_deviation_allowed(self):
        """Test small price deviation is allowed."""
        result = self.engine.check_order(
            ticker="RELIANCE.NS",
            shares=10,
            price=1005,  # 0.5% above reference
            side="BUY",
            reference_price=1000,
        )
        self.assertEqual(result.action, RiskAction.ALLOW)
        self.assertEqual(result.allowed_quantity, 10)
    
    def test_no_reference_price_skips_check(self):
        """Test check is skipped when no reference price provided."""
        result = self.engine.check_order(
            ticker="RELIANCE.NS",
            shares=10,
            price=2000,  # Would be 100% deviation but no reference
            side="BUY",
        )
        self.assertEqual(result.action, RiskAction.ALLOW)


class TestPriceBandCheck(unittest.TestCase):
    """Test price band validation against last close."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_price_outside_band_blocked(self):
        """Test price outside 5% band from last close is blocked."""
        result = self.engine.check_order(
            ticker="RELIANCE.NS",
            shares=10,
            price=1100,  # 10% above last close
            side="BUY",
            last_close=1000,
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.PRICE_BAND)
    
    def test_price_inside_band_allowed(self):
        """Test price within 5% band is allowed."""
        result = self.engine.check_order(
            ticker="RELIANCE.NS",
            shares=10,
            price=1030,  # 3% above last close
            side="BUY",
            last_close=1000,
        )
        self.assertEqual(result.action, RiskAction.ALLOW)


class TestPortfolioCapCheck(unittest.TestCase):
    """Test portfolio aggregate capital cap."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
        # Add some existing cap-eligible positions
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=50, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        self.engine.update_position(
            ticker="TCS.NS", shares=20, price=3000, side="BUY",
            sector="IT", cap_eligible=True
        )
        # Total invested: 50*1000 + 20*3000 = 50000 + 60000 = 110000
        # But cap is 80000, so this should be over cap
    
    def test_portfolio_cap_blocks_new_orders(self):
        """Test new orders blocked when portfolio cap reached."""
        # 50*1000 + 20*3000 = 110000 > 80000 cap
        result = self.engine.check_order(
            ticker="INFY.NS", shares=10, price=1500, side="BUY", sector="IT"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.PORTFOLIO_LIMIT)
    
    def test_portfolio_cap_reduces_quantity(self):
        """Test quantity reduced to fit portfolio cap."""
        # Reset with smaller positions
        engine = PreTradeRiskEngine()
        engine.update_position(
            ticker="RELIANCE.NS", shares=30, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        # Invested: 30000, cap: 80000, room: 50000
        # At 1500/share, max shares = 50000/1500 = 33
        result = engine.check_order(
            ticker="TCS.NS", shares=50, price=1500, side="BUY", sector="IT"
        )
        self.assertEqual(result.action, RiskAction.REDUCE)
        self.assertEqual(result.allowed_quantity, 33)
    
    def test_grandfathered_positions_excluded(self):
        """Test non-cap-eligible positions don't count toward cap."""
        engine = PreTradeRiskEngine()
        # Add grandfathered position (cap_eligible=False)
        engine.update_position(
            ticker="RELIANCE.NS", shares=100, price=1000, side="BUY",
            sector="Energy", cap_eligible=False
        )
        # This position should not count toward 80000 cap
        result = engine.check_order(
            ticker="TCS.NS", shares=10, price=3000, side="BUY", sector="IT"
        )
        self.assertEqual(result.action, RiskAction.ALLOW)  # 30000 < 80000


class TestStockExposureLimit(unittest.TestCase):
    """Test per-stock exposure limit (20% of portfolio cap)."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_stock_limit_blocks(self):
        """Test order blocked when stock limit reached."""
        # Max per stock = 20% of 80000 = 16000
        # Add position at limit
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=16, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        # 16 * 1000 = 16000 = exactly at limit
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.POSITION_LIMIT)
    
    def test_stock_limit_reduces(self):
        """Test order reduced to fit stock limit."""
        # 10 * 1000 = 10000 invested, limit 16000, room 6000
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.REDUCE)
        self.assertEqual(result.allowed_quantity, 6)  # 6000/1000 = 6


class TestSectorExposureLimit(unittest.TestCase):
    """Test per-sector exposure limit (50% of portfolio cap)."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_sector_limit_blocks(self):
        """Test order blocked when sector limit reached."""
        # Max per sector = 50% of 80000 = 40000
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=20, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        self.engine.update_position(
            ticker="ONGC.NS", shares=20, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        # Total Energy = 40000 = at limit
        result = self.engine.check_order(
            ticker="IOC.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.SECTOR_LIMIT)
    
    def test_different_sectors_independent(self):
        """Test different sectors have independent limits."""
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=40, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        # Energy at 40000 (limit), but IT should be independent
        result = self.engine.check_order(
            ticker="TCS.NS", shares=10, price=3000, side="BUY", sector="IT"
        )
        self.assertEqual(result.action, RiskAction.ALLOW)
    
    def test_unknown_sector_no_limit(self):
        """Test UNKNOWN sector has no limit."""
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=100, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        result = self.engine.check_order(
            ticker="TCS.NS", shares=10, price=3000, side="BUY", sector="UNKNOWN"
        )
        self.assertEqual(result.action, RiskAction.ALLOW)


class TestPerTradeCashCap(unittest.TestCase):
    """Test per-trade cash cap."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_trade_cap_reduces(self):
        """Test order reduced to per-trade cash cap."""
        # Max trade = 80000
        # At 1000/share, max 80 shares
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=100, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.REDUCE)
        self.assertEqual(result.allowed_quantity, 80)
    
    def test_trade_cap_blocks_when_combined(self):
        """Test trade cap works with other limits."""
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=70, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        # 70000 invested, portfolio cap 80000, room 10000
        # Per-trade cap 80000 allows 80, but portfolio only allows 10
        result = self.engine.check_order(
            ticker="TCS.NS", shares=50, price=1000, side="BUY", sector="IT"
        )
        self.assertEqual(result.action, RiskAction.REDUCE)
        self.assertEqual(result.allowed_quantity, 10)


class TestMaxOpenPositions(unittest.TestCase):
    """Test maximum open positions limit."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_max_positions_blocks_new(self):
        """Test new positions blocked when max reached."""
        # Add 10 positions (max_open_positions = 10)
        for i in range(10):
            self.engine.update_position(
                ticker=f"STOCK{i}.NS", shares=10, price=1000, side="BUY",
                sector="TEST", cap_eligible=True
            )
        
        result = self.engine.check_order(
            ticker="NEWSTOCK.NS", shares=10, price=1000, side="BUY", sector="TEST"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.MAX_POSITIONS)
    
    def test_existing_position_allows_add(self):
        """Test adding to existing position allowed even at max."""
        for i in range(10):
            self.engine.update_position(
                ticker=f"STOCK{i}.NS", shares=10, price=1000, side="BUY",
                sector="TEST", cap_eligible=True
            )
        
        # Adding to existing position should be allowed
        result = self.engine.check_order(
            ticker="STOCK0.NS", shares=10, price=1000, side="BUY", sector="TEST"
        )
        self.assertEqual(result.action, RiskAction.ALLOW)


class TestDailyLossLimit(unittest.TestCase):
    """Test daily loss limit circuit breaker."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine(initial_capital=100000)
    
    def test_daily_loss_blocks(self):
        """Test orders blocked when daily loss limit hit."""
        # Daily loss limit = 2% of 100000 = 2000
        # Simulate 2500 loss
        self.engine.current_capital = 97500
        self.engine.daily_start_capital = 100000
        
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.DAILY_LOSS_LIMIT)
    
    def test_daily_reset(self):
        """Test daily baseline resets on new day."""
        engine = PreTradeRiskEngine(initial_capital=100000)
        engine.current_capital = 97500
        engine.daily_start_capital = 100000
        engine.last_reset_date = date.today() - timedelta(days=1)
        
        # Trigger reset by checking order
        result = engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        # Should be allowed after reset
        self.assertEqual(result.action, RiskAction.ALLOW)
        self.assertEqual(engine.daily_start_capital, 97500)
        self.assertEqual(engine.last_reset_date, date.today())


class TestDrawdownKillSwitch(unittest.TestCase):
    """Test max drawdown kill switch."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine(initial_capital=100000)
    
    def test_critical_drawdown_kill_switch(self):
        """Test 5% drawdown activates kill switch."""
        # 5% of 100000 = 5000, so capital at 95000
        self.engine.current_capital = 95000
        self.engine.peak_capital = 100000
        
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.KILL_SWITCH)
        self.assertEqual(result.category, RiskCategory.DRAWDOWN_LIMIT)
        self.assertFalse(self.engine._trading_enabled)
    
    def test_max_drawdown_blocks(self):
        """Test configured max drawdown blocks (default 20%)."""
        engine = PreTradeRiskEngine(
            initial_capital=100000,
            limits=RiskLimits(max_drawdown_pct=0.10)  # 10%
        )
        engine.current_capital = 85000  # 15% drawdown
        engine.peak_capital = 100000
        
        result = engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.KILL_SWITCH)
    
    def test_kill_switch_persists(self):
        """Test kill switch persists for subsequent orders."""
        self.engine.current_capital = 95000
        self.engine.peak_capital = 100000
        
        # First order triggers kill switch
        self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        
        # Second order should also be blocked
        result = self.engine.check_order(
            ticker="TCS.NS", shares=10, price=3000, side="BUY", sector="IT"
        )
        self.assertEqual(result.action, RiskAction.KILL_SWITCH)
    
    def test_manual_kill_switch(self):
        """Test manual kill switch activation."""
        result = self.engine.kill_switch("Manual test")
        self.assertEqual(result['status'], 'disabled')
        self.assertFalse(self.engine._trading_enabled)
        
        # Subsequent orders blocked
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.KILL_SWITCH)
    
    def test_enable_after_cooldown(self):
        """Test trading re-enables after cooldown."""
        self.engine.kill_switch("Test")
        self.engine.enable_trading(cooldown_minutes=0)  # Immediate
        
        # Should re-enable immediately
        self.engine._reenable_after = datetime.now() - timedelta(seconds=1)
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.ALLOW)
        self.assertTrue(self.engine._trading_enabled)


class TestConsecutiveLosses(unittest.TestCase):
    """Test consecutive losses circuit breaker."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_consecutive_losses_blocks(self):
        """Test 3 consecutive losses blocks new orders."""
        # Record 3 losing trades
        self.engine.record_trade_outcome(-1000)
        self.engine.record_trade_outcome(-500)
        self.engine.record_trade_outcome(-200)
        
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.BLOCK)
        self.assertEqual(result.category, RiskCategory.CONSECUTIVE_LOSSES)
    
    def test_win_resets_counter(self):
        """Test winning trade resets consecutive loss counter."""
        self.engine.record_trade_outcome(-1000)
        self.engine.record_trade_outcome(-500)
        self.engine.record_trade_outcome(200)  # Win
        self.engine.record_trade_outcome(-100)
        self.engine.record_trade_outcome(-100)
        # Only 2 consecutive losses after win
        
        result = self.engine.check_order(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY", sector="Energy"
        )
        self.assertEqual(result.action, RiskAction.ALLOW)
    
    def test_history_limit(self):
        """Test trade history limited to 50 entries."""
        for i in range(60):
            self.engine.record_trade_outcome(-100)
        
        self.assertEqual(len(self.engine._trade_history), 50)


class TestPositionManagement(unittest.TestCase):
    """Test position management methods."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_update_position(self):
        """Test position update."""
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=100, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        
        positions = self.engine.get_eligible_positions()
        self.assertIn("RELIANCE.NS", positions)
        self.assertEqual(positions["RELIANCE.NS"].shares, 100)
        self.assertEqual(positions["RELIANCE.NS"].entry_price, 1000)
        self.assertEqual(positions["RELIANCE.NS"].side, "LONG")
        self.assertTrue(positions["RELIANCE.NS"].cap_eligible)
    
    def test_remove_position(self):
        """Test position removal."""
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=100, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        self.engine.remove_position("RELIANCE.NS")
        
        positions = self.engine.get_eligible_positions()
        self.assertNotIn("RELIANCE.NS", positions)
    
    def test_sync_positions(self):
        """Test bulk position sync."""
        positions = [
            {'ticker': 'RELIANCE.NS', 'shares': 50, 'entry_price': 1000,
             'signal': 'BUY', 'sector': 'Energy', 'cap_eligible': True},
            {'ticker': 'TCS.NS', 'shares': 20, 'entry_price': 3000,
             'signal': 'BUY', 'sector': 'IT', 'cap_eligible': True},
        ]
        self.engine.sync_positions(positions)
        
        eligible = self.engine.get_eligible_positions()
        self.assertEqual(len(eligible), 2)
        self.assertEqual(eligible['RELIANCE.NS'].shares, 50)
        self.assertEqual(eligible['TCS.NS'].shares, 20)
    
    def test_apply_realized_pnl(self):
        """Test realized P&L updates capital."""
        self.engine.apply_realized_pnl(0.05)  # 5% gain
        self.assertEqual(self.engine.current_capital, 105000)
        self.assertEqual(self.engine.peak_capital, 105000)
        
        self.engine.apply_realized_pnl(-0.10)  # 10% loss
        self.assertEqual(self.engine.current_capital, 94500)
        self.assertEqual(self.engine.peak_capital, 105000)  # Peak unchanged


class TestRiskCheckResult(unittest.TestCase):
    """Test RiskCheckResult properties."""
    
    def test_is_allowed_true(self):
        """Test is_allowed for ALLOW and REDUCE."""
        result_allow = RiskCheckResult(
            action=RiskAction.ALLOW, category=RiskCategory.POSITION_LIMIT,
            message="OK", allowed_quantity=10, original_quantity=10
        )
        result_reduce = RiskCheckResult(
            action=RiskAction.REDUCE, category=RiskCategory.POSITION_LIMIT,
            message="Reduced", allowed_quantity=5, original_quantity=10
        )
        
        self.assertTrue(result_allow.is_allowed)
        self.assertTrue(result_reduce.is_allowed)
    
    def test_is_allowed_false(self):
        """Test is_allowed for BLOCK and KILL_SWITCH."""
        result_block = RiskCheckResult(
            action=RiskAction.BLOCK, category=RiskCategory.POSITION_LIMIT,
            message="Blocked", allowed_quantity=0, original_quantity=10
        )
        result_ks = RiskCheckResult(
            action=RiskAction.KILL_SWITCH, category=RiskCategory.KILL_SWITCH,
            message="Kill", allowed_quantity=0, original_quantity=10
        )
        
        self.assertFalse(result_block.is_allowed)
        self.assertFalse(result_ks.is_allowed)
    
    def test_is_blocked(self):
        """Test is_blocked property."""
        result_block = RiskCheckResult(
            action=RiskAction.BLOCK, category=RiskCategory.POSITION_LIMIT,
            message="Blocked", allowed_quantity=0, original_quantity=10
        )
        result_ks = RiskCheckResult(
            action=RiskAction.KILL_SWITCH, category=RiskCategory.KILL_SWITCH,
            message="Kill", allowed_quantity=0, original_quantity=10
        )
        result_allow = RiskCheckResult(
            action=RiskAction.ALLOW, category=RiskCategory.POSITION_LIMIT,
            message="OK", allowed_quantity=10, original_quantity=10
        )
        
        self.assertTrue(result_block.is_blocked)
        self.assertTrue(result_ks.is_blocked)
        self.assertFalse(result_allow.is_blocked)


class TestGetStatus(unittest.TestCase):
    """Test get_status method."""
    
    def setUp(self):
        self.engine = PreTradeRiskEngine()
    
    def test_status_contains_all_fields(self):
        """Test status dict has all expected fields."""
        self.engine.update_position(
            ticker="RELIANCE.NS", shares=10, price=1000, side="BUY",
            sector="Energy", cap_eligible=True
        )
        
        status = self.engine.get_status()
        
        self.assertIn('trading_enabled', status)
        self.assertIn('kill_switch_reason', status)
        self.assertIn('current_capital', status)
        self.assertIn('peak_capital', status)
        self.assertIn('drawdown_pct', status)
        self.assertIn('daily_pnl', status)
        self.assertIn('open_positions', status)
        self.assertIn('eligible_positions', status)
        self.assertIn('consecutive_losses', status)
        self.assertIn('limits', status)
        
        self.assertEqual(status['open_positions'], 1)
        self.assertEqual(status['eligible_positions'], 1)
        self.assertTrue(status['trading_enabled'])


class TestRiskLimitsFromSettings(unittest.TestCase):
    """Test RiskLimits.from_settings method."""
    
    def test_from_settings(self):
        """Test loading limits from settings."""
        with unittest.mock.patch('auto_bot_enhanced.pre_trade_risk.load_settings') as mock_load:
            mock_load.return_value = {
                'max_portfolio_value_cash': 100000,
                'max_stock_exposure_pct': 0.25,
                'max_sector_exposure_pct': 0.60,
                'max_trade_value_cash': 50000,
                'max_position_pct': 0.15,
                'max_drawdown_pct': 0.15,
            }
            
            limits = RiskLimits.from_settings()
            
            self.assertEqual(limits.max_portfolio_value_cash, 100000)
            self.assertEqual(limits.max_stock_exposure_pct, 0.25)
            self.assertEqual(limits.max_sector_exposure_pct, 0.60)
            self.assertEqual(limits.max_trade_value_cash, 50000)
            self.assertEqual(limits.max_position_pct, 0.15)
            self.assertEqual(limits.max_drawdown_pct, 0.15)


if __name__ == '__main__':
    unittest.main()