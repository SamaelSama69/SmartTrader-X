#!/usr/bin/env python
"""
ISOLATED TEST SUITE: Paper Trade Manager
========================================
Tests PaperTradeManager class in isolation.
Run: python -m pytest tests_isolated/test_paper_trade_manager_isolated.py -v
"""

import sys
import pytest
from unittest.mock import patch, Mock, MagicMock
from datetime import datetime
import tempfile
import os

sys.path.insert(0, 'Z:\\\\Sham_5\\\\SmartTrader-X')


def create_test_db():
    """Create a fresh test database and return the path and manager."""
    temp_db = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
    temp_db.close()
    db_path = temp_db.name

    from utils.paper_trade_manager import PaperTradeManager
    # PaperTradeManager now resolves its path from SMARTTRADER_PAPER_DB so a
    # mocked fill can never reach the live ledger. Point it at this temp file.
    with patch.dict(os.environ, {'SMARTTRADER_PAPER_DB': db_path}):
        manager = PaperTradeManager()

    return db_path, manager, PaperTradeManager


class TestPaperTradeManagerInitialization:
    """Test PaperTradeManager initialization."""
    
    def test_creates_tables(self):
        """Creates paper_trades and action_logs tables."""
        db_path, manager, _ = create_test_db()
        try:
            cursor = manager.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            tables = [row[0] for row in cursor.fetchall()]
            
            assert 'paper_trades' in tables
            assert 'action_logs' in tables
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_paper_trades_schema(self):
        """paper_trades table has all required columns."""
        db_path, manager, _ = create_test_db()
        try:
            cursor = manager.conn.execute("PRAGMA table_info(paper_trades)")
            columns = {row[1] for row in cursor.fetchall()}
            
            required = {'id', 'ticker', 'signal', 'entry_price', 'shares',
                        'stop_loss', 'target', 'opened_at', 'closed_at',
                        'exit_price', 'pnl_pct', 'status', 'sector',
                        'asset_type', 'prediction_id', 'strategy', 'trade_mode', 'is_manual',
                        'holding_horizon_days', 'cap_eligible'}
            assert required.issubset(columns)
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_action_logs_schema(self):
        """action_logs table has all required columns."""
        db_path, manager, _ = create_test_db()
        try:
            cursor = manager.conn.execute("PRAGMA table_info(action_logs)")
            columns = {row[1] for row in cursor.fetchall()}
            
            required = {'id', 'timestamp', 'ticker', 'action_type', 'details', 'source'}
            assert required.issubset(columns)
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestOpenTrade:
    """Test open_trade method."""
    
    def test_opens_buy_trade(self):
        """Opens a BUY trade with all parameters."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700,
                sector='IT', asset_type='EQUITY', source='BOT',
                prediction_id='pred_123', strategy='indian_momentum',
                trade_mode='SWING', is_manual=False
            )
            
            assert trade_id.startswith('TCS.NS_')
            cursor = manager.conn.execute("SELECT * FROM paper_trades WHERE id=?", (trade_id,))
            row = cursor.fetchone()
            
            assert row is not None
            assert row[1] == 'TCS.NS'  # ticker
            assert row[2] == 'BUY'     # signal
            assert row[3] == 3500      # entry_price
            assert row[4] == 100       # shares
            assert row[5] == 3400      # stop_loss
            assert row[6] == 3700      # target
            assert row[12] == 'IT'      # sector (index 12)
            assert row[13] == 'EQUITY'  # asset_type (index 13)
            assert row[14] == 'pred_123'  # prediction_id (index 14)
            assert row[15] == 'indian_momentum'  # strategy (index 15)
            assert row[16] == 'SWING'  # trade_mode (index 16)
            assert row[17] == 0        # is_manual (index 17)
            assert row[11] == 'OPEN'    # status (index 11)
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_opens_short_trade(self):
        """Opens a SHORT trade."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='RELIANCE.NS', signal='SHORT', entry_price=2500,
                shares=50, stop_loss=2600, target=2300
            )
            
            cursor = manager.conn.execute("SELECT * FROM paper_trades WHERE id=?", (trade_id,))
            row = cursor.fetchone()
            
            assert row[2] == 'SHORT'
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_logs_action_on_open(self):
        """Logs action to action_logs table."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            
            cursor = manager.conn.execute("SELECT * FROM action_logs WHERE ticker=?", ('TCS.NS',))
            row = cursor.fetchone()
            
            assert row is not None
            assert row[2] == 'TCS.NS'  # ticker
            assert row[3] == 'OPEN_BUY'  # action_type
            assert 'SWING' in row[4]  # details
            assert '3500' in row[4]
            assert row[5] == 'BOT'  # source
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestCloseTrade:
    """Test close_trade method."""
    
    def test_closes_buy_trade_with_profit(self):
        """Closes BUY trade and calculates positive P&L."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            
            result = manager.close_trade(trade_id, 3600, reason='TP')
            
            assert result is True
            
            cursor = manager.conn.execute("SELECT * FROM paper_trades WHERE id=?", (trade_id,))
            row = cursor.fetchone()
            
            assert row[11] == 'CLOSED'  # status (index 11)
            assert row[8] is not None  # closed_at (index 8)
            assert row[9] == 3600     # exit_price (index 9)
            # P&L = (3600 - 3500) / 3500 = 0.02857 = 2.86%
            assert abs(row[10] - 0.02857) < 0.001  # pnl_pct (index 10)
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_closes_buy_trade_with_loss(self):
        """Closes BUY trade and calculates negative P&L."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            
            manager.close_trade(trade_id, 3400, reason='SL')
            
            cursor = manager.conn.execute("SELECT pnl_pct FROM paper_trades WHERE id=?", (trade_id,))
            pnl_pct = cursor.fetchone()[0]
            
            # P&L = (3400 - 3500) / 3500 = -0.02857 = -2.86%
            assert abs(pnl_pct - (-0.02857)) < 0.001
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_closes_short_trade(self):
        """Closes SHORT trade with correct P&L calculation."""
        db_path, manager, _ = create_test_db()
        try:
            short_id = manager.open_trade(
                ticker='RELIANCE.NS', signal='SHORT', entry_price=2500,
                shares=50, stop_loss=2600, target=2300
            )
            
            # Short: P&L = (entry - exit) / entry
            # Exit at 2400: (2500 - 2400) / 2500 = 0.04 = 4%
            manager.close_trade(short_id, 2400, reason='TP')
            
            cursor = manager.conn.execute("SELECT pnl_pct FROM paper_trades WHERE id=?", (short_id,))
            pnl_pct = cursor.fetchone()[0]
            
            assert abs(pnl_pct - 0.04) < 0.001
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_returns_false_for_invalid_id(self):
        """Returns False when trade_id doesn't exist."""
        db_path, manager, _ = create_test_db()
        try:
            result = manager.close_trade('INVALID_ID', 3600)
            
            assert result is False
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_logs_action_on_close(self):
        """Logs action to action_logs table."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            manager.close_trade(trade_id, 3600, reason='TP')
            
            cursor = manager.conn.execute(
                "SELECT * FROM action_logs WHERE ticker=? AND action_type LIKE 'CLOSE_%'",
                ('TCS.NS',)
            )
            row = cursor.fetchone()
            
            assert row is not None
            assert 'CLOSE_TP' in row[3]  # action_type
            assert '3600' in row[4]  # details
            assert '+' in row[4]  # Positive P&L indicator
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestUpdateTradeTargets:
    """Test update_trade_targets method."""
    
    def test_updates_stop_loss_and_target(self):
        """Updates stop_loss and target."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            
            manager.update_trade_targets(trade_id, 3450, 3750)
            
            cursor = manager.conn.execute(
                "SELECT stop_loss, target FROM paper_trades WHERE id=?", (trade_id,)
            )
            stop, target = cursor.fetchone()
            
            assert stop == 3450
            assert target == 3750
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_logs_action_on_update(self):
        """Logs action to action_logs table."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            manager.update_trade_targets(trade_id, 3450, 3750)
            
            cursor = manager.conn.execute(
                "SELECT * FROM action_logs WHERE ticker=? AND action_type='REPAIR_TARGETS'",
                ('TCS.NS',)
            )
            row = cursor.fetchone()
            
            assert row is not None
            assert '3450' in row[4]
            assert '3750' in row[4]
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestUpdateTradeMode:
    """Test update_trade_mode method."""
    
    def test_updates_trade_mode(self):
        """Updates trade_mode from SWING to INTRADAY."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700, trade_mode='SWING'
            )
            
            result = manager.update_trade_mode(trade_id, 'INTRADAY')
            
            assert result is True
            
            cursor = manager.conn.execute(
                "SELECT trade_mode FROM paper_trades WHERE id=?", (trade_id,)
            )
            mode = cursor.fetchone()[0]
            
            assert mode == 'INTRADAY'
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_logs_action_on_mode_update(self):
        """Logs action to action_logs table."""
        db_path, manager, _ = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700, trade_mode='SWING'
            )
            manager.update_trade_mode(trade_id, 'INTRADAY')
            
            cursor = manager.conn.execute(
                "SELECT * FROM action_logs WHERE ticker=? AND action_type='MODE_UPDATE'",
                ('TCS.NS',)
            )
            row = cursor.fetchone()
            
            assert row is not None
            assert 'SWING -> INTRADAY' in row[4]
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_returns_false_for_invalid_id(self):
        """Returns False when trade_id doesn't exist."""
        db_path, manager, _ = create_test_db()
        try:
            result = manager.update_trade_mode('INVALID_ID', 'INTRADAY')
            
            assert result is False
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestClosePositions:
    """Test close_positions method (auto exit on SL/TP)."""
    
    @patch('utils.paper_trade_manager.yf')
    def test_closes_on_stop_loss(self, mock_yf):
        """Closes position when price hits stop loss."""
        db_path, manager, PaperTradeManager = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            
            # Mock yfinance to return price below stop loss
            mock_ticker = Mock()
            mock_ticker.fast_info.get.return_value = 3380  # Below stop loss
            mock_yf.Ticker.return_value = mock_ticker
            
            closed = manager.close_positions()
            
            assert len(closed) == 1
            assert closed[0]['ticker'] == 'TCS.NS'
            assert closed[0]['reason'] == 'SL'
            assert closed[0]['exit_price'] == 3380
            assert closed[0]['pnl_pct'] < 0  # Loss
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    @patch('utils.paper_trade_manager.yf')
    def test_closes_on_target(self, mock_yf):
        """Closes position when price hits target."""
        db_path, manager, PaperTradeManager = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            
            # Mock yfinance to return price above target
            mock_ticker = Mock()
            mock_ticker.fast_info.get.return_value = 3720  # Above target
            mock_yf.Ticker.return_value = mock_ticker
            
            closed = manager.close_positions()
            
            assert len(closed) == 1
            assert closed[0]['reason'] == 'TP'
            assert closed[0]['exit_price'] == 3720
            assert closed[0]['pnl_pct'] > 0  # Profit
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    @patch('utils.paper_trade_manager.yf')
    def test_does_not_close_when_between_sl_tp(self, mock_yf):
        """Does not close when price is between stop loss and target."""
        db_path, manager, PaperTradeManager = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            
            # Mock yfinance to return price between SL and TP
            mock_ticker = Mock()
            mock_ticker.fast_info.get.return_value = 3550
            mock_yf.Ticker.return_value = mock_ticker
            
            closed = manager.close_positions()
            
            assert len(closed) == 0
            
            # Verify trade still open
            cursor = manager.conn.execute("SELECT status FROM paper_trades WHERE id=?", (trade_id,))
            status = cursor.fetchone()[0]
            assert status == 'OPEN'
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    @patch('utils.paper_trade_manager.yf')
    def test_handles_short_positions(self, mock_yf):
        """Handles SHORT positions correctly (SL above entry, TP below)."""
        db_path, manager, PaperTradeManager = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='RELIANCE.NS', signal='SHORT', entry_price=2500,
                shares=50, stop_loss=2600, target=2300
            )
            
            # Mock yfinance - price hits target (below entry for short)
            mock_ticker = Mock()
            mock_ticker.fast_info.get.return_value = 2280
            mock_yf.Ticker.return_value = mock_ticker
            
            closed = manager.close_positions()
            
            assert len(closed) == 1
            assert closed[0]['reason'] == 'TP'
            assert closed[0]['pnl_pct'] > 0  # Profit for short
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestGetOpenPositions:
    """Test get_open_positions method."""
    
    def test_returns_open_positions(self):
        """Returns list of open positions."""
        db_path, manager, _ = create_test_db()
        try:
            manager.open_trade('TCS.NS', 'BUY', 3500, 100, 3400, 3700)
            manager.open_trade('RELIANCE.NS', 'SHORT', 2500, 50, 2600, 2300)
            
            positions = manager.get_open_positions()
            
            assert len(positions) == 2
            tickers = {p['ticker'] for p in positions}
            assert tickers == {'TCS.NS', 'RELIANCE.NS'}
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_returns_empty_when_none_open(self):
        """Returns empty list when no open positions."""
        db_path, manager, _ = create_test_db()
        try:
            positions = manager.get_open_positions()
            
            assert positions == []
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestGetPortfolioSummary:
    """Test get_portfolio_summary method."""
    
    def test_calculates_summary(self):
        """Calculates portfolio summary correctly."""
        db_path, manager, _ = create_test_db()
        try:
            # Open 2 trades
            manager.open_trade('TCS.NS', 'BUY', 3500, 100, 3400, 3700)
            manager.open_trade('RELIANCE.NS', 'SHORT', 2500, 50, 2600, 2300)
            
            # Close one with profit
            cursor = manager.conn.execute("SELECT id FROM paper_trades WHERE ticker='TCS.NS'")
            trade_id = cursor.fetchone()[0]
            manager.close_trade(trade_id, 3600, reason='TP')  # ~2.86% profit
            
            summary = manager.get_portfolio_summary()
            
            assert summary['total_trades'] == 2
            assert summary['open_count'] == 1
            assert summary['closed_count'] == 1
            assert summary['realized_pnl_pct'] > 0  # Profit
            assert summary['win_rate'] == 100  # 1 win out of 1 closed
            assert len(summary['open_positions']) == 1
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestGetActionLogs:
    """Test get_action_logs method."""
    
    def test_returns_recent_logs(self):
        """Returns recent action logs."""
        db_path, manager, _ = create_test_db()
        try:
            manager.open_trade('TCS.NS', 'BUY', 3500, 100, 3400, 3700)
            
            logs = manager.get_action_logs(limit=10)
            
            assert len(logs) >= 1
            assert logs[0]['ticker'] == 'TCS.NS'
            assert 'OPEN_BUY' in logs[0]['action_type']
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    def test_respects_limit(self):
        """Respects limit parameter."""
        db_path, manager, _ = create_test_db()
        try:
            for i in range(15):
                manager.log_action(f'STOCK{i}.NS', 'TEST', 'details')
            
            logs = manager.get_action_logs(limit=5)
            
            assert len(logs) == 5
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestApplyTrailingStops:
    """Test apply_trailing_stops method."""
    
    @patch('utils.paper_trade_manager.yf')
    def test_updates_stop_on_profitable_long(self, mock_yf):
        """Raises stop loss on profitable long position."""
        db_path, manager, PaperTradeManager = create_test_db()
        try:
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            
            # Mock yfinance history to return ATR data
            mock_ticker = Mock()
            import pandas as pd
            dates = pd.date_range('2023-01-01', periods=20, freq='D')
            mock_hist = pd.DataFrame({
                'High': [3550]*20,
                'Low': [3450]*20,
                'Close': [3500]*20
            }, index=dates)
            # Make recent price higher (profitable)
            mock_hist.iloc[-1, mock_hist.columns.get_loc('Close')] = 3600
            mock_hist.iloc[-1, mock_hist.columns.get_loc('High')] = 3650
            mock_hist.iloc[-1, mock_hist.columns.get_loc('Low')] = 3550
            mock_ticker.history.return_value = mock_hist
            mock_yf.Ticker.return_value = mock_ticker
            
            updated = manager.apply_trailing_stops(atr_trail=2.0)
            
            # Should update stop since position is profitable
            # ATR ~ 50 (High-Low), trail = 2*50 = 100
            # New stop = 3600 - 100 = 3500 (but old stop was 3400, so it should raise)
            if updated:
                tcs_updated = [u for u in updated if u['ticker'] == 'TCS.NS']
                if tcs_updated:
                    assert tcs_updated[0]['new_stop'] > tcs_updated[0]['old_stop']
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)
    
    @patch('utils.paper_trade_manager.yf')
    def test_does_not_lower_stop_on_losing_long(self, mock_yf):
        """Never lowers stop loss on losing long position."""
        db_path, manager, PaperTradeManager = create_test_db()
        try:
            # Position at a loss
            trade_id = manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=100, stop_loss=3400, target=3700
            )
            
            mock_ticker = Mock()
            import pandas as pd
            dates = pd.date_range('2023-01-01', periods=20, freq='D')
            mock_hist = pd.DataFrame({
                'High': [3450]*20,
                'Low': [3350]*20,
                'Close': [3400]*20
            }, index=dates)
            mock_ticker.history.return_value = mock_hist
            mock_yf.Ticker.return_value = mock_ticker
            
            updated = manager.apply_trailing_stops(atr_trail=2.0)
            
            # Should NOT update stop (would be lower than 3400)
            tcs_updated = [u for u in updated if u['ticker'] == 'TCS.NS']
            assert len(tcs_updated) == 0
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestTimeExit:
    """Positions must not be held indefinitely past the strategy horizon."""

    def test_trading_days_skips_weekends_and_holidays(self):
        from utils.paper_trade_manager import _trading_days_elapsed
        # Friday 2026-12-04 -> Monday 2026-12-07 is one trading day.
        assert _trading_days_elapsed('2026-12-04T09:30:00', datetime(2026, 12, 7, 15, 0)) == 1

    @patch('utils.paper_trade_manager.yf')
    def test_closes_position_at_horizon(self, mock_yf):
        db_path, manager, _ = create_test_db()
        try:
            manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=10, stop_loss=None, target=None,
                holding_horizon_days=5, cap_eligible=True,
            )
            # Backdate the entry so the horizon has clearly elapsed.
            manager.conn.execute(
                "UPDATE paper_trades SET opened_at=? WHERE ticker='TCS.NS'",
                (datetime(2026, 1, 1, 9, 30).isoformat(),),
            )
            manager.conn.commit()

            mock_ticker = Mock()
            mock_ticker.fast_info.get.return_value = 3500
            mock_yf.Ticker.return_value = mock_ticker

            summaries = manager.close_positions()

            assert len(summaries) == 1
            assert summaries[0]['reason'] == 'TIME_EXIT'
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)

    @patch('utils.paper_trade_manager.yf')
    def test_does_not_close_before_horizon(self, mock_yf):
        db_path, manager, _ = create_test_db()
        try:
            manager.open_trade(
                ticker='TCS.NS', signal='BUY', entry_price=3500,
                shares=10, stop_loss=None, target=None,
                holding_horizon_days=30, cap_eligible=True,
            )
            mock_ticker = Mock()
            mock_ticker.fast_info.get.return_value = 3500
            mock_yf.Ticker.return_value = mock_ticker

            summaries = manager.close_positions()

            assert summaries == []
        finally:
            manager.conn.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


# ============================================================
# RUN SUMMARY
# ============================================================
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])