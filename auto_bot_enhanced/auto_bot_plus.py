"""
Autonomous Trading Daemon for SmartTrader Pro
Runs in the background, analyzes sectors, picks stocks, and executes paper/live trades autonomously.
"""
import time
import logging
import schedule
import pandas as pd
from typing import List, Dict, Optional
import yfinance as yf
from datetime import datetime
from pathlib import Path
import sys
import os
import json

# Add project root to path so config and utils can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config

from utils.paper_trade_manager import PaperTradeManager
from utils.risk_manager import RiskManager
from strategies.indian_momentum import IndianMomentumStrategy
from strategies.stocks import SectorRotationStrategy, MomentumBreakoutStrategy
from strategies.algorithms import (
    BullsAIStyleAlgorithm, IndianMomentumAlgorithm, 
    MeanReversionBBAlgorithm, SectorRotationAlgorithm
)
from utils.market_regime import IndianMarketRegime
from utils.multilingual_sentiment import get_news_aggregator, select_recent_market_news
from utils.shoonya_broker import ShoonyaBroker
from utils.reporting_service import ReportingService
from utils.sentiment_db import SentimentDB
from utils.sebi_compliance import get_compliance_manager, AlgoStatus
from utils.notifier import Notifier
from utils.strategy_gatekeeper import StrategyGatekeeper
from utils.memory_manager import PredictionMemory
from utils.performance_tracker import StrategyPerformanceTracker
from utils.bot_settings import load_settings
from utils.regime_analysis import (
    RegimeAnalyzer,
    get_regime_config as shared_get_regime_config,
    get_regime_strategy_weights,
    normalize_strategy_result,
    ensure_trade_plan,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AutonomousBot:
    def __init__(self, mode='paper'):
        self.mode = mode.lower()
        self.paper_mgr = PaperTradeManager()
        self.risk_mgr = RiskManager()
        self.regime_detector = IndianMarketRegime()
        
        # Core Strategies (initialized once)
        self.momentum_strategy = IndianMomentumStrategy()
        self.sector_rotation = SectorRotationStrategy()
        self.momentum_breakout = MomentumBreakoutStrategy()
        
        # Algorithm Strategies (regime-aware)
        self.bulls_ai = BullsAIStyleAlgorithm()
        self.indian_momentum_algo = IndianMomentumAlgorithm()
        self.mean_reversion = MeanReversionBBAlgorithm()
        self.sector_rotation_algo = SectorRotationAlgorithm()
        
        self.news_aggregator = get_news_aggregator()
        self.reporting_svc = ReportingService()
        self.sentiment_db = SentimentDB()
        self.compliance = get_compliance_manager()
        self.notifier = Notifier()
        self.gatekeeper = StrategyGatekeeper()
        self.prediction_memory = PredictionMemory()
        self.perf_tracker = StrategyPerformanceTracker()
        
        # Regime-aware strategy selection
        self.current_regime = None
        self._init_regime_weights()
        self.regime_analyzer = RegimeAnalyzer(
            bulls_ai=self.bulls_ai,
            momentum_breakout=self.momentum_breakout,
            indian_momentum=self.indian_momentum_algo,
            mean_reversion=self.mean_reversion,
            sector_rotation=self.sector_rotation_algo,
            indian_momentum_vcp=self.momentum_strategy,
        )

        # Re-seed exposure accounting after a restart. Only positions flagged
        # cap_eligible count; the pre-existing book is grandfathered.
        try:
            self.risk_mgr.seed_cap_eligible_positions(self.paper_mgr.get_open_positions())
        except Exception:
            logger.debug("Could not seed risk manager positions", exc_info=True)
        
        # Register bot with compliance manager
        self.algo_id = "SMARTTRADER_AUTO_001"
        self.compliance.register_algo(
            algo_id=self.algo_id,
            name="SmartTrader Pro Autonomous Bot",
            description="Regime-aware hybrid strategy (Sector Rotation + Bulls AI Momentum + Mean Reversion)",
            strategy_type="hybrid",
            broker="shoonya" if self.mode == 'live' else "paper"
        )
        # For local testing, set a dummy IP
        self.compliance.add_whitelisted_ip("127.0.0.1")
        self.compliance.set_current_ip("127.0.0.1")
        
        # Continuous Queue State
        self.sector_queue = []
        self.last_full_rotation = datetime.min
        self.signal_buffer_path = Path("memory/signal_buffer.json")
        self.global_signal_buffer = self._load_signal_buffer()
        
        self.shoonya = None
        if self.mode == 'live':
            self.shoonya = ShoonyaBroker()
            if not self.shoonya.login():
                logger.error("Failed to authenticate with Shoonya REST API. Falling back to PAPER mode.")
                self.mode = 'paper'
            else:
                logger.info("Successfully connected to Shoonya Web API.")
                
        logger.info(f"Autonomous Bot initialized in {self.mode.upper()} mode with REGIME-AWARE HYBRID STRATEGY.")

    def manage_open_positions(self):
        logger.info("Checking open positions for SL/TP and SMART EXITs...")
        
        from indian_config import INTRADAY_CONFIG
        now = datetime.now()
        
        if now.weekday() < 5:  # Mon-Fri only
            eval_time = now.replace(hour=15, minute=0, second=0, microsecond=0)
            sq_time = now.replace(
                hour=INTRADAY_CONFIG['square_off_time'].hour,
                minute=INTRADAY_CONFIG['square_off_time'].minute,
                second=0, microsecond=0
            )
            
            # --- 3:00 PM Pre-Close Evaluation ---
            if eval_time <= now < sq_time and not hasattr(self, '_pre_close_evaluated'):
                logger.info("🕒 3:00 PM Pre-Close Evaluation: Reviewing automated positions...")
                open_pos = self.paper_mgr.get_open_positions()
                regime = self.regime_detector.get_regime()
                
                for pos in open_pos:
                    if pos.get('is_manual'):
                        continue  # Respect manual modes strictly
                        
                    try:
                        ticker = pos['ticker']
                        df = self._fetch_data(ticker, "1d")
                        current_price = float(df['Close'].iloc[-1]) if not df.empty else pos['entry_price']
                        
                        entry = pos['entry_price']
                        pnl_pct = ((current_price - entry) / entry) if pos['signal'] == 'BUY' else ((entry - current_price) / entry)
                        pnl_pct *= 100
                        
                        # INTRADAY -> SWING Upgrade
                        if pos.get('trade_mode') == 'INTRADAY' and pnl_pct > 2.5:
                            logger.info(f"🚀 Upgrading {ticker} to SWING (Strong momentum: +{pnl_pct:.2f}%)")
                            self.paper_mgr.update_trade_mode(pos['id'], 'SWING')
                            
                        # SWING -> INTRADAY Downgrade
                        elif pos.get('trade_mode') == 'SWING':
                            if pnl_pct < -2.0 or 'BEAR' in regime:
                                logger.warning(f"📉 Downgrading {ticker} to INTRADAY (Weakness or Bear Regime)")
                                self.paper_mgr.update_trade_mode(pos['id'], 'INTRADAY')
                                
                    except Exception as e:
                        logger.error(f"Pre-close evaluation failed for {pos.get('ticker')}: {e}")
                self._pre_close_evaluated = True

            # --- 3:15 PM EOD Square-Off ---
            if now >= sq_time:
                open_pos = self.paper_mgr.get_open_positions()
                intraday_pos = [p for p in open_pos if p.get('trade_mode') == 'INTRADAY']
                if intraday_pos:
                    logger.warning(f"EOD SQUARE-OFF: Closing {len(intraday_pos)} INTRADAY positions at {now.strftime('%H:%M')}")
                    for pos in intraday_pos:
                        try:
                            df = self._fetch_data(pos['ticker'], "1d")
                            price = float(df['Close'].iloc[-1]) if not df.empty else pos['entry_price']
                            self.paper_mgr.close_trade(pos['id'], price, reason='EOD_SQUAREOFF', source='BOT')
                            self.risk_mgr.record_trade(pos['ticker'], 0, 0.0, 'SELL', sector=pos.get('sector', 'UNKNOWN'))
                            logger.info(f"EOD closed: {pos['ticker']} at ₹{price:.2f}")
                        except Exception as e:
                            logger.error(f"EOD close failed for {pos['ticker']}: {e}")
                # Reset evaluation flag for the next day
                if now.hour == 23:
                    if hasattr(self, '_pre_close_evaluated'):
                        del self._pre_close_evaluated
        
        # Add trailing stop updates
        trailing_updates = self.paper_mgr.apply_trailing_stops(atr_trail=2.0)
        for u in trailing_updates:
            logger.info(f"Trailing stop updated: {u['ticker']} | {u['old_stop']:.2f} → {u['new_stop']:.2f}")

        if self.mode in ('paper', 'live'):
            # Exits are managed against the ledger in both modes. Live buy/sell
            # order submission is not wired into this loop yet, so the same
            # SL/TP/trailing/time exits apply to what the bot actually recorded.
            # 1. Standard SL/TP Check
            closed_summaries = self.paper_mgr.close_positions()
            for summary in closed_summaries:
                logger.info(f"Closed {summary['ticker']} ({summary['reason']}) at ₹{summary['exit_price']:.2f}")
                try:
                    self.risk_mgr.apply_realized_pnl(summary['pnl_pct'] / 100.0)
                except Exception:
                    logger.debug("Could not apply realized P&L to equity", exc_info=True)
                try:
                    self.risk_mgr.record_trade(summary['ticker'], 0, 0.0, 'SELL')
                except Exception:
                    logger.debug("Could not release closed position from risk state", exc_info=True)
                self.notifier.send(
                    subject=f"Trade Closed: {summary['ticker']} ({summary['pnl_pct']:+.2f}%)",
                    message=f"Exit: ₹{summary['exit_price']:.2f} | Reason: {summary['reason']} | Mode: {self.mode.upper()}",
                    level="ORDER"
                )
                # Record outcome in PredictionMemory
                pred_id = summary.get('prediction_id', '')
                if pred_id:
                    pnl_pct = summary['pnl_pct'] / 100.0  # summary stores as percent
                    self.prediction_memory.record_outcome(pred_id, {
                        'exit_price': summary['exit_price'],
                        'pnl_pct': pnl_pct,
                        'correct': pnl_pct > 0 if summary.get('signal') == 'BUY' else pnl_pct < 0,
                        'exit_reason': summary['reason'],
                    })
                # Record in PerformanceTracker
                strategy_name = summary.get('strategy', 'indian_momentum')
                self.perf_tracker.record_trade_history(
                    algorithm=strategy_name,
                    signal=summary.get('signal', 'BUY'),
                    pnl_pct=summary['pnl_pct'] / 100.0
                )
            
            # 2. Smart Exit Logic (Contrarian)
            open_pos = self.paper_mgr.get_open_positions()
            for pos in open_pos:
                try:
                    ticker = pos['ticker']
                    # Optimize: Use 3mo instead of 1y for faster checks
                    df = self._fetch_data(ticker, "3mo") 
                    if df.empty: continue
                    
                    # Fetch current sentiment via modern engine with robust fallback
                    try:
                        news_data = self.news_aggregator.fetch_news(ticker, days=3)
                        sentiment_res = self.news_aggregator.get_aggregate_sentiment_from_news(ticker, news_data)
                        sent_score = sentiment_res.get('aggregate_sentiment', 0.0)
                        if not isinstance(sent_score, (int, float)):
                            sent_score = 0.0
                    except Exception as e:
                        logger.debug(f"Sentiment fetch failed for {ticker} in smart exit: {e}")
                        sent_score = 0.0
                    
                    # Analyze for Smart Exit
                    bench_df = self._fetch_data("^NSEI", "3mo")
                    result = self.momentum_strategy.analyze_ticker(ticker, df, bench_df, sent_score)
                    factors = result.get('factors', {}) or {}
                    c_score = factors.get('contrarian_score', 0) or 0
                    current_price = result.get('current_price') or pos['entry_price']

                    closed_reason = None

                    # Smart Exit Rule for LONGs: News is bad, but price is high (Overextended)
                    if pos['signal'] == 'BUY' and c_score < -1.4:
                        logger.info(f"[SMART EXIT] {ticker} is OVEREXTENDED (Score: {c_score:.2f}). Taking profits early.")
                        closed_reason = "SMART"

                    # Smart Exit Rule for SHORTs: News is recovering, but price is low (Bullish Underdog)
                    elif pos['signal'] == 'SHORT' and c_score > 1.4:
                        logger.info(f"[SMART EXIT] {ticker} showing RECOVERY BUZZ (Score: {c_score:.2f}). Covering early.")
                        closed_reason = "SMART"

                    # Trend-break exit: a swing long whose price closes below the 50-EMA
                    # is no longer following the trend that justified the entry. Cut it
                    # while it is still underwater instead of waiting for the hard stop.
                    elif (pos.get('trade_mode') == 'SWING' and pos['signal'] == 'BUY'
                          and factors.get('trend_break') and current_price < pos['entry_price']):
                        logger.info(f"[TREND EXIT] {ticker} closed below its 50-EMA while underwater. Cutting the swing.")
                        closed_reason = "TREND_BREAK"

                    if closed_reason:
                        self.paper_mgr.close_trade(pos['id'], current_price, reason=closed_reason, source='BOT')
                        self.risk_mgr.record_trade(ticker, 0, 0.0, 'SELL', sector=pos.get('sector', 'UNKNOWN'))

                except Exception as e:
                    logger.error(f"Smart Exit check failed for {ticker}: {e}")

    def _get_current_regime(self) -> str:
        """Get current market regime and cache it."""
        regime = self.regime_detector.get_regime()
        self.current_regime = regime
        return regime
    
    def _get_regime_config(self, regime: str) -> dict:
        """Get strategy configuration for the current regime."""
        # Ensure regime_strategy_weights is initialized (for testing with mocked __init__)
        if not hasattr(self, 'regime_strategy_weights'):
            self._init_regime_weights()
        return shared_get_regime_config(regime)
    
    def _init_regime_weights(self):
        """Initialize regime strategy weights (called during init or for testing)."""
        self.regime_strategy_weights = get_regime_strategy_weights()

    def _get_regime_analyzer(self) -> RegimeAnalyzer:
        """Return the shared analyzer, lazily creating it when __init__ was mocked."""
        if not hasattr(self, 'regime_analyzer'):
            self.regime_analyzer = RegimeAnalyzer(
                bulls_ai=getattr(self, 'bulls_ai', None),
                momentum_breakout=getattr(self, 'momentum_breakout', None),
                indian_momentum=getattr(self, 'indian_momentum_algo', None),
                mean_reversion=getattr(self, 'mean_reversion', None),
                sector_rotation=getattr(self, 'sector_rotation_algo', None),
                indian_momentum_vcp=getattr(self, 'momentum_strategy', None),
            )
        return self.regime_analyzer
    
    def _analyze_with_regime_strategies(self, ticker: str, df: pd.DataFrame, bench_df: pd.DataFrame, 
                                          sent_score: float, sector: str, regime_config: dict,
                                          regime: str = None) -> dict:
        """Analyze ticker using the shared regime-aware strategy combination."""
        return self._get_regime_analyzer().analyze(
            ticker, df, bench_df, sent_score, sector, regime_config, regime=regime
        )

    @staticmethod
    def _normalize_strategy_result(result: dict | None) -> dict | None:
        """Delegate to the shared normaliser (single source of truth)."""
        return normalize_strategy_result(result)

    @staticmethod
    def _ensure_trade_plan(result: dict, df: pd.DataFrame, stop_atr_long: float = 1.5,
                           target_rr_long: float = 3.0, stop_atr_short: float = 1.8,
                           target_rr_short: float = 2.8) -> None:
        """Delegate to the shared trade-plan fallback."""
        ensure_trade_plan(
            result, df,
            stop_atr_long=stop_atr_long,
            target_rr_long=target_rr_long,
            stop_atr_short=stop_atr_short,
            target_rr_short=target_rr_short,
        )

    def _charge_estimate(self, shares: int, price: float, exit_price: float, side: str) -> dict | None:
        """Estimate buy/sell charges and net P&L for a proposed trade.

        Uses the configured broker's delivery schedule so the bot only takes
        trades whose target clears the round trip and whose stop loss is
        measured after charges. Returns None when the ticket cannot be priced.
        """
        try:
            from recommender.costs import quote

            side = (side or "").upper()
            if not shares or shares <= 0 or price is None or exit_price is None:
                return None
            price = float(price)
            exit_price = float(exit_price)
            if price <= 0 or exit_price <= 0:
                return None

            settings = load_settings()
            broker = settings.get(
                "broker_for_charges", getattr(config, "BROKER_FOR_CHARGES", "zerodha")
            )
            entry_value = shares * price
            exit_value = shares * exit_price

            if side in ("SHORT", "SELL"):
                round_trip = quote(
                    broker, buy_value=exit_value, sell_value=entry_value,
                    product="delivery", scrips=1,
                )
                gross = entry_value - exit_value
            else:
                round_trip = quote(
                    broker, buy_value=entry_value, sell_value=exit_value,
                    product="delivery", scrips=1,
                )
                gross = exit_value - entry_value

            charges = round_trip.total
            net = gross - charges
            return {
                "invested": entry_value,
                "exit_value": exit_value,
                "charges": charges,
                "gross": gross,
                "net": net,
                "net_pct": net / entry_value,
            }
        except Exception:
            logger.debug("Charge estimate failed for %s", side, exc_info=True)
            return None

    def _annotate_charge_metrics(self, item: dict, result: dict) -> dict:
        """Add net-of-charges upside/downside fields to a scan row."""
        try:
            settings = load_settings()
            ref_price = float(result.get('current_price') or 0)
            ticket_value = min(
                float(settings.get('max_trade_value_cash', 0) or 0),
                float(settings.get('max_stock_exposure_pct', 0.20))
                * float(settings.get('max_portfolio_value_cash', 80000)),
            )
            ref_shares = int(ticket_value / ref_price) if ref_price > 0 else 0
            ref_target = self._charge_estimate(
                ref_shares, ref_price, result.get('price_target'), result['signal']
            )
            ref_stop = self._charge_estimate(
                ref_shares, ref_price, result.get('stop_loss'), result['signal']
            )
            if ref_target and ref_stop:
                item['est_charges'] = round(ref_target['charges'], 2)
                item['net_upside_pct'] = round(ref_target['net_pct'] * 100, 2)
                item['net_downside_pct'] = round(ref_stop['net_pct'] * 100, 2)
                item['net_reward_risk'] = (
                    round(ref_target['net'] / abs(ref_stop['net']), 2)
                    if ref_stop['net'] < 0 else None
                )
        except Exception:
            logger.debug("Could not annotate charge metrics", exc_info=True)
        return item

    def _run_strategy(self, strategy_name: str, ticker: str, df: pd.DataFrame, 
                      bench_df: pd.DataFrame, sent_score: float, sector: str) -> dict:
        """Run a specific strategy by name and normalize its payload."""
        return self._get_regime_analyzer().run_strategy(
            strategy_name, ticker, df, bench_df, sent_score, sector
        )

    def run_continuous_scan(self):
        """Main non-blocking loop that cycles through sectors with regime-aware strategy selection."""
        market_was_open = self.is_market_open()
        if not market_was_open:
            logger.info("Market closed. Managing open positions only.")
            self.manage_open_positions()
            # Don't execute new trades outside market hours
            self._collect_signals_only()
            return

        # 1. Update Market Regime
        regime = self._get_current_regime()
        regime_config = self._get_regime_config(regime)
        risk_mult = self.regime_detector.get_risk_multiplier(regime)
        position_size_mult = regime_config.get('position_size_mult', 1.0)
        
        logger.info(f"REGIME: {regime} | Primary: {regime_config['primary']} | Secondary: {regime_config.get('secondary')} | Size Mult: {position_size_mult}x")

        # 2. Check if it's time to refresh the Sector Queue (Every 15 mins)
        if (datetime.now() - self.last_full_rotation).total_seconds() > 900:
            logger.info("CYCLE: 15-Minute Re-evaluation of Sector Performance...")
            perf = self.sector_rotation.get_sector_performance()
            self.sector_queue = list(perf.keys())
            self.last_full_rotation = datetime.now()
            
        if not self.sector_queue:
            logger.warning("Sector queue empty. Initializing...")
            self.sector_queue = list(self.sector_rotation.SECTOR_TICKERS.keys())

        # 3. Pick next sector and scan it
        sector = self.sector_queue.pop(0)
        logger.info(f"SCAN: Resuming scan for Sector [{sector}] | Regime: {regime}")
        
        tickers = self.sector_rotation.SECTOR_TICKERS.get(sector, [])
        target_stocks = [t if t.endswith('.NS') else f"{t}.NS" for t in tickers]
        
        # Optimize: Batch fetch technical data for the entire sector
        logger.info(f"  Fetching batch data for {len(target_stocks)} stocks...")
        batch_data = yf.download(target_stocks, period="1y", group_by='ticker', threads=True, progress=False, auto_adjust=True)
        
        bench_df = self._fetch_data("^NSEI", "1y")
        open_tickers = [p['ticker'] for p in self.paper_mgr.get_open_positions()]

        sector_signals = []
        for ticker in target_stocks:
            try:
                if ticker in open_tickers: continue

                # Get data from batch
                if len(target_stocks) > 1:
                    if ticker not in batch_data.columns.levels[0]: continue
                    df = batch_data[ticker].dropna(subset=['Close']).copy()
                else:
                    df = batch_data.dropna(subset=['Close']).copy()
                    
                if df.empty or len(df) < 50: continue
                if hasattr(df.index, 'tz') and df.index.tz is not None:
                    df.index = df.index.tz_convert(None)
                    
                # DEEP SENTIMENT SCAN via Modern Engine (with robust fallback)
                sent_articles = 0
                try:
                    news_data = self.news_aggregator.fetch_news(ticker, days=3)
                    sentiment_res = self.news_aggregator.get_aggregate_sentiment_from_news(ticker, news_data)
                    sent_score = sentiment_res.get('aggregate_sentiment', 0.0)
                    if not isinstance(sent_score, (int, float)):
                        sent_score = 0.0
                    sent_articles = int(sentiment_res.get('article_count', len(news_data)) or 0)
                except Exception as e:
                    logger.debug(f"Sentiment fetch failed for {ticker}: {e}")
                    sent_score = 0.0
                    news_data = []
                    sent_articles = 0
                
                top_headlines = [n.get('title', '') for n in news_data[:3]] if news_data else []
                all_snippets = []
                for n in news_data: 
                    all_snippets.extend(n.get('key_snippets', []))

                # Analyze with Regime-Aware Strategy Combination
                result = self._analyze_with_regime_strategies(
                    ticker, df, bench_df, sent_score, sector, regime_config, regime=regime
                )
                result['sentiment_articles'] = sent_articles
                result['sentiment_available'] = sent_articles > 0

                # Persist in Sentiment DB
                self.sentiment_db.update_ticker(ticker, sent_score, top_headlines, result['reason'], all_snippets)

                if result['signal'] != 'HOLD':
                    item = {
                        "ticker": ticker, "signal": result['signal'], "confidence": result['confidence'],
                        "reason": result['reason'], "momentum": result['factors'].get('bulls_ai_momentum_score', 0) or result['factors'].get('indian_momentum_score', 0) or 0,
                        "sentiment": sent_score, "headlines": top_headlines, "snippets": all_snippets[:5],
                        "sentiment_articles": sent_articles,
                        "sentiment_available": sent_articles > 0,
                        "regime": regime,
                        "timestamp": datetime.now().isoformat()
                    }
                    # Charge-aware reference estimate at the max per-trade ticket,
                    # so the scanner shows net upside/downside after costs.
                    self._annotate_charge_metrics(item, result)
                    sector_signals.append(item)

                # Execute Trade (confidence > 0.5)
                if result['signal'] in ('BUY', 'SHORT') and result['confidence'] > 0.5:
                    
                    # --- Gatekeeper: only trade strategies that have been validated ---
                    strategy_id = result.get('strategy', 'hybrid')
                    gate_ok, gate_reason = self.gatekeeper.allow_trade(strategy_id, ticker)
                    if not gate_ok:
                        logger.info(f"[GATEKEEPER] Blocked {ticker} ({strategy_id}): {gate_reason}")
                        continue
                    elif "No backtest data" in gate_reason:
                        logger.warning(f"[GATEKEEPER] {ticker} ({strategy_id}) has no test data — proceeding at reduced size")
                        # Reduce confidence to 50% of normal when untested
                        result['confidence'] *= 0.5

                    price = result['current_price']
                    
                    # Reduce position size by 20% during earnings season (gap risk)
                    from indian_config import is_earnings_season
                    earnings_discount = 0.80 if is_earnings_season() else 1.0
                    
                    # Dynamic Kelly: use REAL performance stats instead of hardcoded defaults
                    # Apply regime-based position size multiplier
                    perf_stats = self.perf_tracker.get_strategy_stats(strategy_id)
                    adjusted_confidence = result['confidence'] * risk_mult * earnings_discount * position_size_mult
                    if perf_stats and perf_stats.get('win_rate') is not None:
                        shares = self.risk_mgr.size_position_dynamic(
                            price, adjusted_confidence, perf_stats
                        )
                    else:
                        shares = self.risk_mgr.size_position_kelly(price, adjusted_confidence)
                    
                    # Pass sector to risk check
                    try:
                        self.risk_mgr.max_trade_value_cash = float(
                            load_settings()["max_trade_value_cash"]
                        )
                    except Exception:
                        pass
                    risk_check = self.risk_mgr.check_trade(ticker, shares, price, sector=sector)
                    
                    if shares > 0 and risk_check['allowed']:
                        final_shares = risk_check['adjusted_shares']

                        if final_shares <= 0:
                            logger.info(f"[SKIP] {ticker}: risk limits reduced position to 0 shares")
                            continue

                        # --- Charge-aware viability ---
                        # Price the round trip to target and to stop with the
                        # configured broker's delivery schedule. A signal is only
                        # actionable when the target still makes money after
                        # buy+sell charges and beats the stop loss after charges.
                        target_plan = self._charge_estimate(
                            final_shares, price, result.get('price_target'), result['signal']
                        )
                        stop_plan = self._charge_estimate(
                            final_shares, price, result.get('stop_loss'), result['signal']
                        )
                        min_edge = float(load_settings().get("min_net_edge_pct", 0.005))
                        min_rr = float(load_settings().get("min_net_reward_risk", 1.0))
                        if target_plan is None or stop_plan is None:
                            logger.info(
                                f"[SKIP] {ticker}: cannot estimate charges without a target/stop"
                            )
                            continue
                        net_rr = (
                            target_plan['net'] / abs(stop_plan['net'])
                            if stop_plan['net'] < 0 else float('inf')
                        )
                        if target_plan['net_pct'] < min_edge or net_rr < min_rr:
                            logger.info(
                                f"[SKIP] {ticker}: net edge {target_plan['net_pct']:.2%} "
                                f"(min {min_edge:.2%}), net R:R {net_rr:.2f} "
                                f"(min {min_rr:.2f}), charges ₹{target_plan['charges']:.2f} "
                                f"on {final_shares} shares @ ₹{price:.2f}"
                            )
                            continue
                        result['est_charges'] = round(target_plan['charges'], 2)
                        result['net_upside_pct'] = round(target_plan['net_pct'] * 100, 2)
                        result['net_downside_pct'] = round(stop_plan['net_pct'] * 100, 2)
                        result['net_reward_risk'] = round(net_rr, 2)
                        logger.info(
                            f"[COST] {ticker} {result['signal']} {final_shares} sh @ ₹{price:.2f}: "
                            f"charges ₹{target_plan['charges']:.2f}; "
                            f"net upside {target_plan['net_pct']:.2%}, "
                            f"net downside {stop_plan['net_pct']:.2%}, "
                            f"net R:R {net_rr:.2f}"
                        )

                        # SEBI Compliance Check
                        comp_res, reason = self.compliance.validate_order(
                            algo_id=self.algo_id, symbol=ticker, side=result['signal'],
                            quantity=final_shares, price=price
                        )
                        if not comp_res:
                            logger.warning(f"COMPLIANCE BLOCK: {ticker} rejected. Reason: {reason}")
                            continue

                        # Record prediction BEFORE opening trade
                        pred_id = f"{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        self.prediction_memory.add_prediction(ticker, {
                            'signal': result['signal'],
                            'confidence': result['confidence'],
                            'price': price,
                            'stop_loss': result['stop_loss'],
                            'price_target': result['price_target'],
                            'strategy': strategy_id,
                            'sector': sector,
                            'regime': regime,
                        })

                        self.paper_mgr.open_trade(
                            ticker, result['signal'], price, final_shares,
                            result['stop_loss'], result['price_target'],
                            sector=sector, prediction_id=pred_id,
                            strategy=strategy_id,
                            holding_horizon_days=(
                                result.get('holding_horizon_days')
                                or config.DEFAULT_HOLDING_HORIZON_DAYS
                            ),
                            cap_eligible=True,
                        )
                        # Record trade in risk manager with sector context
                        self.risk_mgr.record_trade(ticker, final_shares, price, result['signal'], sector=sector)
                        logger.info(f"ORDER: [AUTO] {result['signal']} {ticker} executed (Sector: {sector}, Regime: {regime}).")
                        
                        # Notify
                        self.notifier.send(
                            subject=f"Trade Opened: {result['signal']} {ticker}",
                            message=(
                                f"Entry: ₹{price:.2f} | SL: ₹{result['stop_loss']} | "
                                f"Tgt: ₹{result['price_target']} | "
                                f"Est charges: ₹{result.get('est_charges', 0):.2f} | "
                                f"Net upside: {result.get('net_upside_pct', 0):+.2f}% | "
                                f"Net R:R: {result.get('net_reward_risk', 0):.2f} | "
                                f"Mode: {self.mode.upper()} | Regime: {regime}"
                            ),
                            level="ORDER"
                        )

            except Exception as e:
                logger.error(f"Error in sector {sector} for {ticker}: {e}")
                
        # 4. Update Global Signal Buffer (Keep last 30 best signals across all sectors)
        # Remove old signals from THIS sector first to avoid duplicates
        self.global_signal_buffer = [s for s in self.global_signal_buffer if s['ticker'] not in [t for t in target_stocks]]
        self.global_signal_buffer.extend(sector_signals)
        
        # Sort by confidence and keep top 30
        self.global_signal_buffer = sorted(self.global_signal_buffer, key=lambda x: x['confidence'], reverse=True)[:30]
        self._save_signal_buffer()
        
        # 4. Save results for GUI (Merge with WATCH signals from DB)
        final_ui_list = list(self.global_signal_buffer)
        all_db_signals = self.sentiment_db.get_all_active_signals(threshold=0.3)
        for sig in all_db_signals:
            if not any(r['ticker'] == sig['ticker'] for r in final_ui_list):
                final_ui_list.append({
                    "ticker": sig['ticker'], "signal": "WATCH", "confidence": 0.0,
                    "reason": sig.get('reason', 'Strong historical sentiment'), "momentum": 0.0,
                    "sentiment": sig['current_score'], "headlines": sig['current_headlines'],
                    "snippets": sig.get('current_snippets', []), "timestamp": sig['last_updated']
                })

        self._save_scan_results(final_ui_list)
        logger.info(f"Sector [{sector}] scan complete. Buffer now has {len(self.global_signal_buffer)} signals.")

    def _collect_signals_only(self):
        """Collect signals across all sectors without executing trades (used after market close)."""
        logger.info("SIGNAL COLLECTION: Populating next-day signal buffer after market close...")
        
        # Update regime for signal collection
        regime = self._get_current_regime()
        regime_config = self._get_regime_config(regime)
        logger.info(f"Signal Collection Regime: {regime} | Primary: {regime_config['primary']} | Secondary: {regime_config.get('secondary')}")
        
        self.last_full_rotation = datetime.now()  # Reset rotation timer
        
        for sector in list(self.sector_rotation.SECTOR_TICKERS.keys()):
            tickers = self.sector_rotation.SECTOR_TICKERS.get(sector, [])
            target_stocks = [t if t.endswith('.NS') else f"{t}.NS" for t in tickers]
            
            try:
                batch_data = yf.download(target_stocks, period="61d", group_by='ticker', threads=True, progress=False, auto_adjust=True)
                bench_df = self._fetch_data("^NSEI", "61d")
                
                for ticker in target_stocks:
                    try:
                        if ticker in [p['ticker'] for p in self.paper_mgr.get_open_positions()]: 
                            continue
                            
                        if len(target_stocks) > 1:
                            if ticker not in batch_data.columns.levels[0]: continue
                            df = batch_data[ticker].dropna(subset=['Close']).copy()
                        else:
                            df = batch_data.dropna(subset=['Close']).copy()
                            
                        if df.empty or len(df) < 50: continue
                        if hasattr(df.index, 'tz') and df.index.tz is not None:
                            df.index = df.index.tz_convert(None)
                        
                        # Fetch sentiment with robust fallback
                        sent_articles = 0
                        try:
                            news_data = self.news_aggregator.fetch_news(ticker, days=3)
                            sentiment_res = self.news_aggregator.get_aggregate_sentiment_from_news(ticker, news_data)
                            sent_score = sentiment_res.get('aggregate_sentiment', 0.0)
                            if not isinstance(sent_score, (int, float)):
                                sent_score = 0.0
                            sent_articles = int(sentiment_res.get('article_count', len(news_data)) or 0)
                            top_headlines = [n.get('title', '') for n in news_data[:3]] if news_data else []
                        except:
                            sent_score = 0.0
                            sent_articles = 0
                            top_headlines = []
                        
                        # Analyze with Regime-Aware Strategy Combination
                        result = self._analyze_with_regime_strategies(
                            ticker, df, bench_df, sent_score, sector, regime_config, regime=regime
                        )
                        
                        if result['signal'] != 'HOLD':
                            item = {
                                "ticker": ticker, "signal": result['signal'], "confidence": result['confidence'],
                                "reason": result['reason'], "momentum": result['factors'].get('bulls_ai_momentum_score', 0) or result['factors'].get('indian_momentum_score', 0) or 0,
                                "sentiment": sent_score, "headlines": top_headlines,
                                "sentiment_articles": sent_articles,
                                "sentiment_available": sent_articles > 0,
                                "regime": regime,
                                "timestamp": datetime.now().isoformat()
                            }
                            self._annotate_charge_metrics(item, result)
                            
                            existing = [s for s in self.global_signal_buffer if s['ticker'] == ticker]
                            if not existing or item['confidence'] > max((s['confidence'] for s in existing), default=0):
                                self.global_signal_buffer = [s for s in self.global_signal_buffer if s['ticker'] != ticker]
                                self.global_signal_buffer.append(item)
                                
                    except Exception as e:
                        logger.debug(f"Signal collection error for {ticker}: {e}")
                        
            except Exception as e:
                logger.debug(f"Sector signal collection error for {sector}: {e}")
        
        # Sort and save
        self.global_signal_buffer = sorted(self.global_signal_buffer, key=lambda x: x['confidence'], reverse=True)[:30]
        self._save_signal_buffer()
        logger.info(f"Signal collection complete. Buffer has {len(self.global_signal_buffer)} signals.")

    def _save_scan_results(self, results):
        try:
            logger.info("Bot: Updating shared GUI data...")
            indices = {"NIFTY 50": "^NSEI", "BANK NIFTY": "^NSEBANK", "INDIA VIX": "^INDIAVIX"}
            idx_data = {}
            for name, ticker in indices.items():
                try:
                    h = self._fetch_data(ticker, period="5d")
                    if not h.empty:
                        curr = float(h['Close'].iloc[-1])
                        if len(h) >= 2:
                            prev = float(h['Close'].iloc[-2])
                            pct = ((curr/prev)-1)*100
                        else:
                            pct = 0.0
                        idx_data[name] = {"price": curr, "pct": pct}
                    else:
                        logger.warning(f"Indices fetch returned empty df for {ticker}")
                except Exception as e: 
                    logger.error(f"Error fetching index {name}: {e}")

            market_news = self.news_aggregator.fetch_news("Indian Stock Market", days=1)
            market_news = select_recent_market_news(market_news, limit=20)
            mkt_sent = self.news_aggregator.get_aggregate_sentiment_from_news("Indian Stock Market", market_news)
            
            clean_news = []
            for n in market_news:
                clean_news.append({
                    "title": n['title'], "source": n['source'], "link": n['link'], "published": n['published'],
                    "sentiment": n['sentiment'].sentiment_score, "description": n.get('description', '')[:250]
                })

            path = Path("memory/latest_scan_results.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            
            # Atomic update: Write to temp file first, then rename
            temp_path = path.with_suffix(".tmp")
            with open(temp_path, 'w') as f:
                json.dump({
                    "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "regime": self.regime_detector.get_regime(),
                    "regime_metrics": self.regime_detector.current_metrics,
                    "indices": idx_data,
                    "market_sentiment": mkt_sent,
                    "all_news": clean_news,
                    "results": results
                }, f, indent=2)
            
            import os
            os.replace(temp_path, path)
            logger.info("Bot: Shared GUI data updated successfully.")
        except Exception as e:
            logger.error(f"Failed to save scan results: {e}")

    def _fetch_data(self, ticker, period):
        try:
            df = yf.Ticker(ticker).history(period=period)
            if hasattr(df.index, 'tz') and df.index.tz is not None:
                df.index = df.index.tz_convert(None)
            return df
        except: return pd.DataFrame()

    def run_weekly_validation(self):
        """
        Automatically re-runs backtests and walk-forward tests for all strategies
        currently being traded. Runs every Sunday at midnight so Monday trading
        uses fresh validation data.

        Called by: schedule.every().sunday.at("00:00").do(bot.run_weekly_validation)
        """
        from utils.testing_engine import TestingEngine
        from indian_config import POPULAR_INDIAN_STOCKS

        logger.info("[GATEKEEPER] Starting weekly strategy re-validation...")
        engine = TestingEngine()

        # Strategies the autobot actually uses
        active_strategies = ["indian_momentum", "momentum_breakout", "sector_rotation"]
        # Representative tickers (top 10 most frequently traded)
        rep_tickers = [t + ".NS" for t in POPULAR_INDIAN_STOCKS.get("large_cap", [])[:10]]

        for strategy in active_strategies:
            for ticker in rep_tickers[:3]:   # validate on 3 tickers per strategy
                try:
                    logger.info(f"[GATEKEEPER] Validating {strategy} on {ticker}...")
                    engine.run_walk_forward(strategy, ticker, days=365, force=True)
                except Exception as e:
                    logger.error(f"[GATEKEEPER] Validation failed for {strategy}/{ticker}: {e}")

        # Reload gatekeeper cache
        self.gatekeeper = StrategyGatekeeper()
        gk_sum = self.gatekeeper.summary()
        logger.info(
            f"[GATEKEEPER] Weekly validation complete: "
            f"{gk_sum['passed']}/{gk_sum['total_tests']} passed"
        )
        self.notifier.send(
            subject="Weekly Strategy Validation Complete",
            message=(
                f"Passed: {gk_sum['passed']}/{gk_sum['total_tests']} "
                f"({gk_sum['pass_rate']:.0f}% pass rate)"
            ),
            level="INFO"
        )

    def generate_weekly_pdf(self):
        self.reporting_svc.generate_weekly_report(self.paper_mgr.conn)

    def is_market_open(self):
        """Check if Indian market is currently open (9:15 AM - 3:30 PM, excl. weekends & NSE holidays)."""
        from indian_config import get_nse_holidays
        now = datetime.now()
        if now.weekday() >= 5: return False
        # Check NSE holiday calendar
        today_str = now.strftime('%Y-%m-%d')
        if today_str in get_nse_holidays(now.year): return False
        m_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
        m_close = now.replace(hour=15, minute=30, second=0, microsecond=0)
        return m_open <= now <= m_close

    def _load_signal_buffer(self) -> List[Dict]:
        """Load signal buffer from disk."""
        try:
            if self.signal_buffer_path.exists():
                with open(self.signal_buffer_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load signal buffer: {e}")
        return []

    def _save_signal_buffer(self):
        """Save current signal buffer to disk."""
        try:
            self.signal_buffer_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.signal_buffer_path, 'w') as f:
                json.dump(self.global_signal_buffer, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save signal buffer: {e}")

def main():
    import sys, time
    mode = 'paper'
    if len(sys.argv) > 1 and sys.argv[1] == '--live': mode = 'live'
    bot = AutonomousBot(mode=mode)
    schedule.every().sunday.at("00:00").do(bot.run_weekly_validation)
    schedule.every().friday.at("18:00").do(bot.generate_weekly_pdf)
    logger.info("SmartTrader AutoBot running. Press Ctrl+C to stop.")
    SCAN_INTERVAL = 120
    while True:
        scan_start = time.time()
        try: bot.run_continuous_scan()
        except Exception as e: logger.error(f"Scan crashed: {e}", exc_info=True)
        schedule.run_pending()
        elapsed = time.time() - scan_start
        wait = max(15, SCAN_INTERVAL - elapsed)
        logger.info(f"Scan took {elapsed:.0f}s — next in {wait:.0f}s.")
        time.sleep(wait)

if __name__ == "__main__": main()
