"""
Slippage Model for Realistic Execution Cost Estimation.

Models slippage as a function of:
- Market volatility (VIX, ATR)
- Liquidity (average daily volume, bid-ask spread)
- Order size relative to average volume
- Time of day (open/close auctions vs continuous trading)

Based on academic literature and Indian market microstructure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict
from enum import Enum
import math
import numpy as np
import pandas as pd


class MarketCondition(Enum):
    NORMAL = "normal"
    VOLATILE = "volatile"
    CRISIS = "crisis"
    ILLIQUID = "illiquid"


@dataclass(frozen=True)
class SlippageEstimate:
    """Slippage estimate for a single order."""
    bps: float  # Basis points
    absolute: float  # INR per share
    condition: MarketCondition
    components: Dict[str, float]  # Breakdown of slippage sources


class SlippageModel:
    """
    Estimates slippage for Indian equity markets.
    
    Slippage = f(volatility, liquidity, order_size, market_condition)
    
    Key formulas:
    - Volatility component: proportional to daily volatility (ATR/Close)
    - Liquidity component: inverse to average daily volume
    - Market impact: square-root model (Almgren-Chriss style)
    - Spread cost: half the bid-ask spread
    """
    
    # Base parameters (calibrated for NSE large-cap stocks)
    BASE_SPREAD_BPS = 5  # 5 bps typical spread for liquid large-caps
    VOLATILITY_SCALING = 1.5  # Multiplier on daily volatility
    MARKET_IMPACT_COEFF = 0.1  # Square-root impact coefficient
    PARTICIPATION_CAP = 0.10  # Max 10% of daily volume
    
    def __init__(
        self,
        base_spread_bps: float = BASE_SPREAD_BPS,
        volatility_scaling: float = VOLATILITY_SCALING,
        market_impact_coeff: float = MARKET_IMPACT_COEFF,
        participation_cap: float = PARTICIPATION_CAP,
    ):
        self.base_spread_bps = base_spread_bps
        self.volatility_scaling = volatility_scaling
        self.market_impact_coeff = market_impact_coeff
        self.participation_cap = participation_cap

    def estimate_slippage(
        self,
        shares: int,
        price: float,
        avg_daily_volume: float,
        daily_volatility_pct: float,  # As percentage (e.g., 2.0 for 2%)
        bid_ask_spread_bps: Optional[float] = None,
        vix: Optional[float] = None,
        is_market_open: bool = True,
        is_auction: bool = False,
    ) -> SlippageEstimate:
        """
        Estimate slippage in basis points and absolute terms.
        
        Args:
            shares: Number of shares to trade
            price: Current price per share
            avg_daily_volume: Average daily volume (shares)
            daily_volatility_pct: Daily volatility as percentage (e.g., 2.0 = 2%)
            bid_ask_spread_bps: Observed bid-ask spread in bps (optional)
            vix: India VIX level (optional)
            is_market_open: Whether market is in continuous trading
            is_auction: Whether order is during auction (open/close)
            
        Returns:
            SlippageEstimate with breakdown
        """
        if shares <= 0 or price <= 0 or avg_daily_volume <= 0:
            return SlippageEstimate(
                bps=0, absolute=0, condition=MarketCondition.NORMAL,
                components={}
            )
        
        # 1. Spread cost (half spread for market orders)
        spread_bps = bid_ask_spread_bps or self.base_spread_bps
        if is_auction:
            spread_bps *= 0.5  # Auctions typically have tighter spreads
        spread_cost_bps = spread_bps / 2
        
        # 2. Volatility cost (intraday adverse selection)
        # Scale by sqrt(volatility) - higher vol = wider effective spread
        vol_cost_bps = self.volatility_scaling * daily_volatility_pct * 100  # Convert % to bps
        
        # 3. Market impact (square-root model)
        # Impact ~ coefficient * sqrt(participation_rate) * volatility
        participation_rate = min(shares / avg_daily_volume, self.participation_cap)
        if participation_rate > 0:
            impact_bps = (
                self.market_impact_coeff 
                * math.sqrt(participation_rate) 
                * daily_volatility_pct * 100
            )
        else:
            impact_bps = 0
        
        # 4. VIX adjustment
        vix_adj = 1.0
        if vix is not None:
            if vix > 30:
                vix_adj = 2.0  # Crisis
            elif vix > 20:
                vix_adj = 1.5  # Fear
            elif vix < 13:
                vix_adj = 1.2  # Complacency (wider spreads)
        
        # 5. Time-of-day adjustment
        time_adj = 1.0
        if not is_market_open:
            time_adj = 2.0  # After-hours / pre-market
        elif is_auction:
            time_adj = 0.5  # Auction has better liquidity
        
        # Determine market condition
        condition = MarketCondition.NORMAL
        if vix and vix > 30:
            condition = MarketCondition.CRISIS
        elif vix and vix > 20:
            condition = MarketCondition.VOLATILE
        elif avg_daily_volume < 100000:  # Less than 1L shares/day
            condition = MarketCondition.ILLIQUID
        
        # Total slippage (bps)
        total_bps = (spread_cost_bps + vol_cost_bps + impact_bps) * vix_adj * time_adj
        
        # Cap at reasonable maximum
        total_bps = min(total_bps, 200)  # Max 200 bps (2%)
        
        absolute = price * total_bps / 10000
        
        return SlippageEstimate(
            bps=round(total_bps, 2),
            absolute=round(absolute, 4),
            condition=condition,
            components={
                "spread_bps": round(spread_cost_bps, 2),
                "volatility_bps": round(vol_cost_bps, 2),
                "impact_bps": round(impact_bps, 2),
                "vix_adjustment": round(vix_adj, 2),
                "time_adjustment": round(time_adj, 2),
                "participation_rate": round(participation_rate, 4),
            }
        )

    def estimate_from_data(
        self,
        shares: int,
        price: float,
        df: pd.DataFrame,
        vix: Optional[float] = None,
        is_market_open: bool = True,
        is_auction: bool = False,
    ) -> SlippageEstimate:
        """
        Estimate slippage from OHLCV DataFrame.
        
        Computes avg daily volume and volatility from recent data.
        """
        if df.empty or len(df) < 20:
            return SlippageEstimate(
                bps=self.base_spread_bps, absolute=price * self.base_spread_bps / 10000,
                condition=MarketCondition.NORMAL, components={}
            )
        
        # Average daily volume (last 20 days)
        avg_volume = df['Volume'].tail(20).mean()
        
        # Daily volatility from ATR(14) / Close
        recent = df.tail(15)
        high_low = recent['High'] - recent['Low']
        high_close = (recent['High'] - recent['Close'].shift()).abs()
        low_close = (recent['Low'] - recent['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        daily_vol_pct = (atr / price * 100) if price > 0 and not pd.isna(atr) else 2.0
        
        # Bid-ask spread estimate from (High - Low) / Close
        avg_spread_pct = ((df['High'] - df['Low']) / df['Close']).tail(20).mean()
        spread_bps = avg_spread_pct * 10000 if not pd.isna(avg_spread_pct) else self.base_spread_bps
        
        return self.estimate_slippage(
            shares=shares,
            price=price,
            avg_daily_volume=avg_volume,
            daily_volatility_pct=daily_vol_pct,
            bid_ask_spread_bps=spread_bps,
            vix=vix,
            is_market_open=is_market_open,
            is_auction=is_auction,
        )

    def apply_to_price(
        self,
        price: float,
        shares: int,
        avg_daily_volume: float,
        daily_volatility_pct: float,
        side: str = "buy",
        **kwargs
    ) -> float:
        """
        Apply slippage to get effective execution price.
        
        For BUY: price + slippage (pay more)
        For SELL: price - slippage (receive less)
        """
        est = self.estimate_slippage(shares, price, avg_daily_volume, daily_volatility_pct, **kwargs)
        if side.lower() == "buy":
            return price + est.absolute
        else:
            return price - est.absolute


# Pre-configured models for different stock tiers
LARGE_CAP_MODEL = SlippageModel(
    base_spread_bps=3,
    volatility_scaling=1.2,
    market_impact_coeff=0.08,
)

MID_CAP_MODEL = SlippageModel(
    base_spread_bps=8,
    volatility_scaling=1.5,
    market_impact_coeff=0.15,
)

SMALL_CAP_MODEL = SlippageModel(
    base_spread_bps=20,
    volatility_scaling=2.0,
    market_impact_coeff=0.25,
)

ILLIQUID_MODEL = SlippageModel(
    base_spread_bps=50,
    volatility_scaling=3.0,
    market_impact_coeff=0.5,
)


def get_model_for_ticker(ticker: str, market_cap_cr: Optional[float] = None) -> SlippageModel:
    """
    Get appropriate slippage model for a ticker.
    
    If market_cap_cr (crores) is provided, use that.
    Otherwise, infer from ticker (rough heuristic).
    """
    if market_cap_cr is not None:
        if market_cap_cr > 20000:  # > 20,000 Cr
            return LARGE_CAP_MODEL
        elif market_cap_cr > 5000:  # 5,000 - 20,000 Cr
            return MID_CAP_MODEL
        elif market_cap_cr > 1000:
            return SMALL_CAP_MODEL
        else:
            return ILLIQUID_MODEL
    
    # Heuristic based on known large caps
    large_caps = {
        'RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK',
        'HINDUNILVR', 'ITC', 'SBIN', 'BHARTIARTL', 'KOTAKBANK',
        'LT', 'AXISBANK', 'BAJFINANCE', 'ASIANPAINT', 'MARUTI',
        'SUNPHARMA', 'TITAN', 'ULTRACEMCO', 'NESTLEIND', 'POWERGRID',
    }
    
    base_ticker = ticker.replace('.NS', '').replace('.BO', '')
    if base_ticker in large_caps:
        return LARGE_CAP_MODEL
    
    # Default to mid-cap for unknown
    return MID_CAP_MODEL