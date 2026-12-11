"""
Comprehensive Transaction Cost Model for Indian Markets.

Implements all regulatory and broker charges per the deep-research-report:
- STT (Securities Transaction Tax)
- Stamp Duty
- Exchange Transaction Charges
- SEBI Turnover Fee
- GST on brokerage + transaction charges
- Brokerage (per broker schedule)

All rates are configurable and versioned for audit trail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional
from enum import Enum
import math

from config import BROKER_FOR_CHARGES


class ProductType(Enum):
    DELIVERY = "delivery"
    INTRADAY = "intraday"
    FUTURES = "futures"
    OPTIONS = "options"


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


# Rate table keyed by broker -> product -> side
# Rates in basis points (bps) unless noted as percentage
# Source: Broker fee schedules (Zerodha, Groww, Upstox, Angel One, Shoonya)
# Updated: 2026

BROKERAGE_RATES = {
    "zerodha": {
        ProductType.DELIVERY: {Side.BUY: 0, Side.SELL: 0},  # Free equity delivery
        ProductType.INTRADAY: {Side.BUY: 20, Side.SELL: 20},  # ₹20 or 0.03% whichever lower
        ProductType.FUTURES: {Side.BUY: 20, Side.SELL: 20},  # ₹20 per order
        ProductType.OPTIONS: {Side.BUY: 20, Side.SELL: 20},  # ₹20 per order
    },
    "groww": {
        ProductType.DELIVERY: {Side.BUY: 0, Side.SELL: 0},  # Free equity delivery
        ProductType.INTRADAY: {Side.BUY: 20, Side.SELL: 20},  # ₹20 or 0.05%
        ProductType.FUTURES: {Side.BUY: 20, Side.SELL: 20},
        ProductType.OPTIONS: {Side.BUY: 20, Side.SELL: 20},
    },
    "upstox": {
        ProductType.DELIVERY: {Side.BUY: 0, Side.SELL: 0},
        ProductType.INTRADAY: {Side.BUY: 20, Side.SELL: 20},  # ₹20 per order
        ProductType.FUTURES: {Side.BUY: 20, Side.SELL: 20},
        ProductType.OPTIONS: {Side.BUY: 20, Side.SELL: 20},
    },
    "angel_one": {
        ProductType.DELIVERY: {Side.BUY: 0, Side.SELL: 0},
        ProductType.INTRADAY: {Side.BUY: 20, Side.SELL: 20},
        ProductType.FUTURES: {Side.BUY: 20, Side.SELL: 20},
        ProductType.OPTIONS: {Side.BUY: 20, Side.SELL: 20},
    },
    "shoonya": {
        ProductType.DELIVERY: {Side.BUY: 0, Side.SELL: 0},
        ProductType.INTRADAY: {Side.BUY: 20, Side.SELL: 20},  # ₹20 per executed order
        ProductType.FUTURES: {Side.BUY: 20, Side.SELL: 20},
        ProductType.OPTIONS: {Side.BUY: 20, Side.SELL: 20},
    },
}

# Regulatory charges (bps) - applied on transaction value
# STT: Securities Transaction Tax
STT_RATES = {
    ProductType.DELIVERY: {Side.BUY: 0, Side.SELL: 10},  # 0.1% on sell side only
    ProductType.INTRADAY: {Side.BUY: 0.25, Side.SELL: 0.25},  # 0.025% both sides
    ProductType.FUTURES: {Side.BUY: 0, Side.SELL: 1.25},  # 0.0125% on sell side
    ProductType.OPTIONS: {Side.BUY: 0, Side.SELL: 1.25},  # 0.0125% on sell side (premium)
}

# Stamp Duty (bps) - varies by state, using Maharashtra (Mumbai) rates
STAMP_DUTY_RATES = {
    ProductType.DELIVERY: {Side.BUY: 1.5, Side.SELL: 0},  # 0.015% on buy side
    ProductType.INTRADAY: {Side.BUY: 0.3, Side.SELL: 0},  # 0.003% on buy side
    ProductType.FUTURES: {Side.BUY: 0.2, Side.SELL: 0},  # 0.002% on buy side
    ProductType.OPTIONS: {Side.BUY: 0.3, Side.SELL: 0},  # 0.003% on buy side
}

# Exchange Transaction Charges (bps) - NSE
EXCHANGE_CHARGES = {
    ProductType.DELIVERY: 3.25,  # 0.00325%
    ProductType.INTRADAY: 3.25,
    ProductType.FUTURES: 1.90,  # 0.0019%
    ProductType.OPTIONS: 5.30,  # 0.053% on premium
}

# SEBI Turnover Fee (bps)
SEBI_TURNOVER_FEE = 0.01  # 0.0001% = 0.01 bps

# GST Rate
GST_RATE = 0.18  # 18% on (brokerage + exchange charges + sebi fee)

# Brokerage caps per order (INR)
BROKERAGE_CAPS = {
    "zerodha": {ProductType.INTRADAY: 20, ProductType.FUTURES: 20, ProductType.OPTIONS: 20},
    "groww": {ProductType.INTRADAY: 20, ProductType.FUTURES: 20, ProductType.OPTIONS: 20},
    "upstox": {ProductType.INTRADAY: 20, ProductType.FUTURES: 20, ProductType.OPTIONS: 20},
    "angel_one": {ProductType.INTRADAY: 20, ProductType.FUTURES: 20, ProductType.OPTIONS: 20},
    "shoonya": {ProductType.INTRADAY: 20, ProductType.FUTURES: 20, ProductType.OPTIONS: 20},
}


@dataclass(frozen=True)
class ChargeBreakdown:
    """Detailed breakdown of all charges for a round-trip trade."""
    brokerage: float
    stt: float
    stamp_duty: float
    exchange_charges: float
    sebi_fee: float
    gst: float
    total: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "brokerage": round(self.brokerage, 2),
            "stt": round(self.stt, 2),
            "stamp_duty": round(self.stamp_duty, 2),
            "exchange_charges": round(self.exchange_charges, 2),
            "sebi_fee": round(self.sebi_fee, 2),
            "gst": round(self.gst, 2),
            "total": round(self.total, 2),
        }


@dataclass(frozen=True)
class RoundTripResult:
    """Result of a round-trip charge estimation."""
    entry_value: float
    exit_value: float
    shares: int
    entry_price: float
    exit_price: float
    side: Side
    product: ProductType
    broker: str
    charges_entry: ChargeBreakdown
    charges_exit: ChargeBreakdown
    total_charges: float
    gross_pnl: float
    net_pnl: float
    net_pnl_pct: float
    net_reward_risk: Optional[float] = None

    @property
    def charges_pct_of_entry(self) -> float:
        return (self.total_charges / self.entry_value * 100) if self.entry_value > 0 else 0


class CostModel:
    """
    Comprehensive transaction cost calculator for Indian equity/F&O markets.
    
    Usage:
        model = CostModel(broker="zerodha")
        result = model.estimate_round_trip(
            shares=100, entry_price=500, exit_price=550,
            side=Side.BUY, product=ProductType.DELIVERY
        )
    """

    def __init__(self, broker: Optional[str] = None):
        self.broker = (broker or BROKER_FOR_CHARGES).lower().strip()
        if self.broker not in BROKERAGE_RATES:
            raise ValueError(f"Unknown broker: {self.broker}. Supported: {list(BROKERAGE_RATES.keys())}")

    def _get_brokerage_rate(self, product: ProductType, side: Side) -> int:
        """Get brokerage rate in bps for the given product and side."""
        return BROKERAGE_RATES[self.broker].get(product, {Side.BUY: 0, Side.SELL: 0}).get(side, 0)

    def _get_brokerage_cap(self, product: ProductType) -> float:
        """Get brokerage cap in INR for the given product."""
        return BROKERAGE_CAPS[self.broker].get(product, float('inf'))

    def calculate_brokerage(self, value: float, product: ProductType, side: Side) -> float:
        """Calculate brokerage for a single leg."""
        rate_bps = self._get_brokerage_rate(product, side)
        if rate_bps == 0:
            return 0.0
        brokerage = value * rate_bps / 10000
        cap = self._get_brokerage_cap(product)
        return min(brokerage, cap)

    def calculate_stt(self, value: float, product: ProductType, side: Side) -> float:
        """Calculate STT for a single leg."""
        rate_bps = STT_RATES.get(product, {Side.BUY: 0, Side.SELL: 0}).get(side, 0)
        return value * rate_bps / 10000

    def calculate_stamp_duty(self, value: float, product: ProductType, side: Side) -> float:
        """Calculate stamp duty for a single leg."""
        rate_bps = STAMP_DUTY_RATES.get(product, {Side.BUY: 0, Side.SELL: 0}).get(side, 0)
        return value * rate_bps / 10000

    def calculate_exchange_charges(self, value: float, product: ProductType) -> float:
        """Calculate exchange transaction charges for a single leg."""
        rate_bps = EXCHANGE_CHARGES.get(product, 0)
        return value * rate_bps / 10000

    def calculate_sebi_fee(self, value: float) -> float:
        """Calculate SEBI turnover fee."""
        return value * SEBI_TURNOVER_FEE / 10000

    def calculate_gst(self, brokerage: float, exchange_charges: float, sebi_fee: float) -> float:
        """Calculate GST on brokerage + exchange charges + SEBI fee."""
        taxable = brokerage + exchange_charges + sebi_fee
        return taxable * GST_RATE

    def estimate_leg(
        self,
        shares: int,
        price: float,
        side: Side,
        product: ProductType = ProductType.DELIVERY
    ) -> ChargeBreakdown:
        """Estimate charges for a single leg (buy or sell)."""
        value = shares * price
        brokerage = self.calculate_brokerage(value, product, side)
        stt = self.calculate_stt(value, product, side)
        stamp_duty = self.calculate_stamp_duty(value, product, side)
        exchange_charges = self.calculate_exchange_charges(value, product)
        sebi_fee = self.calculate_sebi_fee(value)
        gst = self.calculate_gst(brokerage, exchange_charges, sebi_fee)
        total = brokerage + stt + stamp_duty + exchange_charges + sebi_fee + gst
        return ChargeBreakdown(
            brokerage=brokerage,
            stt=stt,
            stamp_duty=stamp_duty,
            exchange_charges=exchange_charges,
            sebi_fee=sebi_fee,
            gst=gst,
            total=total,
        )

    def estimate_round_trip(
        self,
        shares: int,
        entry_price: float,
        exit_price: float,
        side: Side = Side.BUY,
        product: ProductType = ProductType.DELIVERY
    ) -> RoundTripResult:
        """
        Estimate charges for a complete round-trip trade.
        
        Args:
            shares: Number of shares/contracts
            entry_price: Entry price per share
            exit_price: Exit price per share
            side: BUY for long, SELL for short
            product: Product type (DELIVERY, INTRADAY, FUTURES, OPTIONS)
            
        Returns:
            RoundTripResult with detailed breakdown
        """
        if shares <= 0:
            raise ValueError("Shares must be positive")
        if entry_price <= 0 or exit_price <= 0:
            raise ValueError("Prices must be positive")

        entry_value = shares * entry_price
        exit_value = shares * exit_price

        # For long: buy at entry, sell at exit
        # For short: sell at entry, buy at exit
        if side == Side.BUY:
            entry_charges = self.estimate_leg(shares, entry_price, Side.BUY, product)
            exit_charges = self.estimate_leg(shares, exit_price, Side.SELL, product)
            gross_pnl = exit_value - entry_value
        else:
            entry_charges = self.estimate_leg(shares, entry_price, Side.SELL, product)
            exit_charges = self.estimate_leg(shares, exit_price, Side.BUY, product)
            gross_pnl = entry_value - exit_value

        total_charges = entry_charges.total + exit_charges.total
        net_pnl = gross_pnl - total_charges
        net_pnl_pct = net_pnl / entry_value if entry_value > 0 else 0

        return RoundTripResult(
            entry_value=entry_value,
            exit_value=exit_value,
            shares=shares,
            entry_price=entry_price,
            exit_price=exit_price,
            side=side,
            product=product,
            broker=self.broker,
            charges_entry=entry_charges,
            charges_exit=exit_charges,
            total_charges=total_charges,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            net_pnl_pct=net_pnl_pct,
        )

    def net_reward_risk(
        self,
        shares: int,
        entry_price: float,
        target_price: float,
        stop_price: float,
        side: Side = Side.BUY,
        product: ProductType = ProductType.DELIVERY
    ) -> float:
        """
        Calculate net reward:risk ratio after all charges.
        
        Returns net R:R where both target and stop are reduced by estimated charges.
        """
        target_result = self.estimate_round_trip(shares, entry_price, target_price, side, product)
        stop_result = self.estimate_round_trip(shares, entry_price, stop_price, side, product)
        
        net_target = target_result.net_pnl
        net_stop = abs(stop_result.net_pnl)
        
        if net_stop <= 0:
            return float('inf')
        return net_target / net_stop


# Convenience function for quick estimation
def quote(
    broker: str,
    buy_value: float,
    sell_value: float,
    product: str = "delivery",
    scrips: int = 1
) -> RoundTripResult:
    """
    Convenience function matching the existing recommender.costs.quote API.
    
    Args:
        broker: Broker name (zerodha, groww, upstox, angel_one, shoonya)
        buy_value: Total buy value in INR
        sell_value: Total sell value in INR
        product: "delivery", "intraday", "futures", "options"
        scrips: Number of scrips (used to derive shares if needed)
        
    Returns:
        RoundTripResult with net P&L and charge breakdown
    """
    model = CostModel(broker)
    product_enum = ProductType(product.lower())
    
    # Derive shares from buy_value assuming we can infer price
    # For simplicity, use a reference price
    if product_enum in (ProductType.FUTURES, ProductType.OPTIONS):
        # For F&O, use lot size approximation
        shares = max(1, int(buy_value / 100000))  # Rough approximation
        entry_price = buy_value / shares
        exit_price = sell_value / shares
    else:
        # For equity, assume we can get shares from context
        # Use a reasonable default
        shares = max(1, int(buy_value / 1000))
        entry_price = buy_value / shares
        exit_price = sell_value / shares
    
    return model.estimate_round_trip(
        shares=shares,
        entry_price=entry_price,
        exit_price=exit_price,
        side=Side.BUY,
        product=product_enum
    )