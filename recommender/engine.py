"""Rank an NSE price panel into a trade sleeve and an investment sleeve.

The engine does not place orders. It turns recent closes into a capital
allocation that matches the investor's risk and horizon.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from recommender.costs import quote
from recommender.models import (
    InvestorProfile,
    LeftOut,
    NameScore,
    Recommendation,
    RecommendationBook,
)
from recommender.ranking.news.sentiment import classify

POLICIES = {
    "conservative": {"cash": 0.45, "max_weight": 0.10, "trade_budget": 0.20, "min_score": 0.60},
    "balanced": {"cash": 0.25, "max_weight": 0.16, "trade_budget": 0.40, "min_score": 0.50},
    "growth": {"cash": 0.10, "max_weight": 0.22, "trade_budget": 0.65, "min_score": 0.45},
}


def score_frame(
    ticker: str,
    frame: pd.DataFrame,
    sector: str = "other",
    news_sentiment: float = 0.0,
) -> NameScore | None:
    """Score one symbol. Returns None when there are fewer than 61 closes.
    
    Args:
        ticker: Stock ticker symbol
        frame: Price DataFrame with Close column
        sector: Industry sector
        news_sentiment: Fin-VADER sentiment score from news analysis [-1, 1]
    """
    if frame is None or frame.empty or "Close" not in frame.columns:
        return None
    close = frame["Close"]
    try:
        values = close.to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError):
        values = pd.to_numeric(close, errors="coerce").to_numpy(dtype="float64")
    values = values[~np.isnan(values)]
    if values.size < 61:
        return None

    # Every figure below is a window over the closes, so plain numpy slices do
    # the same work as the pandas Series calls without the per-frame overhead.
    last = float(values[-1])
    if last <= 0:
        return None
    ret_20 = float(last / values[-21] - 1)
    ret_60 = float(last / values[-61] - 1)
    returns = np.diff(values) / values[:-1]
    vol_20 = float(np.std(returns[-20:], ddof=1) * np.sqrt(252))
    if np.isnan(vol_20):
        vol_20 = 0.0
    average = float(values[-50:].mean())
    trend = last / average - 1 if average else 0.0
    peak = float(values[-60:].max())
    drawdown = last / peak - 1 if peak else 0.0
    
    sentiment_class = classify(news_sentiment)
    
    return NameScore(
        ticker=ticker,
        sector=sector,
        last_price=round(last, 2),
        ret_20=ret_20,
        ret_60=ret_60,
        vol_20=vol_20,
        trend=trend,
        drawdown=drawdown,
        trade_score=_trade_score(ret_20, vol_20, trend, news_sentiment),
        invest_score=_invest_score(ret_60, vol_20, drawdown, trend),
        news_sentiment=round(news_sentiment, 4),
        sentiment_class=sentiment_class,
    )


def recommend(
    frames: dict[str, pd.DataFrame],
    profile: InvestorProfile,
    sectors: dict[str, str] | None = None,
    regime: str | None = None,
    platform: str = "zerodha",
    max_loss_pct: float = 0.01,
    max_portfolio_loss_pct: float = 0.03,
    slippage_bps: float = 10.0,
    sentiment_scores: dict[str, float] | None = None,
) -> RecommendationBook:
    """Build a recommendation book from close-price frames.
    
    Args:
        frames: Dict mapping ticker -> price DataFrame
        profile: Investor profile with capital and risk preferences
        sectors: Optional dict mapping ticker -> sector
        regime: Market regime override (auto-detected if None)
        platform: Trading platform for cost calculations
        max_loss_pct: Maximum loss percentage per position
        max_portfolio_loss_pct: Maximum portfolio loss percentage
        slippage_bps: Slippage in basis points
        sentiment_scores: Optional dict mapping ticker -> Fin-VADER sentiment score
    """
    sectors = sectors or {}
    sentiment_scores = sentiment_scores or {}
    scored = []
    for ticker, frame in frames.items():
        sector = sectors.get(ticker, sectors.get(_bare(ticker), "other"))
        sentiment = sentiment_scores.get(ticker, 0.0)
        row = score_frame(ticker, frame, sector, sentiment)
        if row is not None:
            scored.append(row)

    if not scored:
        raise ValueError("no symbol had 60 closes to score")

    regime = regime or _infer_regime(scored)
    policy = dict(POLICIES[profile.risk])
    if profile.horizon == "trading":
        policy["trade_budget"] = 0.85
    elif profile.horizon == "investment":
        policy["trade_budget"] = 0.0
    if regime == "BEAR_TREND":
        policy["cash"] = min(0.70, policy["cash"] + 0.15)
        policy["trade_budget"] *= 0.5

    chosen = _select(scored, profile, policy)
    recommendations = [_size(row, sleeve, profile, policy, regime) for row, sleeve in chosen]
    recommendations.extend(_avoids(scored, {row.ticker for row, _ in chosen}, regime))
    if (
        not 0 < max_loss_pct <= 0.10
        or not 0 < max_portfolio_loss_pct <= 0.50
        or slippage_bps < 0
    ):
        raise ValueError("loss limits must be positive and within supported bounds; slippage non-negative")
    cash_amount, dropped = _allocate(
        recommendations, profile, policy["cash"], platform, max_loss_pct,
        slippage_bps, max_portfolio_loss_pct
    )
    dropped_ids = {id(item) for item, _ in dropped}
    recommendations = [item for item in recommendations if id(item) not in dropped_ids]
    for item in recommendations:
        if item.action == "buy" and item.shares == 0:
            item.action = "watch"
            item.weight = 0.0
            item.amount = 0.0
            item.reasons.append(
                "Not sized: the selected per-name or portfolio stop-loss budget cannot carry one whole share."
            )

    notes = [
        "Research ranking only. This book does not place a broker order.",
        f"Regime used for sizing: {regime.replace('_', ' ').title()}.",
    ]
    if regime == "BEAR_TREND":
        notes.append("A falling market raises cash and cuts the trading sleeve.")
    for item, needed in dropped:
        notes.append(
            f"{item.ticker} was left out: one share costs INR {item.last_price:,.0f}, "
            f"more than this book can put behind it at INR {profile.capital:,.0f}. "
            f"About INR {needed:,.0f} of capital would carry it."
        )
    left_out = sorted(
        (
            LeftOut(
                ticker=item.ticker,
                sector=item.sector,
                last_price=item.last_price,
                capital_needed=needed,
            )
            for item, needed in dropped
        ),
        key=lambda row: row.capital_needed,
    )
    return RecommendationBook(
        as_of=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        regime=regime,
        profile=profile,
        cash_weight=round(cash_amount / profile.capital, 4),
        cash_amount=round(cash_amount, 2),
        recommendations=recommendations,
        notes=notes,
        left_out=left_out,
    )


def _trade_score(
    ret_20: float, vol_20: float, trend: float, news_sentiment: float = 0.0
) -> float:
    """Calculate the swing-trade score.

    The four price factors keep the original 1.0 budget so a trade score is
    directly comparable to an investment score. Sentiment is then applied as a
    bounded adjustment (up to +/-0.15): a positive headline set can lift a
    borderline setup into the sleeve, and a negative one can veto it, without
    structurally starving the sleeve when no news is available.
    """
    score = 0.0

    # Momentum: 20-day return (35%)
    if ret_20 > 0.02:
        score += 0.35
    elif ret_20 < -0.02:
        score -= 0.10
    # Confirmation band: reward a real but not over-extended push (25%)
    if 0.03 <= ret_20 <= 0.18:
        score += 0.25
    # Trend: price relative to the 50-day average (25%)
    if trend > 0:
        score += 0.25
    elif trend < -0.02:
        score -= 0.10
    # Swing volatility band: a trade wants movement, but not chaos (15%)
    if 0.12 <= vol_20 <= 0.50:
        score += 0.15
    elif vol_20 > 0.50:
        score -= 0.10

    # News sentiment adjustment (Fin-VADER), bounded so it cannot dominate price.
    if news_sentiment > 0.15:
        score += 0.15
    elif news_sentiment < -0.15:
        score -= 0.15

    return round(max(-1.0, min(1.0, score)), 4)


def _invest_score(ret_60: float, vol_20: float, drawdown: float, trend: float) -> float:
    score = 0.0
    if ret_60 > 0.05:
        score += 0.35
    if trend > -0.02:
        score += 0.25
    if vol_20 < 0.30:
        score += 0.25
    if drawdown > -0.15:
        score += 0.15
    return round(score, 4)


def _infer_regime(scored: list[NameScore]) -> str:
    median = float(np.median([row.ret_20 for row in scored]))
    if median > 0.03:
        return "BULL_TREND"
    if median < -0.03:
        return "BEAR_TREND"
    return "SIDEWAYS"


def _select(scored: list[NameScore], profile: InvestorProfile, policy: dict) -> list[tuple[NameScore, str]]:
    min_score = policy["min_score"]
    trade_slots = int(round(profile.max_names * policy["trade_budget"]))
    invest_slots = profile.max_names - trade_slots
    if profile.horizon == "trading":
        invest_slots = max(0, profile.max_names - trade_slots)
    chosen: list[tuple[NameScore, str]] = []
    used_sectors: set[str] = set()

    def take(pool: list[NameScore], sleeve: str, slots: int) -> None:
        if slots <= 0:
            return
        ordered = sorted(pool, key=lambda row: row.trade_score if sleeve == "trade" else row.invest_score, reverse=True)
        for row in ordered:
            if len([item for item in chosen if item[1] == sleeve]) >= slots:
                return
            if any(picked.ticker == row.ticker for picked, _ in chosen):
                continue
            if row.sector in used_sectors and row.sector != "other":
                continue
            score = row.trade_score if sleeve == "trade" else row.invest_score
            if score < min_score:
                continue
            chosen.append((row, sleeve))
            used_sectors.add(row.sector)

    traders = [
        row for row in scored
        if _preferred(row, profile.horizon) == "trade" and row.trade_score >= min_score
    ]
    investors = [
        row for row in scored
        if _preferred(row, profile.horizon) == "invest" and row.invest_score >= min_score
    ]
    if profile.horizon != "investment":
        take(traders, "trade", trade_slots)
    if profile.horizon != "trading":
        take(investors, "invest", invest_slots)

    # Fill unused slots from the other sleeve when the preferred sleeve is thin.
    short = profile.max_names - len(chosen)
    if short > 0 and profile.horizon == "both":
        rest = [row for row in scored if not any(picked.ticker == row.ticker for picked, _ in chosen)]
        rest.sort(key=lambda row: max(row.trade_score, row.invest_score), reverse=True)
        for row in rest:
            if len(chosen) >= profile.max_names:
                break
            sleeve = "trade" if row.trade_score >= row.invest_score else "invest"
            score = row.trade_score if sleeve == "trade" else row.invest_score
            if score < min_score:
                continue
            chosen.append((row, sleeve))
    return chosen


def _preferred(row: NameScore, horizon: str) -> str:
    if horizon == "investment":
        return "invest"
    if horizon == "trading":
        return "trade"
    if row.trade_score > row.invest_score:
        return "trade"
    return "invest"


def _size(row: NameScore, sleeve: str, profile: InvestorProfile, policy: dict, regime: str) -> Recommendation:
    score = row.trade_score if sleeve == "trade" else row.invest_score
    daily = row.vol_20 / np.sqrt(252) if row.vol_20 else 0.02
    if sleeve == "trade":
        distance = float(np.clip(2 * daily, 0.04, 0.12))
        horizon = 15
        target = round(row.last_price * (1 + 2 * distance), 2)
    else:
        distance = float(np.clip(3 * daily, 0.08, 0.20))
        horizon = 180
        target = round(row.last_price * 1.20, 2)
    stop = round(row.last_price * (1 - distance), 2)
    return Recommendation(
        ticker=row.ticker,
        sector=row.sector,
        sleeve=sleeve,
        action="buy",
        score=score,
        weight=0.0,
        amount=0.0,
        shares=0,
        horizon_days=horizon,
        last_price=row.last_price,
        stop=stop,
        target=target,
        reasons=_reasons(row, sleeve, regime),
        risks=_risks(row, sleeve),
    )


def _fit_shares(
    item: Recommendation,
    amount: float,
    capital: float,
    platform: str,
    max_loss_pct: float,
    slippage_bps: float,
    max_portfolio_loss_pct: float,
    risk_used: float,
) -> int:
    """Largest whole-share count that fits the slice and every loss budget.

    Cost, loss at the stop and the combined portfolio risk all grow with the
    share count, so feasibility starts true and flips to false once. The old
    decrement-by-one walk cost one pricing pass per rejected share; a binary
    search over the same predicate reaches the identical answer in a dozen.
    """
    price = item.last_price
    ceiling = int(amount // price) if price else 0
    if ceiling <= 0:
        return 0
    entry = price * (1 + slippage_bps / 10_000)
    stop_fill = item.stop * (1 - slippage_bps / 10_000) if item.stop else price

    def feasible(shares: int) -> bool:
        ticket = shares * price
        buy_cost = quote(platform, ticket, product="delivery").side_total("buy")
        buy_value = entry * shares
        stop_value = stop_fill * shares
        stop_costs = quote(platform, buy_value, stop_value, "delivery").total
        loss_at_stop = max(0.0, buy_value - stop_value + stop_costs)
        return (
            ticket + buy_cost <= amount
            and loss_at_stop <= capital * max_loss_pct
            and risk_used + loss_at_stop <= capital * max_portfolio_loss_pct
        )

    if feasible(ceiling):
        return ceiling
    if not feasible(1):
        return 0
    low, high = 1, ceiling - 1
    while low < high:
        mid = (low + high + 1) // 2
        if feasible(mid):
            low = mid
        else:
            high = mid - 1
    return low


def _allocate(
    recommendations: list[Recommendation], profile: InvestorProfile, cash_floor: float,
    platform: str = "zerodha", max_loss_pct: float = 0.01, slippage_bps: float = 10.0,
    max_portfolio_loss_pct: float = 0.03,
) -> tuple[float, list[tuple[Recommendation, float]]]:
    """Size whole shares and return cash left plus each name the capital cannot buy.

    A dropped name carries the capital that would have bought it, so the page can
    tell the investor how far short they are instead of showing a silent zero.
    """
    buys = [item for item in recommendations if item.action == "buy"]
    cap = POLICIES[profile.risk]["max_weight"]
    dropped: list[tuple[Recommendation, float]] = []
    while buys:
        raw = np.array([max(item.score, 0.01) for item in buys], dtype=float)
        weights = np.minimum(raw / raw.sum() * (1 - cash_floor), cap)
        poor = [
            (item, float(weight))
            for item, weight in zip(buys, weights)
            if (
                not item.last_price
                or profile.capital * float(weight)
                < item.last_price + quote(platform, item.last_price, product="delivery").side_total("buy")
                or (
                    item.stop is not None
                    and max(
                        0.0,
                        item.last_price * (1 + slippage_bps / 10_000)
                        - item.stop * (1 - slippage_bps / 10_000)
                        + quote(
                            platform,
                            item.last_price * (1 + slippage_bps / 10_000),
                            item.stop * (1 - slippage_bps / 10_000),
                            "delivery",
                        ).total,
                    )
                    > profile.capital * max_loss_pct
                )
            )
        ]
        if not poor:
            for item, weight in zip(buys, weights):
                amount = profile.capital * float(weight)
                # The other rows' share counts do not move while one name is
                # being sized, so the risk already committed is a constant here.
                risk_used = sum(
                    _estimated_stop_loss(row, row.shares, platform, slippage_bps)
                    for row in buys if row.shares > 0 and row is not item
                )
                item.shares = _fit_shares(
                    item, amount, profile.capital, platform, max_loss_pct,
                    slippage_bps, max_portfolio_loss_pct, risk_used,
                )
                item.amount = round(item.shares * item.last_price, 2)
                item.weight = round(item.amount / profile.capital, 4)
            break
        # Drop one name at a time and re-spread. Dropping every rich name at once
        # can empty a book that would have carried most of its names after one cut.
        item, weight = max(poor, key=lambda pair: pair[0].last_price / pair[1])
        dropped.append((item, float(np.ceil(item.last_price / weight / 1000) * 1000)))
        buys = [row for row in buys if row is not item]
    return profile.capital - sum(item.amount for item in buys), dropped


def _estimated_stop_loss(item: Recommendation, shares: int, platform: str, slippage_bps: float) -> float:
    entry = item.last_price * (1 + slippage_bps / 10_000)
    stop = item.stop * (1 - slippage_bps / 10_000) if item.stop else item.last_price
    buy_value, sell_value = entry * shares, stop * shares
    return max(0.0, buy_value - sell_value + quote(platform, buy_value, sell_value, "delivery").total)


def _avoids(scored: list[NameScore], held: set[str], regime: str) -> list[Recommendation]:
    weak = [row for row in scored if row.ticker not in held and row.ret_60 < -0.08 and row.drawdown < -0.12]
    weak.sort(key=lambda row: row.ret_60)
    avoided = []
    for row in weak[:3]:
        avoided.append(
            Recommendation(
                ticker=row.ticker,
                sector=row.sector,
                sleeve="invest",
                action="avoid",
                score=round(max(row.trade_score, row.invest_score), 4),
                weight=0.0,
                amount=0.0,
                shares=0,
                horizon_days=0,
                last_price=row.last_price,
                stop=None,
                target=None,
                reasons=[
                    f"60-day return is {row.ret_60:.1%}.",
                    f"Price is {abs(row.drawdown):.1%} under its 60-day high.",
                ],
                risks=[f"Adding this name fights the {regime.replace('_', ' ').lower()} tape."],
            )
        )
    return avoided


def _reasons(row: NameScore, sleeve: str, regime: str) -> list[str]:
    lines = [f"Market regime is {regime.replace('_', ' ').lower()}."]
    if sleeve == "trade":
        lines.append(f"20-day return is {row.ret_20:.1%}.")
        if row.trend > 0:
            lines.append("Price is above its 50-day average.")
        if 0.12 <= row.vol_20 <= 0.50:
            lines.append(f"Annualized volatility is {row.vol_20:.0%}, inside the swing band.")
        if row.news_sentiment > 0.15:
            lines.append(f"News sentiment is positive ({row.news_sentiment:+.3f}, {row.sentiment_class}).")
        elif row.news_sentiment < -0.15:
            lines.append(f"News sentiment is negative ({row.news_sentiment:+.3f}). Consider avoiding.")
    else:
        lines.append(f"60-day return is {row.ret_60:.1%}.")
        if row.vol_20 < 0.30:
            lines.append(f"Annualized volatility is {row.vol_20:.0%}, suitable for a longer hold.")
        if row.drawdown > -0.15:
            lines.append(f"Drawdown from the 60-day high is only {abs(row.drawdown):.1%}.")
    return lines


def _risks(row: NameScore, sleeve: str) -> list[str]:
    risks = ["A stop-loss does not protect against a gap through that price."]
    if row.vol_20 >= 0.35:
        risks.append(f"Volatility is elevated at {row.vol_20:.0%} annualized.")
    if row.ret_20 > 0.15 and sleeve == "trade":
        risks.append("The 20-day run is already extended, so the stop is closer.")
    if sleeve == "invest":
        risks.append("Review this holding around the 180-day horizon rather than trading it.")
    if row.sentiment_class == "negative":
        risks.append(f"Negative news sentiment ({row.news_sentiment:.3f}) may create downside risk.")
    return risks


def _bare(ticker: str) -> str:
    return ticker.replace(".NS", "").replace(".BO", "")
