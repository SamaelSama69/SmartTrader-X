"""
Performance Report Generator
Calculates advanced metrics like Sharpe Ratio, Drawdowns, and Equity Curve.
"""
import logging

import numpy as np
import pandas as pd
import plotly.express as px

logger = logging.getLogger(__name__)

# An unlevered cash-equity position cannot lose more than its full value. A
# stored return beyond this bound is a corrupt/sentinel fill (for example a
# mocked price written during a test run), not a real outcome, so it is
# excluded from headline metrics rather than allowed to poison the equity curve.
MAX_ABSOLUTE_RETURN = 1.0


def _clean_returns(closed: pd.DataFrame) -> pd.Series:
    """Return trade returns in fraction units, dropping impossible values."""
    returns = pd.to_numeric(closed.get("pnl_pct"), errors="coerce")
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    return returns[returns.abs() <= MAX_ABSOLUTE_RETURN]


class PerformanceReport:
    @staticmethod
    def generate_metrics(trades: list, initial_capital: float = 100000.0):
        if not trades:
            return None

        df = pd.DataFrame(trades)
        if "pnl_pct" not in df.columns:
            return None

        closed_trades = df[df["status"] == "CLOSED"].copy()
        if closed_trades.empty:
            return {"status": "No closed trades yet"}

        if "closed_at" in closed_trades.columns:
            closed_trades = closed_trades.sort_values("closed_at")

        returns = _clean_returns(closed_trades)
        excluded = len(closed_trades) - len(returns)
        if returns.empty:
            return {"status": "No valid closed trades to report"}

        wins = returns[returns > 0]
        losses = returns[returns < 0]
        win_rate = len(wins) / len(returns)

        # Compounding, not a sum of percentages: a +10% and -10% year is -1%,
        # not 0%. Clamp the lower bound so a -100% trade zeroes the book.
        equity_growth = float(np.prod(1.0 + returns.to_numpy()))
        total_return = max(-1.0, equity_growth - 1.0)
        avg_return = float(returns.mean())

        std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
        sharpe = (avg_return / std * np.sqrt(252)) if std > 0 else 0.0
        # Guard against a handful of near-identical trades producing an
        # unbounded annualized figure.
        sharpe = float(np.clip(sharpe, -10.0, 10.0))

        equity_curve = (1.0 + returns).cumprod()
        running_max = equity_curve.cummax()
        drawdown = (equity_curve - running_max) / running_max
        max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0

        gross_gain = float(wins.sum())
        gross_loss = float(abs(losses.sum()))
        profit_factor = (gross_gain / gross_loss) if gross_loss > 0 else float("inf")

        return {
            "total_trades": len(df),
            "closed_trades": len(returns),
            "excluded_trades": excluded,
            "win_rate": f"{win_rate:.1%}",
            "total_return": f"{total_return:.2%}",
            "avg_return": f"{avg_return:.2%}",
            "sharpe_ratio": f"{sharpe:.2f}",
            "max_drawdown": f"{max_drawdown:.2%}",
            "profit_factor": f"{profit_factor:.2f}" if np.isfinite(profit_factor) else "Inf",
            "ending_equity": round(initial_capital * equity_growth, 2),
        }

    @staticmethod
    def plot_equity_curve(trades: list, initial_capital: float = 100000.0):
        if not trades:
            return None
        df = pd.DataFrame(trades)
        closed = df[df["status"] == "CLOSED"].copy()
        if closed.empty or "pnl_pct" not in closed.columns:
            return None

        if "closed_at" in closed.columns:
            closed = closed.sort_values("closed_at")
        returns = pd.to_numeric(closed["pnl_pct"], errors="coerce")
        closed = closed.assign(_ret=returns)
        closed = closed[
            closed["_ret"].notna() & (closed["_ret"].abs() <= MAX_ABSOLUTE_RETURN)
        ]
        if len(closed) < 2:
            # A one-point "curve" is a misleading flat line; wait for a second
            # closed trade before drawing the equity path.
            return None

        # Compound the returns so the curve stays positive and mirrors the
        # headline total return. A corrupt -812% fill can no longer drag the
        # portfolio to -1.5M.
        closed["equity"] = initial_capital * (1.0 + closed["_ret"]).cumprod()

        fig = px.line(
            closed,
            x="closed_at",
            y="equity",
            title="Equity Curve (Paper Portfolio)",
            template="plotly_dark",
            color_discrete_sequence=["#34D399"],
        )
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Portfolio Value (INR)",
            xaxis_tickformat="%d %b %Y",
        )
        return fig
