"""The recommender turns a price panel into a sized book."""

import pandas as pd
import pytest

from recommender.data import demo_frames, sector_map
from recommender.engine import recommend, score_frame
from recommender.models import InvestorProfile
from recommender.evaluation import evaluate_recommendations
from recommender.costs import quote
from recommender.returns import estimate_exit_scenarios


def _frame(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"Close": values})


def test_rising_name_outranks_a_falling_name():
    rising = score_frame("UP.NS", _line(100, 140), "it")
    falling = score_frame("DOWN.NS", _line(140, 80), "metal")
    assert rising is not None and falling is not None
    assert rising.invest_score > falling.invest_score
    assert falling.ret_60 < 0


def test_short_history_is_skipped():
    assert score_frame("SHORT.NS", _frame([100.0] * 20), "other") is None


def test_score_frame_requires_61_closes_for_60_session_return():
    assert score_frame("EDGE.NS", _frame([100.0] * 60), "other") is None
    assert score_frame("READY.NS", _frame([100.0] * 61), "other") is not None


def test_conservative_book_holds_more_cash_than_growth():
    frames = demo_frames()
    sectors = sector_map(list(frames))
    cautious = recommend(
        frames,
        InvestorProfile(capital=500_000, risk="conservative", horizon="investment", max_names=4),
        sectors=sectors,
        regime="SIDEWAYS",
    )
    growth = recommend(
        frames,
        InvestorProfile(capital=500_000, risk="growth", horizon="both", max_names=4),
        sectors=sectors,
        regime="BULL_TREND",
    )
    assert cautious.cash_weight > growth.cash_weight


def test_buy_weights_stay_inside_the_cap_and_cash_balances():
    profile = InvestorProfile(capital=500_000, risk="balanced", horizon="both", max_names=4)
    book = recommend(demo_frames(), profile, sectors=sector_map(), regime="BULL_TREND")
    buys = [item for item in book.recommendations if item.action == "buy" and item.shares > 0]
    assert buys
    assert all(item.weight <= 0.16 + 1e-9 for item in buys)
    spent = sum(item.amount for item in buys)
    assert abs(spent + book.cash_amount - profile.capital) < 1


def test_recommendation_budget_reserves_selected_broker_buy_charges():
    profile = InvestorProfile(capital=500_000, risk="balanced", horizon="both", max_names=4)
    book = recommend(demo_frames(), profile, sectors=sector_map(), regime="BULL_TREND", platform="groww")
    buys = [item for item in book.recommendations if item.action == "buy"]
    assert buys
    total_outlay = sum(
        item.amount + quote("groww", item.amount).side_total("buy")
        for item in buys
    )
    assert total_outlay <= profile.capital
    assert total_outlay > sum(item.amount for item in buys)


def test_exit_scenario_estimates_include_broker_buy_and_sell_charges():
    profile = InvestorProfile(capital=500_000, risk="balanced", horizon="both", max_names=4)
    book = recommend(demo_frames(), profile, sectors=sector_map(), regime="BULL_TREND")
    pick = next(item for item in book.recommendations if item.action == "buy")
    result = estimate_exit_scenarios(pick, "groww")
    slipped_buy = pick.amount * 1.001
    assert result["buy_charges"] == quote("groww", slipped_buy).side_total("buy")
    assert result["stop_net"] < result["target_net"]
    assert result["target_net"] < (pick.target - pick.last_price) * pick.shares
    assert result["reference_entry"] == pick.last_price
    assert result["estimated_entry_fill"] == pytest.approx(pick.last_price * 1.001)
    assert result["shares"] == pick.shares
    assert result["estimated_buy_outlay"] == pytest.approx(
        pick.last_price * 1.001 * pick.shares + result["buy_charges"]
    )
    assert result["planned_stop"] == pick.stop
    assert result["planned_target"] == pick.target
    assert result["max_hold_days"] == pick.horizon_days
    assert result["net_reward_risk"] == pytest.approx(
        result["target_net"] / abs(result["stop_net"])
    )


def test_recommendation_shares_respect_max_loss_per_position():
    profile = InvestorProfile(capital=500_000, risk="growth", horizon="both", max_names=4)
    book = recommend(
        demo_frames(), profile, sectors=sector_map(), regime="BULL_TREND",
        platform="groww", max_loss_pct=0.01,
    )
    buys = [item for item in book.recommendations if item.action == "buy" and item.shares > 0]
    assert buys
    for item in buys:
        estimate = estimate_exit_scenarios(item, "groww")
        assert -estimate["stop_net"] <= profile.capital * 0.01 + 1


def test_recommendation_total_stop_risk_respects_portfolio_limit():
    profile = InvestorProfile(capital=500_000, risk="growth", horizon="both", max_names=6)
    book = recommend(
        demo_frames(), profile, sectors=sector_map(), regime="BULL_TREND",
        platform="groww", max_loss_pct=0.01, max_portfolio_loss_pct=0.03,
    )
    buys = [item for item in book.recommendations if item.action == "buy" and item.shares > 0]
    risk = sum(max(0, -estimate_exit_scenarios(item, "groww")["stop_net"]) for item in buys)
    assert risk <= profile.capital * 0.03 + 1
    assert all(item.shares > 0 for item in buys)
    assert all(item.action != "buy" or item.shares > 0 for item in book.recommendations)


def test_investment_horizon_does_not_open_trades():
    book = recommend(
        demo_frames(),
        InvestorProfile(capital=200_000, risk="balanced", horizon="investment", max_names=4),
        sectors=sector_map(),
        regime="BULL_TREND",
    )
    buys = [item for item in book.recommendations if item.action == "buy"]
    assert buys
    assert all(item.sleeve == "invest" for item in buys)
    assert all(item.horizon_days == 180 for item in buys)


def test_one_name_per_sector_when_the_book_has_room_to_choose():
    frames = {
        "TCS.NS": _line(100, 150),
        "INFY.NS": _line(100, 145),
        "HDFCBANK.NS": _line(100, 130),
    }
    book = recommend(
        frames,
        InvestorProfile(capital=300_000, risk="growth", horizon="investment", max_names=2),
        sectors=sector_map(list(frames)),
        regime="BULL_TREND",
    )
    buys = [item for item in book.recommendations if item.action == "buy"]
    sectors = {item.sector for item in buys}
    assert len(buys) == 2
    assert len(sectors) == 2


def test_falling_name_is_marked_avoid():
    frames = {"TATASTEEL.NS": _line(120, 70), "ITC.NS": _line(100, 130)}
    book = recommend(
        frames,
        InvestorProfile(capital=100_000, risk="balanced", horizon="investment", max_names=1),
        sectors={"TATASTEEL.NS": "metal", "ITC.NS": "fmcg"},
        regime="SIDEWAYS",
    )
    avoided = [item for item in book.recommendations if item.action == "avoid"]
    assert any(item.ticker == "TATASTEEL.NS" and item.amount == 0 for item in avoided)


def test_a_share_above_its_slice_is_left_out_not_sized_to_zero():
    frames = {"RICH.NS": _line(50_000, 60_000), "CHEAP.NS": _line(100, 140)}
    book = recommend(
        frames,
        InvestorProfile(capital=10_000, risk="balanced", horizon="both", max_names=2),
        sectors=sector_map(list(frames)),
        regime="BULL_TREND",
    )
    assert all(item.ticker != "RICH.NS" for item in book.recommendations)
    assert any("RICH.NS" in note for note in book.notes)
    assert [row.ticker for row in book.left_out] == ["RICH.NS"]
    assert book.left_out[0].capital_needed >= book.left_out[0].last_price
    buys = [item for item in book.recommendations if item.action == "buy"]
    assert buys
    assert all(item.shares >= 1 and item.amount >= item.last_price for item in buys)


def test_left_out_names_say_what_capital_would_carry_them():
    frames = {
        "RICH.NS": _line(50_000, 60_000),
        "MID.NS": _line(2_000, 2_600),
        "CHEAP.NS": _line(100, 140),
    }
    book = recommend(
        frames,
        InvestorProfile(capital=10_000, risk="balanced", horizon="both", max_names=3),
        sectors=sector_map(list(frames)),
        regime="BULL_TREND",
    )
    assert book.left_out
    assert all(row.capital_needed > book.profile.capital for row in book.left_out)
    assert [row.capital_needed for row in book.left_out] == sorted(
        row.capital_needed for row in book.left_out
    )


def test_dropping_one_rich_name_lets_the_rest_fit():
    frames = {
        "RELIANCE.NS": _line(70_000, 95_000),
        "ICICIBANK.NS": _line(70_000, 95_000),
        "TCS.NS": _line(70_000, 95_000),
        "ITC.NS": _line(70_000, 95_000),
        "LT.NS": _line(70_000, 95_000),
    }
    book = recommend(
        frames,
        InvestorProfile(capital=500_000, risk="growth", horizon="trading", max_names=6),
        sectors=sector_map(list(frames)),
        regime="BULL_TREND",
        max_portfolio_loss_pct=0.10,
    )
    buys = [item for item in book.recommendations if item.action == "buy"]
    assert len(buys) == 4
    assert len(book.left_out) == 1
    assert all(item.shares >= 1 and item.amount >= item.last_price for item in buys)


def test_no_buy_is_sized_to_zero_shares():
    frames = {
        "RICH.NS": _line(50_000, 60_000),
        "MID.NS": _line(2_000, 2_600),
        "CHEAP.NS": _line(100, 140),
    }
    sectors = sector_map(list(frames))
    for risk in ("conservative", "balanced", "growth"):
        for capital in (10_000, 50_000):
            book = recommend(
                frames,
                InvestorProfile(capital=capital, risk=risk, horizon="both", max_names=3),
                sectors=sectors,
                regime="BULL_TREND",
            )
            buys = [item for item in book.recommendations if item.action == "buy"]
            assert all(item.shares >= 1 for item in buys), (risk, capital)
            assert all(item.amount >= item.last_price for item in buys), (risk, capital)


def test_a_choppy_push_lands_in_the_trading_sleeve():
    book = recommend(
        demo_frames(),
        InvestorProfile(capital=500_000, risk="balanced", horizon="both", max_names=6),
        sectors=sector_map(),
        regime="BULL_TREND",
    )
    trades = [item for item in book.recommendations if item.action == "buy" and item.sleeve == "trade"]
    assert trades
    assert all(item.horizon_days == 15 for item in trades)


def test_bear_regime_raises_cash():
    frames = demo_frames()
    bull = recommend(
        frames,
        InvestorProfile(capital=500_000, risk="balanced", horizon="both"),
        sectors=sector_map(),
        regime="BULL_TREND",
    )
    bear = recommend(
        frames,
        InvestorProfile(capital=500_000, risk="balanced", horizon="both"),
        sectors=sector_map(),
        regime="BEAR_TREND",
    )
    assert bear.cash_weight > bull.cash_weight


def test_evaluation_enters_after_signal_and_reports_stop_loss_after_costs():
    frames = {
        "UP.NS": pd.DataFrame(
            {"Open": [100.0] * 61 + [110.0, 90.0], "Close": [100.0] * 61 + [110.0, 90.0],
             "High": [100.0] * 61 + [112.0, 95.0], "Low": [100.0] * 61 + [108.0, 80.0]},
            index=pd.bdate_range("2025-01-01", periods=63),
        )
    }
    report = evaluate_recommendations(
        frames,
        InvestorProfile(capital=100_000, risk="growth", horizon="investment", max_names=1),
        sectors={"UP.NS": "other"},
        warmup=61,
        step=1,
    )
    assert report["assumptions"]["entry"].startswith("next session open")
    assert report["closed_trades"] == 1
    trade = report["trades"][0]
    assert trade["entry_date"].startswith("2025-03-28")
    assert trade["exit_reason"] == "stop"
    assert trade["gross_pnl"] < 0
    assert trade["costs"] > 0
    assert trade["net_pnl"] < trade["gross_pnl"]
    assert report["ending_equity"] == pytest.approx(100_000 + report["net_pnl"], abs=0.02)


def test_evaluation_never_commits_more_than_capital_and_reports_drawdown():
    frames = {}
    for ticker in ("A.NS", "B.NS", "C.NS"):
        frames[ticker] = pd.DataFrame(
            {"Open": [100.0] * 65, "Close": [100.0] * 65,
             "High": [101.0] * 65, "Low": [99.0] * 65},
            index=pd.bdate_range("2025-01-01", periods=65),
        )
    report = evaluate_recommendations(
        frames,
        InvestorProfile(capital=10_000, risk="growth", horizon="both", max_names=3),
        sectors={"A.NS": "a", "B.NS": "b", "C.NS": "c"},
        warmup=61,
        step=1,
    )
    assert report["max_committed"] <= 10_000
    assert "max_drawdown_pct" in report
    assert report["portfolio_curve"]
    assert any(point["equity"] < 10_000 for point in report["portfolio_curve"])


def test_evaluation_marks_open_positions_daily_not_only_on_signal_dates():
    idx = pd.bdate_range("2025-01-01", periods=70)
    close = [100.0] * 62 + [100.0, 95.0, 90.0, 85.0, 80.0, 75.0, 70.0, 65.0]
    frames = {
        "UP.NS": pd.DataFrame(
            {"Open": close, "Close": close, "High": [p + 1 for p in close], "Low": [p - 1 for p in close]},
            index=idx,
        )
    }
    report = evaluate_recommendations(
        frames, InvestorProfile(capital=100_000, risk="growth", horizon="investment", max_names=1),
        sectors={"UP.NS": "other"}, warmup=61, step=5, slippage_bps=0,
    )
    dates = [point["date"] for point in report["portfolio_curve"]]
    assert len(dates) == report["coverage"]["usable_sessions"] - 62
    assert any(report["portfolio_curve"][i]["equity"] > report["portfolio_curve"][i + 1]["equity"]
               for i in range(len(report["portfolio_curve"]) - 1))


def test_evaluation_final_equity_includes_open_position_mark_to_market():
    idx = pd.bdate_range("2025-01-01", periods=66)
    close = [100.0] * 62 + [100.0, 101.0, 102.0, 103.0]
    frames = {"UP.NS": pd.DataFrame(
        {"Open": close, "Close": close, "High": [p + 0.1 for p in close],
         "Low": [p - 0.1 for p in close]}, index=idx,
    )}
    report = evaluate_recommendations(
        frames, InvestorProfile(capital=100_000, risk="growth", horizon="investment", max_names=1),
        sectors={"UP.NS": "other"}, warmup=61, step=100, slippage_bps=0,
    )
    assert report["ending_equity"] > 100_000
    assert report["net_pnl"] == pytest.approx(report["ending_equity"] - 100_000)
    assert report["realized_net_pnl"] == report["net_pnl"]
    assert report["trades"][0]["exit_reason"] == "data_end"


def test_evaluation_reports_history_coverage_and_selection_cutoff():
    idx = pd.bdate_range("2020-01-01", periods=90)
    frames = {
        ticker: pd.DataFrame(
            {"Open": [100 + i for i in range(90)], "Close": [100 + i for i in range(90)],
             "High": [101 + i for i in range(90)], "Low": [99 + i for i in range(90)]},
            index=idx,
        )
        for ticker in ("A.NS", "B.NS")
    }
    report = evaluate_recommendations(
        frames, InvestorProfile(capital=100_000, risk="growth", horizon="trading", max_names=2),
        warmup=61, step=5,
    )
    assert report["coverage"]["start"] == idx[0].isoformat()
    assert report["coverage"]["end"] == idx[-1].isoformat()
    assert report["coverage"]["symbols"] == 2
    assert report["coverage"]["usable_sessions"] == 90
    assert report["assumptions"]["selection_uses_data_through_signal_date"] is True


def test_evaluation_uses_selected_broker_for_recommendation_sizing(monkeypatch):
    import recommender.evaluation as evaluation

    seen = []
    original = evaluation.recommend

    def track_platform(*args, **kwargs):
        seen.append(kwargs.get("platform"))
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluation, "recommend", track_platform)
    frames = {"UP.NS": pd.DataFrame(
        {"Open": [100.0] * 63, "Close": [100.0] * 63, "High": [101.0] * 63, "Low": [99.0] * 63},
        index=pd.bdate_range("2025-01-01", periods=63),
    )}
    evaluate_recommendations(
        frames, InvestorProfile(capital=100_000, risk="growth", horizon="investment", max_names=1),
        warmup=61, step=1, platform="groww",
    )
    assert seen and set(seen) == {"groww"}


def _line(start: float, end: float, n: int = 80) -> pd.DataFrame:
    step = (end - start) / (n - 1)
    return _frame([start + step * i for i in range(n)])
