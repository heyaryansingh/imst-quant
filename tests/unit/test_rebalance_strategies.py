"""Rebalancing instructions: untargeted holdings, lots, cost gate and schedules."""

from datetime import date, timedelta

import polars as pl
import pytest

from imst_quant.utils.rebalance_strategies import (
    calendar_rebalance,
    cost_aware_rebalance,
    threshold_rebalance,
    volatility_based_rebalance,
)

D = date(2024, 1, 2)


def _positions(rows):
    return pl.DataFrame(rows, schema=["date", "asset", "value"], orient="row")


@pytest.mark.parametrize(
    "rebalance", [calendar_rebalance, threshold_rebalance, cost_aware_rebalance]
)
def test_untargeted_holdings_are_sold_and_lots_summed(rebalance):
    df = _positions([(D, "A", 200.0), (D, "A", 200.0), (D, "B", 300.0), (D, "OLD", 300.0)])
    out = rebalance(df, {"A": 0.5, "B": 0.5})
    trades = dict(out.select("asset", "adjustment").iter_rows())
    assert trades == pytest.approx({"A": 100.0, "B": 200.0, "OLD": -300.0})


def test_untargeted_holding_alone_triggers_threshold():
    df = _positions([(D, "A", 960.0), (D, "OLD", 40.0)])
    assert threshold_rebalance(df, {"A": 1.0}, drift_threshold=0.05).is_empty()
    assert not threshold_rebalance(df, {"A": 1.0}, drift_threshold=0.03).is_empty()


def test_cost_gate_skips_small_drift():
    target = {"A": 0.5, "B": 0.5}
    small = _positions([(D, "A", 500.5), (D, "B", 499.5)])  # 0.1% of value misplaced
    large = _positions([(D, "A", 510.0), (D, "B", 490.0)])  # 2%
    assert cost_aware_rebalance(small, target).is_empty()
    assert cost_aware_rebalance(large, target).height == 2
    assert cost_aware_rebalance(large, target, min_improvement=0.03).is_empty()


def test_weekly_calendar_does_not_split_new_year_week():
    days = [date(2024, 12, 30) + timedelta(days=i) for i in range(5)]  # Mon-Fri
    df = _positions([(d, "A", 1.0) for d in days])
    out = calendar_rebalance(df, {"A": 1.0}, frequency="weekly")
    assert out["rebalance_date"].to_list() == [days[0]]


def test_volatility_schedule_uses_first_session_of_the_month():
    days = [date(2024, 5, 1) + timedelta(days=i) for i in range(100)]
    days = [d for d in days if d.weekday() < 5]
    df = pl.DataFrame({
        "date": days, "asset": ["A"] * len(days),
        "returns": [0.001 * (-1) ** i for i in range(len(days))],
    })
    out = volatility_based_rebalance(df, {"A": 1.0}, vol_window=5)
    assert out["date"].is_sorted()
    picked = out.filter("should_rebalance")["date"].to_list()
    # 1 June 2024 was a Saturday, so June's rebalance falls on Monday the 3rd.
    assert picked == [date(2024, 6, 3), date(2024, 7, 1), date(2024, 8, 1)]
