"""Tests for drawdown dating, opening losses and streaks in backtest_utils."""

import polars as pl
import pytest

from imst_quant.utils.backtest_utils import (
    calculate_consecutive_outcomes,
    find_drawdown_periods,
    generate_equity_curve,
    generate_performance_summary,
)


def test_gradual_decline_is_one_drawdown_from_the_true_peak():
    # 97.5 beats the bar before the threshold breach (97) but not the 100 peak
    periods = find_drawdown_periods(pl.Series([100.0, 97.0, 94.0, 97.5, 93.0, 101.0]))
    assert len(periods) == 1
    assert periods[0]["start_idx"] == 0
    assert periods[0]["trough_idx"] == 4
    assert periods[0]["end_idx"] == 5
    assert periods[0]["duration"] == 5
    assert periods[0]["depth"] == pytest.approx(0.07)


def test_second_drawdown_starts_at_the_new_peak():
    periods = find_drawdown_periods(pl.Series([100.0, 90.0, 110.0, 108.0, 99.0]))
    assert [(p["start_idx"], p["end_idx"]) for p in periods] == [(0, 2), (2, None)]


def test_summary_drawdown_counts_an_opening_loss():
    equity = generate_equity_curve(pl.Series([-0.10, 0.05]), initial_capital=10_000)
    summary = generate_performance_summary(equity, initial_capital=10_000)
    assert summary["max_drawdown"] == pytest.approx(0.10)
    assert summary["total_periods"] == 2


def test_breakeven_trade_ends_the_current_streak():
    streaks = calculate_consecutive_outcomes(pl.DataFrame({"pnl": [10, 20, 0]}))
    assert streaks == {"current_streak": 0, "max_win_streak": 2, "max_loss_streak": 0}
