"""Trade pattern detection and position analytics on small hand-checked logs."""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from imst_quant.trading.position_analytics import (
    Position,
    analyze_positions,
    entry_timing_quality,
    hold_time_performance,
    position_size_correlation,
    profit_factor_by_size_quintile,
)
from imst_quant.trading.trade_patterns import (
    analyze_consecutive_trades,
    cluster_trades_by_behavior,
    identify_overtrading_periods,
    pattern_summary,
)

T0 = datetime(2024, 1, 1, 10)


def _log(per_day):
    """One row per trade, given the number of trades on each consecutive day."""
    return pd.DataFrame([
        {"entry_time": T0 + timedelta(days=d, minutes=i), "pnl": 1.0 if i % 2 else -1.0}
        for d, n in enumerate(per_day) for i in range(n)
    ])


def test_overtrading_burst_is_flagged_and_normal_days_are_not():
    flagged = identify_overtrading_periods(_log([2, 2, 2, 2, 12, 2, 3]))
    assert flagged["trade_count"].to_list() == [12]
    assert identify_overtrading_periods(_log([2, 3, 2, 3, 2, 3, 4])).empty
    assert identify_overtrading_periods(_log([9])).empty  # nothing to compare with


def test_summary_works_on_a_plain_log_without_changing_it():
    log = _log([2, 2, 2, 2, 12])
    before = log.copy()
    kinds = {p.pattern_type for p in pattern_summary(log)}
    assert "overtrading" in kinds
    pd.testing.assert_frame_equal(log, before)


def test_losing_days_are_not_recommended():
    log = _log([4, 4, 4]).assign(pnl=-1.0)
    assert "day_of_week" not in {p.pattern_type for p in pattern_summary(log)}


def test_consecutive_trades_ignore_index_labels():
    log = pd.DataFrame({"pnl": [1, 1, -1, 1, 1, -1]})
    expected = analyze_consecutive_trades(log, max_lag=1)[1]
    assert expected["win_after_win"] == pytest.approx(2 / 4)
    assert expected["loss_after_loss"] == 0.0
    relabelled = log.set_axis([50, 3, 7, 900, 1, 2])
    assert analyze_consecutive_trades(relabelled, max_lag=1)[1] == expected


def test_clustering_handles_constant_and_missing_features():
    log = pd.DataFrame({
        "pnl": [1.0, 1.1, 0.9, None], "hold_duration_hours": [2.0] * 4, "position_size": [10] * 4,
    }, index=[5, 5, 6, 7])
    out = cluster_trades_by_behavior(log, eps=3)
    assert out["cluster"].to_list() == [0, 0, 0, -1]
    assert "cluster" not in log


def _pos(pnl, hours=1.0, qty=10, exit_price=101.0, side="long"):
    return Position("X", T0, T0 + timedelta(hours=hours), 100.0, exit_price, qty, side, pnl)


def test_breakeven_ends_a_losing_streak():
    m = analyze_positions([_pos(p) for p in (-1, 0, -1, -1, 0, 2)])
    assert (m.max_consecutive_losses, m.max_consecutive_wins) == (2, 1)


def test_equal_sizes_do_not_crash():
    positions = [_pos(p) for p in (1, -1, 1, -1, 1, -1)]
    assert set(profit_factor_by_size_quintile(positions)) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
    assert position_size_correlation(positions) == (0.0, 1.0)


def test_instant_exits_are_counted():
    assert hold_time_performance([_pos(1, hours=0), _pos(1, hours=1)])["count"].to_list() == [2]


@pytest.mark.parametrize("side, exit_price, missed", [
    ("long", 95.0, 0.10),  # sold a loser at 95, day's high was 105
    ("short", 95.0, 0.05),  # covered at 95, day's low was 90
])
def test_missed_profit_is_measured_from_the_exit(side, exit_price, missed):
    market = pd.DataFrame({
        "date": [pd.Timestamp(T0.date())], "symbol": ["X"],
        "open": [100.0], "high": [105.0], "low": [90.0], "close": [95.0],
    })
    out = entry_timing_quality([_pos(-1, exit_price=exit_price, side=side)], market)
    assert out["missed_profit_pct"] == pytest.approx(missed)
