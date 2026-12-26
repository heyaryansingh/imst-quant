"""Tests for order guards and account valuation in the paper trading simulator."""

import pytest

from imst_quant.paper_trading.simulator import (
    OrderStatus,
    PaperTradingSimulator,
    SimulatorConfig,
)


def _sim(**config) -> PaperTradingSimulator:
    defaults = {"slippage_bps": 0.0, "commission_per_share": 0.0, "min_commission": 0.0}
    return PaperTradingSimulator(100_000.0, SimulatorConfig(**{**defaults, **config}))


def test_position_limit_blocks_growth_but_not_reduction():
    sim = _sim(max_position_value=10_000.0)
    assert sim.submit_order("X", 100, "buy", 90.0).status == OrderStatus.FILLED
    blocked = sim.submit_order("X", 50, "buy", 90.0)
    assert blocked.status == OrderStatus.REJECTED
    assert blocked.reject_reason == "position_limit"
    # Price doubled: the position is over the limit, and trimming must still work
    assert sim.submit_order("X", 10, "sell", 180.0).status == OrderStatus.FILLED
    # ...but flipping into an oversized short must not
    assert sim.submit_order("X", 300, "sell", 180.0).status == OrderStatus.REJECTED
    assert sim.positions["X"].quantity == 90


@pytest.mark.parametrize("price", [float("nan"), float("inf"), 0.0, -5.0])
def test_bad_prices_are_refused(price):
    sim = _sim()
    with pytest.raises(ValueError, match="Price"):
        sim.submit_order("X", 1, "buy", price)
    assert sim.cash == 100_000.0


def test_unpriced_position_is_carried_at_cost():
    sim = _sim()
    sim.submit_order("X", 100, "buy", 100.0)
    sim.submit_order("Y", 100, "buy", 50.0)
    summary = sim.get_account_summary({"X": 110.0})
    assert summary["total_equity"] == pytest.approx(101_000.0)
    assert summary["return_pct"] == pytest.approx(1.0)
    assert summary["unpriced_symbols"] == ["Y"]


def test_same_second_orders_get_distinct_ids():
    sim = _sim()
    ids = {sim.submit_order("X", 1, "buy", 10.0).order_id for _ in range(5)}
    assert len(ids) == 5
