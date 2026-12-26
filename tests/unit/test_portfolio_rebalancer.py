"""Tests for PortfolioRebalancer weight solving and trade alignment."""

import numpy as np
import pandas as pd
import pytest

from imst_quant.trading.rebalancer import PortfolioRebalancer


@pytest.fixture
def returns() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0, [0.005, 0.01, 0.03], (500, 3)), columns=list("ABC"))


def test_risk_parity_equalizes_risk_shares(returns):
    w = PortfolioRebalancer().risk_parity(returns)
    contrib = w * (returns.cov() @ w)
    assert (contrib / contrib.sum()).to_numpy() == pytest.approx([1 / 3] * 3, abs=1e-3)
    assert w.sum() == pytest.approx(1.0)


def test_minimum_variance_matches_closed_form(returns):
    exact = np.linalg.solve(returns.cov().to_numpy(), np.ones(3))
    exact /= exact.sum()
    w = PortfolioRebalancer().minimum_variance(returns)
    assert w.to_numpy() == pytest.approx(exact, abs=1e-3)


def test_trades_are_matched_by_asset_not_position():
    trades = PortfolioRebalancer().calculate_rebalance_trades(
        pd.Series({"B": 0.7, "A": 0.3}), pd.Series({"A": 0.7, "B": 0.3}), 1000
    ).set_index("asset")
    assert trades.loc["A", "trade_value"] == pytest.approx(400)
    assert trades.loc["B", "trade_value"] == pytest.approx(-400)


def test_entries_and_exits_are_traded_and_trigger_a_rebalance():
    rb = PortfolioRebalancer()
    current, target = pd.Series({"A": 0.5, "OLD": 0.5}), pd.Series({"A": 0.5, "NEW": 0.5})
    needed, drift = rb.check_rebalance_needed(current, target)
    assert needed is True
    assert drift.to_dict() == {"A": 0.0, "OLD": 0.5, "NEW": 0.5}
    trades = rb.calculate_rebalance_trades(current, target, 1000).set_index("asset")
    assert trades["trade_value"].to_dict() == {"A": 0.0, "OLD": -500.0, "NEW": 500.0}
