"""Tests for joint hedge sizing and factor regression in DynamicHedger."""

import numpy as np
import pandas as pd
import pytest

from imst_quant.trading.dynamic_hedging import DynamicHedger, HedgeConfig


@pytest.fixture
def market() -> pd.Series:
    return pd.Series(np.random.default_rng(0).normal(0, 0.01, 400))


def _noisy(series, seed, scale=0.001):
    return series + np.random.default_rng(seed).normal(0, scale, len(series))


def test_similar_hedges_share_one_hedge_instead_of_stacking(market):
    book = {"A": _noisy(market, 1), "B": _noisy(market, 2)}
    candidates = {"SPY": _noisy(market, 3), "IVV": _noisy(market, 4), "VOO": _noisy(market, 5)}
    hedges = DynamicHedger().construct_portfolio_hedge(book, candidates)

    assert sum(hedges.values()) == pytest.approx(1.0, abs=0.05)  # was ~3
    port = (book["A"] + book["B"]) / 2
    hedged = port - sum(h * candidates[k] for k, h in hedges.items())
    assert hedged.var() < 0.05 * port.var()


def test_target_beta_exposure_is_left_unhedged(market):
    config = HedgeConfig(hedge_ratio_method="beta_adjusted", target_beta=0.4)
    candidates = {"SPY": _noisy(market, 3), "IVV": _noisy(market, 4)}
    hedges = DynamicHedger(config).construct_portfolio_hedge({"A": market}, candidates)
    assert sum(hedges.values()) == pytest.approx(0.6, abs=0.05)


def test_factor_betas_are_not_biased_by_alpha(market):
    factor = market + 0.01  # factor with a large mean
    exposures = DynamicHedger().calculate_factor_exposures(0.02 + 0.5 * factor, {"F": factor})
    assert exposures["F"] == pytest.approx(0.5)


def test_short_history_keeps_the_existing_hedge(market):
    result = DynamicHedger().optimize_dynamic_hedge(
        market.head(10), market.head(10), current_hedge_ratio=0.8
    )
    assert result["should_rebalance"] is False
    assert result["optimal_ratio"] == 0.8
    assert result["error"] == "insufficient_data"
