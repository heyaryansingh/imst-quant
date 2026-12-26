"""ADX/stochastic/Bollinger on flat data, and regime transition analysis."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

from imst_quant.trading.advanced_signals import (
    adx_trend_strength,
    bollinger_bands_signal,
    stochastic_signal,
)
from imst_quant.trading.regime_transitions import (
    RegimeTransition,
    RegimeType,
    detect_trend_regimes,
    detect_volatility_regimes,
    identify_transitions,
    regime_performance_stats,
    transition_impact_analysis,
)


def _ohlc(close):
    close = np.asarray(close, dtype=float)
    return pl.DataFrame({"close": close, "high": close + 1, "low": close - 1})


def test_adx_tells_trend_from_chop():
    trend = adx_trend_strength(_ohlc(np.arange(100, 160)))
    chop = adx_trend_strength(_ohlc([100, 101] * 60))
    assert trend["adx"].is_finite().all()
    assert trend["trend_strength"][-1] == "strong"
    assert chop["trend_strength"][-1] == "weak"


def test_flat_prices_give_no_signals():
    flat = pl.DataFrame({c: [10.0] * 40 for c in ("close", "high", "low")})
    assert adx_trend_strength(flat)["adx"].to_list() == [0.0] * 40
    assert bollinger_bands_signal(flat)["bb_signal"].to_list() == [0] * 40
    assert stochastic_signal(flat)["stoch_signal"].to_list() == [0] * 40


@pytest.fixture
def market():
    rng = np.random.default_rng(1)
    vol = np.repeat([0.005, 0.03, 0.005], 100)
    idx = pd.date_range("2023-01-02", periods=300, freq="B")
    return pd.Series(rng.normal(0, 1, 300) * vol, index=idx)


def test_volatility_regimes_are_causal(market):
    full = detect_volatility_regimes(market)
    early = detect_volatility_regimes(market[:150])
    pd.testing.assert_series_equal(full[:150], early)
    assert full.iloc[130] == RegimeType.HIGH_VOL.value


def test_regime_stats_pool_all_periods(market):
    regimes = detect_volatility_regimes(market)
    stats = regime_performance_stats(market, regimes)
    high, low = stats["high_volatility"], stats["low_volatility"]
    assert high.volatility > low.volatility
    assert high.duration_days == (regimes == "high_volatility").sum()
    assert high.duration_days + low.duration_days == regimes.notna().sum()
    assert identify_transitions(regimes)


def test_forward_returns_start_after_the_transition():
    idx = pd.date_range("2024-01-01", periods=30)
    returns = pd.Series(0.01, index=idx)
    returns.iloc[2] = 0.5  # transition day itself
    t = RegimeTransition(idx[2], RegimeType.LOW_VOL, RegimeType.HIGH_VOL, 1.0, "x", 0.0)
    row = transition_impact_analysis(returns, [t]).iloc[0]
    assert row["forward_1d"] == pytest.approx(0.01)
    assert row["forward_5d"] == pytest.approx(0.05)
    assert row["forward_20d"] == pytest.approx(0.20)


def test_trend_regimes_find_the_trend():
    rng = np.random.default_rng(0)
    chop = 100 + rng.normal(0, 1, 150)
    prices = pd.Series(np.concatenate([chop, 100 + np.arange(1, 101)]))
    regimes = detect_trend_regimes(prices)
    assert regimes[:49].isna().all()
    assert (regimes[-60:] == RegimeType.BULL_TREND.value).all()
