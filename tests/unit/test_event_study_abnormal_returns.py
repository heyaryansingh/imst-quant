"""EventStudyAnalyzer.calculate_abnormal_returns market-model correctness."""

from datetime import datetime

import numpy as np
import pandas as pd

from imst_quant.utils.event_analysis import EventStudyAnalyzer, EventType, MarketEvent


def _setup(event_pos, n=60, jump=0.05):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    mkt = rng.normal(0, 0.01, n)
    rets = pd.DataFrame({"A": 2 * mkt + rng.normal(0, 0.001, n), "B": mkt, "C": mkt}, index=dates)
    rets.iloc[event_pos, 0] += jump
    prices = 100 * (1 + rets).cumprod()
    event = MarketEvent("e", EventType.EARNINGS, "A", dates[event_pos], "AMC")
    return EventStudyAnalyzer(prices, [event]), event


def test_car_finite_when_estimation_touches_first_row():
    analyzer, event = _setup(event_pos=40)  # 120-bar window reaches the NaN row
    res = analyzer.calculate_abnormal_returns(event)
    assert np.isfinite(res["car"]) and np.isfinite(res["t_statistic"])


def test_t_stat_uses_residual_sigma():
    analyzer, event = _setup(event_pos=40)
    res = analyzer.calculate_abnormal_returns(event, event_window=(0, 0))
    # A 5% jump on ~0.1% idiosyncratic noise is overwhelmingly significant;
    # dividing by the raw ~2% return sigma would give t ~ 2.5.
    assert res["t_statistic"] > 10


def test_window_before_data_is_an_error_not_a_wrap():
    analyzer, event = _setup(event_pos=0)
    assert "error" in analyzer.calculate_abnormal_returns(event)
