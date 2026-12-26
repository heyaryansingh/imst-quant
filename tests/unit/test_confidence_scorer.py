"""Tests for direction, look-ahead and index handling in SignalConfidenceScorer."""

import numpy as np
import pandas as pd
import pytest

from imst_quant.trading.confidence_scorer import SignalConfidenceScorer


@pytest.fixture
def scorer() -> SignalConfidenceScorer:
    return SignalConfidenceScorer()


def test_probability_only_supports_its_own_direction(scorer):
    def score(signal, prob):
        return scorer.score_signal(signal, prob, 0.0, 0.0, 0.0)

    assert score(1, 0.9) == pytest.approx(score(-1, 0.1)) == pytest.approx(0.32)
    assert score(1, 0.1) == 0.0
    assert score(-1, 0.9) == 0.0
    assert score(1, float("nan")) == 0.0


def test_volatility_score_does_not_see_the_future(scorer):
    rng = np.random.default_rng(1)
    calm = rng.normal(0, 0.01, 80)
    full = pd.DataFrame({"returns": np.concatenate([calm, rng.normal(0, 0.10, 80)])})
    past = scorer.volatility_regime_score(full.iloc[:80])
    pd.testing.assert_series_equal(scorer.volatility_regime_score(full).iloc[:80], past)


def test_repeated_dates_across_assets_are_scored_per_row(scorer):
    df = pd.DataFrame(
        {
            "signal": [1, -1, 0, 1],
            "rsi_signal": [1, 1, 1, 1],
            "macd_signal": [1, -1, 1, 0],
            "close": [100.0, 101.0, 102.0, 103.0],
            "volume": [10.0, 20.0, 30.0, 40.0],
        },
        index=["d1", "d1", "d2", "d2"],
    )
    assert scorer.technical_agreement_score(df).tolist() == [1.0, 0.5, 0.0, 0.5]
    volume = scorer.volume_confirmation_score(df, lookback=2)
    assert volume.tolist() == pytest.approx([0.5, 20 / 15 / 2 + 0.1, 0.0, 40 / 35 / 2 + 10 / 102])


def test_position_size_rejects_nan_and_handles_full_threshold(scorer):
    assert scorer.confidence_based_position_size(float("nan")) == 0.0
    assert scorer.confidence_based_position_size(1.0, min_confidence=1.0) == pytest.approx(0.2)
