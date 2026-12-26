"""Tests for weighting and anomaly gating in RealtimeSentimentAggregator."""

from datetime import datetime, timedelta

import pytest

from imst_quant.streaming.realtime_sentiment import RealtimeSentimentAggregator

T0 = datetime(2026, 1, 5, 9)


def test_volume_does_not_rescale_the_sentiment():
    for volume in (10, 100, 5000):
        agg = RealtimeSentimentAggregator()
        agg.add_sentiment("X", T0, 0.5, volume=volume)
        assert agg.get_signal("X")["sentiment"] == pytest.approx(0.5)


def test_high_volume_and_influence_dominate_the_average():
    agg = RealtimeSentimentAggregator()
    agg.add_sentiment("X", T0, 0.8, volume=300, influence_score=1.0)
    agg.add_sentiment("X", T0, -0.4, volume=100, influence_score=0.5)
    # weights 3.0 and 0.5
    assert agg.get_signal("X")["sentiment"] == pytest.approx((3 * 0.8 - 0.5 * 0.4) / 3.5)


def test_zero_volume_only_is_neutral():
    agg = RealtimeSentimentAggregator()
    agg.add_sentiment("X", T0, 0.9, volume=0)
    signal = agg.get_signal("X")
    assert signal["sentiment"] == 0.0
    assert signal["volatility"] == 0.0


def test_anomaly_gate_counts_observations_not_reads():
    agg = RealtimeSentimentAggregator()
    for i in range(60):
        agg.add_sentiment("X", T0 + timedelta(minutes=i), 0.01 * (-1) ** i)
    agg.add_sentiment("X", T0 + timedelta(minutes=120), 0.9)
    # Enough history: the very first read must already flag the jump
    assert agg.get_signal("X")["anomaly_score"] > 0.5

    sparse = RealtimeSentimentAggregator()
    sparse.add_sentiment("X", T0, 0.0)
    sparse.add_sentiment("X", T0 + timedelta(minutes=60), 0.9)
    for _ in range(20):
        assert sparse.get_signal("X")["anomaly_score"] == 0.0
