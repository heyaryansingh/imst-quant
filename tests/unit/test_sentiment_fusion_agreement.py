"""Tests for source agreement, credibility and time handling in SentimentFusion."""

from datetime import datetime, timedelta, timezone

import pytest

from imst_quant.sentiment.fusion import (
    SentimentFusion,
    SentimentSignal,
    SentimentSource,
    detect_sentiment_divergence,
)

NOW = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)


def _signal(source, sentiment, credibility=1.0, when=NOW):
    return SentimentSignal(source, when, "X", sentiment, 0.9, 10, credibility)


def test_opposed_sources_have_zero_agreement_and_flag_divergence():
    signals = [_signal(SentimentSource.NEWS, 1.0), _signal(SentimentSource.REDDIT, -1.0)]
    fused = SentimentFusion().fuse_sentiment("X", signals, NOW)
    assert fused.source_agreement == pytest.approx(0.0)
    assert fused.confidence == pytest.approx(0.0)
    assert detect_sentiment_divergence(fused)


def test_aligned_sources_do_not_flag_divergence():
    signals = [_signal(SentimentSource.NEWS, 0.6), _signal(SentimentSource.REDDIT, 0.5)]
    fused = SentimentFusion().fuse_sentiment("X", signals, NOW)
    assert fused.source_agreement == pytest.approx(0.95)
    assert not detect_sentiment_divergence(fused)


def test_signal_credibility_counts_and_inputs_are_not_mutated():
    signals = [
        _signal(SentimentSource.NEWS, 1.0, credibility=0.1),
        _signal(SentimentSource.NEWS, -0.2, credibility=1.0),
    ]
    fused = SentimentFusion().fuse_sentiment("X", signals, NOW)
    assert fused.time_weighted_sentiment == pytest.approx((0.1 - 0.2) / 1.1)
    assert [s.credibility for s in signals] == [0.1, 1.0]


def test_aware_timestamps_nan_scores_and_future_signals():
    fusion = SentimentFusion()
    signals = [
        _signal(SentimentSource.NEWS, 0.4),
        _signal(SentimentSource.REDDIT, float("nan")),
    ]
    assert fusion.fuse_sentiment("X", signals).sentiment > 0  # default clock, aware input
    assert fusion.calculate_time_weight(NOW + timedelta(hours=48), NOW) == 1.0


def test_empty_report_does_not_crash():
    assert SentimentFusion().create_fusion_report({}).empty
