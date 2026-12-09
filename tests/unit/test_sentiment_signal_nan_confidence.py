"""NaN sentiment must not fire momentum/contrarian legs; min_confidence gates the composite."""

import polars as pl

from imst_quant.utils.sentiment_signals import (
    SentimentSignalConfig,
    composite_sentiment_signal,
    sentiment_extreme_signal,
    sentiment_momentum_signal,
)


def test_nan_sentiment_is_neutral():
    df = pl.DataFrame({"sentiment": [0.0, 0.1, float("nan"), 0.1, -0.9]})
    ext = sentiment_extreme_signal(df)
    assert ext["contrarian_signal"].to_list() == [0, 0, 0, 0, 1]
    assert ext["sentiment_extreme"].to_list() == [False, False, False, False, True]
    assert sentiment_momentum_signal(df, window=1)["sentiment_momentum_signal"].to_list() == [0, 1, 0, 0, -1]


def test_min_confidence_gates_composite():
    df = pl.DataFrame({"sentiment": [0.0, 0.0, 0.9, 0.9], "conf": [1.0, 1.0, 0.0, float("nan")]})
    out = composite_sentiment_signal(df, confidence_col="conf", config=SentimentSignalConfig(min_confidence=0.5))
    assert out["composite_sentiment_score"].to_list()[2:] == [0.0, 0.0]
    assert out["composite_sentiment_signal"].to_list()[2:] == [0, 0]
    # without a confidence column the extreme legs still count
    assert composite_sentiment_signal(df.drop("conf"))["composite_sentiment_score"][2] != 0
