"""Feature rows: one per trading day, only past data, peers included."""

import polars as pl
import pytest

from imst_quant.features import build_daily_features

# Thu, Fri, Mon, Tue
BARS = {
    "2024-01-04": {"AAPL": 100.0, "MSFT": 50.0},
    "2024-01-05": {"AAPL": 110.0, "MSFT": 51.0},
    "2024-01-08": {"AAPL": 99.0, "MSFT": 51.0},
    "2024-01-09": {"AAPL": 99.0, "MSFT": 51.0},
}


@pytest.fixture
def bronze(tmp_path):
    for d, closes in BARS.items():
        out = tmp_path / "market" / f"date={d}"
        out.mkdir(parents=True)
        pl.DataFrame({"ticker": list(closes), "close": list(closes.values())}).write_parquet(
            out / "data.parquet"
        )
    return tmp_path


def _build(bronze, **kwargs):
    return build_daily_features(
        bronze, bronze / "sentiment.parquet", bronze / "gold/f.parquet", assets=["AAPL"], **kwargs
    )


def test_one_row_per_trading_day_plus_the_next_day(bronze):
    df = _build(bronze)
    # No Saturday/Sunday rows repeating Friday's return.
    assert df["date"].to_list() == ["2024-01-08", "2024-01-09", "2024-01-10"]
    assert df["return_1d"].to_list() == pytest.approx([0.10, -0.10, 0.0])


def test_related_returns_are_populated(bronze):
    row = _build(bronze).row(0, named=True)
    assert row["related_return_1"] == pytest.approx(51.0 / 50.0 - 1)
    assert row["related_return_2"] == 0.0  # GOOGL not ingested


def test_same_day_sentiment_is_not_used(bronze):
    pl.DataFrame(
        {
            "date": ["2024-01-06", "2024-01-08"],
            "asset_id": ["AAPL", "AAPL"],
            "sentiment_index": [0.2, 0.9],
            "post_count": [3, 7],
        }
    ).write_parquet(bronze / "sentiment.parquet")
    df = _build(bronze)
    # Monday's posts run past Monday's close, so Monday's row gets the weekend's.
    assert df["sentiment_index"].to_list() == [0.2, 0.9, 0.9]


def test_date_bounds_and_unknown_asset(bronze):
    df = _build(bronze, start_date="2024-01-09", end_date="2024-01-09")
    assert df["date"].to_list() == ["2024-01-09"]
    empty = build_daily_features(bronze, bronze / "s", bronze / "x.parquet", assets=["ZZZ"])
    assert empty.is_empty()
    assert not (bronze / "x.parquet").exists()
