"""Pipeline stages must not drop history or read the future."""

import json

import polars as pl

from imst_quant.influence.pipeline import load_influence_scores
from imst_quant.sentiment.pipeline import silver_to_sentiment
from imst_quant.storage.bronze import raw_to_bronze_market


def _raw(path, ticker, close, retrieved, volume=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{
        "ticker": ticker, "date": "2024-01-02", "close": close,
        "volume": volume, "retrieved_at": retrieved,
    }]))


def test_bronze_merges_overlapping_pulls(tmp_path):
    raw = tmp_path / "raw/market"
    _raw(raw / "equity_a.json", "AAPL", 101.0, "2024-02-01")
    _raw(raw / "equity_b.json", "JPM", 50.0, "2024-01-03", volume=None)
    _raw(raw / "equity_c.json", "AAPL", 100.0, "2024-01-03")
    (raw / "broken.json").write_text("{not json")
    raw_to_bronze_market(tmp_path / "raw", tmp_path / "bronze")
    df = pl.read_parquet(tmp_path / "bronze/market/date=2024-01-02/data.parquet")
    # Both tickers survive, and the newest AAPL pull wins whatever its filename.
    assert dict(df.select("ticker", "close").iter_rows()) == {"AAPL": 101.0, "JPM": 50.0}


def test_bronze_keeps_same_symbol_from_two_exchanges(tmp_path):
    raw = tmp_path / "raw/crypto"
    raw.mkdir(parents=True)
    for ex in ("binance", "kraken"):
        (raw / f"crypto_{ex}.json").write_text(json.dumps([{
            "exchange": ex, "symbol": "BTC/USDT", "timestamp": 1, "date": "2024-01-02",
            "close": 1.0, "retrieved_at": "x",
        }]))
    raw_to_bronze_market(tmp_path / "raw", tmp_path / "bronze")
    df = pl.read_parquet(tmp_path / "bronze/crypto/date=2024-01-02/data.parquet")
    assert sorted(df["exchange"]) == ["binance", "kraken"]


def _silver(root, day, text):
    out = root / "reddit" / f"date={day}"
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "author_id": ["a"], "date": [day], "cleaned_text": [text],
        "entity_links": [json.dumps([{"asset_id": "AAPL", "confidence": 1.0}])],
    }).write_parquet(out / "posts_enriched.parquet")


def test_single_day_sentiment_run_keeps_other_days(tmp_path):
    out = tmp_path / "sentiment.parquet"
    _silver(tmp_path, "2024-01-02", "great")
    _silver(tmp_path, "2024-01-03", "great")
    silver_to_sentiment(tmp_path, out)
    _silver(tmp_path, "2024-01-03", "terrible")
    silver_to_sentiment(tmp_path, out, date="2024-01-03")
    df = pl.read_parquet(out)
    assert df["date"].to_list() == ["2024-01-02", "2024-01-03"]
    assert df["sentiment_index"][0] > 0 > df["sentiment_index"][1]


def test_influence_scores_never_come_from_a_later_month(tmp_path):
    for month, score in (("2023-12", 0.1), ("2024-03", 0.9)):
        pl.DataFrame({"author_id": ["a"], "influence_score": [score]}).write_parquet(
            tmp_path / f"influence_{month}.parquet"
        )
    assert load_influence_scores(tmp_path, "2024-01") == {"a": 0.1}
    assert load_influence_scores(tmp_path, "2024-03") == {"a": 0.9}
    assert load_influence_scores(tmp_path, "2023-11") == {}


def test_sentiment_uses_last_completed_month_of_influence(tmp_path):
    for month, author in (("2023-12", "bull"), ("2024-01", "bear")):
        pl.DataFrame({"author_id": [author], "influence_score": [1.0]}).write_parquet(
            tmp_path / f"influence_{month}.parquet"
        )
    link = json.dumps([{"asset_id": "AAPL", "confidence": 1.0}])
    out = tmp_path / "reddit/date=2024-01-05"
    out.mkdir(parents=True)
    pl.DataFrame({
        "author_id": ["bull", "bear"], "date": ["2024-01-05"] * 2,
        "cleaned_text": ["great", "awful"], "entity_links": [link] * 2,
    }).write_parquet(out / "posts_enriched.parquet")

    def index(**kwargs):
        silver_to_sentiment(tmp_path, tmp_path / "s.parquet", **kwargs)
        return pl.read_parquet(tmp_path / "s.parquet")["sentiment_index"][0]

    # December's favourite counts double on 5 January; January's is not known yet.
    great, awful = 0.8, -1.0
    assert index() == (great + awful) / 2
    assert abs(index(influence_dir=tmp_path) - (2 * great + awful) / 3) < 1e-9
