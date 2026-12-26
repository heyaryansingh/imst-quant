"""Daily feature vectors with strict causality (FEAT-01 to FEAT-05)."""

from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import polars as pl
import structlog

logger = structlog.get_logger()

RELATED_STOCKS = {
    "AAPL": ["MSFT", "GOOGL", "META"],
    "JNJ": ["PFE", "MRK", "UNH"],
    "JPM": ["BAC", "GS", "MS"],
    "XOM": ["CVX", "COP", "SLB"],
}


def _load_closes(bronze_dir: Path) -> pl.DataFrame:
    """Load every usable close in the bronze market layer: ticker, date, close."""
    dfs = []
    for p in sorted((bronze_dir / "market").glob("date=*/data.parquet")):
        df = pl.read_parquet(p)
        ticker = next((c for c in ("ticker", "symbol") if c in df.columns), None)
        if ticker is None or "close" not in df.columns:
            continue
        dfs.append(
            df.select(
                pl.col(ticker).cast(pl.Utf8).alias("ticker"),
                pl.lit(p.parent.name.replace("date=", "")).alias("date"),
                pl.col("close").cast(pl.Float64),
            )
        )
    if not dfs:
        return pl.DataFrame(schema={"ticker": pl.Utf8, "date": pl.Utf8, "close": pl.Float64})
    return (
        pl.concat(dfs)
        .filter(pl.col("close").is_finite() & (pl.col("close") > 0))
        .unique(["ticker", "date"], keep="last")
        .sort(["ticker", "date"])
    )


def _returns_and_vol(df: pl.DataFrame) -> tuple:
    if len(df) < 2 or "close" not in df.columns:
        return 0.0, 0.0, 0.0
    df = df.sort("date")
    closes = df["close"].to_list()
    # A zero or missing close is a data-quality artifact, not a 100% loss --
    # drop any interval touching one rather than dividing by it or emitting
    # a -100% return.
    rets = [
        closes[i] / closes[i - 1] - 1
        for i in range(1, len(closes))
        if closes[i] and closes[i - 1]
    ]
    if not rets:
        return 0.0, 0.0, 0.0
    ret_1d = rets[-1]
    # Five trading days back is closes[-6]: indices -6..-1 span five intervals.
    ret_5d = (closes[-1] / closes[-6] - 1) if len(closes) >= 6 and closes[-6] else ret_1d
    mean_ret = sum(rets) / len(rets)
    vol = (sum((r - mean_ret) ** 2 for r in rets) / len(rets)) ** 0.5
    return ret_1d, ret_5d, vol


def _load_sentiment(sentiment: pl.DataFrame | None, asset: str, before: str) -> Dict:
    """Latest daily sentiment for ``asset`` from a day that ended before ``before``."""
    neutral = {"sentiment_index": 0.0, "post_count": 0}
    if sentiment is None:
        return neutral
    df = sentiment.filter((pl.col("asset_id") == asset) & (pl.col("date") < before))
    if len(df) == 0:
        return neutral
    row = df.sort("date").row(-1, named=True)
    return {
        "sentiment_index": row.get("sentiment_index", 0.0),
        "post_count": row.get("post_count", 0),
    }


def build_daily_features(
    bronze_dir: Path,
    sentiment_path: Path,
    output_path: Path,
    assets: List[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """Build gold feature vectors using only data from before each row's date.

    There is one row per trading day of each asset, plus one for the day after
    its last bar (the row a live forecast is made from). Weekends and holidays
    get no row: they would repeat the previous return and count it again in
    every downstream metric. A row needs two earlier closes, so that its
    ``return_1d`` is a real return.

    Args:
        bronze_dir: Bronze layer containing market/date=*/data.parquet.
        sentiment_path: Daily sentiment aggregates parquet (optional file).
        output_path: Where to write the features parquet.
        assets: Tickers to build rows for.
        start_date: First row date, YYYY-MM-DD (default: all history).
        end_date: Last row date, YYYY-MM-DD (default: day after the last bar).

    Returns:
        The features written, or an empty DataFrame if there is no market data.
    """
    bronze_dir = Path(bronze_dir)
    sentiment_path = Path(sentiment_path)
    output_path = Path(output_path)
    assets = assets or ["AAPL", "JNJ", "JPM", "XOM"]

    closes = {
        key[0]: df for key, df in _load_closes(bronze_dir).partition_by("ticker", as_dict=True).items()
    }
    sentiment = pl.read_parquet(sentiment_path) if sentiment_path.exists() else None

    def history(ticker: str, d: str) -> pl.DataFrame:
        """Closes from the 35 calendar days before ``d``, excluding ``d``."""
        since = (date.fromisoformat(d) - timedelta(days=35)).isoformat()
        return closes[ticker].filter((pl.col("date") >= since) & (pl.col("date") < d))

    rows = []
    for asset in assets:
        if asset not in closes:
            logger.warning("features_no_market_data", asset=asset)
            continue
        bar_dates = closes[asset]["date"].to_list()
        next_day = (date.fromisoformat(bar_dates[-1]) + timedelta(days=1)).isoformat()
        related = RELATED_STOCKS.get(asset, [])[:3]
        missing = [r for r in related if r not in closes]
        if missing:
            logger.warning("features_related_missing", asset=asset, missing=missing)

        for d in [*bar_dates, next_day]:
            if (start_date and d < start_date) or (end_date and d > end_date):
                continue
            market = history(asset, d)
            if len(market) < 2:
                continue
            ret_1d, ret_5d, vol_30d = _returns_and_vol(market)
            related_returns = [
                _returns_and_vol(history(r, d))[0] if r in closes else 0.0 for r in related
            ]
            related_returns += [0.0] * (3 - len(related_returns))
            sent = _load_sentiment(sentiment, asset, d)

            rows.append({
                "date": d,
                "asset_id": asset,
                "return_1d": ret_1d,
                "return_5d": ret_5d,
                "volatility_30d": vol_30d,
                "related_return_1": related_returns[0],
                "related_return_2": related_returns[1],
                "related_return_3": related_returns[2],
                "sentiment_index": sent["sentiment_index"],
                "post_count": sent["post_count"],
            })

    if not rows:
        return pl.DataFrame()

    df = pl.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    logger.info("features_written", path=str(output_path), rows=len(df))
    return df


class FeatureBuilder:
    """Build feature vectors (wrapper)."""

    def build_features(
        self,
        bronze_dir: Path,
        sentiment_path: Path,
        output_path: Path,
        assets: List[str] | None = None,
    ) -> pl.DataFrame:
        return build_daily_features(bronze_dir, sentiment_path, output_path, assets)
