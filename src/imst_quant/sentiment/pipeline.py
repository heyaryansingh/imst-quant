"""Silver to sentiment aggregates pipeline."""

import json
from datetime import date as date_cls
from datetime import timedelta
from pathlib import Path
from typing import Dict, List

import polars as pl
import structlog

from .aggregation import aggregate_daily_sentiment
from .finbert import FinBERTAnalyzer
from .textblob import BaselineSentimentAnalyzer

logger = structlog.get_logger()

SENTIMENT_MODELS = ("textblob", "finbert")


def _previous_month(day: str) -> str:
    first = date_cls.fromisoformat(str(day)[:10]).replace(day=1)
    return (first - timedelta(days=1)).strftime("%Y-%m")


def _load_influence(influence_dir: Path, month: str) -> Dict[str, float]:
    try:
        from imst_quant.influence import load_influence_scores

        return load_influence_scores(Path(influence_dir), month)
    except Exception as e:
        logger.warning("influence_scores_unavailable", month=month, error=str(e))
        return {}


def _polarities(texts: List[str], analyzer) -> List[float]:
    if isinstance(analyzer, FinBERTAnalyzer):
        return [s.sentiment_score for s in analyzer.analyze_batch(texts)]
    return [analyzer.analyze(t).polarity for t in texts]


def silver_to_sentiment(
    silver_dir: Path,
    output_path: Path,
    date: str | None = None,
    influence_scores: Dict[str, float] | None = None,
    influence_dir: Path | None = None,
    as_of_month: str | None = None,
    model: str = "textblob",
) -> None:
    """
    Read silver posts, score their polarity, aggregate daily per asset.

    ``model`` is "textblob" (the paper's baseline) or "finbert", which raises if
    the model cannot be loaded rather than mixing two scales in one file.

    Output: Parquet with columns date, asset_id, sentiment_index, post_count, model.
    Posts are weighted by author influence when scores are available:
    ``influence_scores`` directly, one month's file with ``as_of_month``, or, with
    only ``influence_dir``, the latest month completed before each post's date.
    With ``date`` set, only that day's rows are replaced in an existing file.
    """
    if model not in SENTIMENT_MODELS:
        raise ValueError(f"model must be one of {SENTIMENT_MODELS}, got {model!r}")
    silver_dir = Path(silver_dir)
    output_path = Path(output_path)
    fixed_scores = influence_scores
    if fixed_scores is None and influence_dir and as_of_month:
        fixed_scores = _load_influence(influence_dir, as_of_month)
    monthly: Dict[str, Dict[str, float]] = {}

    def scores_for(day: str) -> Dict[str, float]:
        """Author weights usable on ``day``: scores from months already over."""
        if fixed_scores is not None or not influence_dir:
            return fixed_scores or {}
        month = _previous_month(day)
        if month not in monthly:
            # Authors too quiet for the influence graph weigh 1.0 in the average,
            # so scores (0-1) are added to that rather than ranking below it.
            monthly[month] = {
                a: 1.0 + s for a, s in _load_influence(influence_dir, month).items()
            }
        return monthly[month]

    silver_reddit = silver_dir / "reddit"
    if not silver_reddit.exists():
        logger.warning("silver_reddit_missing", path=str(silver_reddit))
        return

    parts = sorted(silver_reddit.glob("date=*/posts_enriched.parquet"))
    if date:
        parts = [p for p in parts if f"date={date}" in str(p)]

    analyzer = (
        FinBERTAnalyzer(fallback=False) if model == "finbert" else BaselineSentimentAnalyzer()
    )
    all_rows = []

    for part_path in parts:
        df = pl.read_parquet(part_path)
        if len(df) == 0:
            continue

        posts, texts = [], []
        for r in df.iter_rows(named=True):
            try:
                links = json.loads(r.get("entity_links", "[]"))
            except (json.JSONDecodeError, TypeError):
                links = []
            if not links:
                continue
            texts.append(
                r.get("cleaned_text", "") or f"{r.get('title','')} {r.get('selftext','')}"
            )
            posts.append((r.get("date", ""), str(r.get("author_id", "")), links))

        for (row_date, author_id, links), polarity in zip(posts, _polarities(texts, analyzer)):
            for link in links:
                asset_id = link.get("asset_id", "")
                if not asset_id:
                    continue
                all_rows.append({
                    "date": row_date,
                    "asset_id": asset_id,
                    "author_id": author_id,
                    "polarity": polarity,
                })

    if not all_rows:
        logger.info("no_posts_with_entities")
        return

    posts_df = pl.DataFrame(all_rows)
    dates = posts_df["date"].unique().to_list()
    results = []
    for d in dates:
        idx = aggregate_daily_sentiment(posts_df, d, scores_for(d))
        count_df = posts_df.filter(pl.col("date") == d).group_by("asset_id").agg(pl.len().alias("post_count"))
        for asset, sent in idx.items():
            count_row = count_df.filter(pl.col("asset_id") == asset)
            post_count = count_row["post_count"][0] if len(count_row) > 0 else 0
            results.append({
                "date": d,
                "asset_id": asset,
                "sentiment_index": sent,
                "post_count": post_count,
                "model": model,
            })

    if not results:
        return
    out_df = pl.DataFrame(results)
    if date and output_path.exists():
        # A single-day run refreshes that day and keeps the rest of the history.
        kept = pl.read_parquet(output_path).filter(~pl.col("date").is_in(dates))
        if "model" not in kept.columns:  # written before finbert was an option
            kept = kept.with_columns(model=pl.lit("textblob"))
        others = set(kept["model"].to_list()) - {model}
        if others:
            raise ValueError(
                f"{output_path} holds {'/'.join(sorted(others))} scores for other days; "
                f"rerun without a date to rescore every day with {model}"
            )
        out_df = pl.concat([kept, out_df], how="diagonal_relaxed")
    out_df = out_df.sort(["date", "asset_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(output_path, compression="zstd")
    logger.info("sentiment_written", path=str(output_path), rows=len(out_df))
