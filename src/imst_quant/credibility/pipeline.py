"""Credibility score pipeline for author reliability assessment.

This module implements the credibility scoring pipeline (CRED-01 to CRED-04)
which evaluates the reliability of social media authors based on their
posting history, engagement patterns, and behavior anomalies.

The pipeline includes:
    - CRED-01: Author profile building from historical posts
    - CRED-02: Credibility score computation per author
    - CRED-03: Brigade detection for coordinated manipulation
    - CRED-04: Aggregate manipulation risk scoring

Functions:
    run_credibility_pipeline: Score authors and assets, write both to Parquet
    compute_credibility_scores: Calculate per-author credibility scores
    detect_brigade: Identify coordinated posting patterns
    get_manipulation_risk: Compute overall manipulation risk

Example:
    >>> from pathlib import Path
    >>> from imst_quant.credibility.pipeline import compute_credibility_scores
    >>> scores = compute_credibility_scores(
    ...     silver_dir=Path("data/silver"),
    ...     output_path=Path("data/credibility/scores.parquet"),
    ...     date="2026-04-01"
    ... )
    >>> print(f"Scored {len(scores)} authors")
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict

import polars as pl
import structlog

from .profiler import AuthorProfiler

logger = structlog.get_logger()

# storage.raw gives every deleted account this one id; it is not an author.
DELETED_AUTHOR_ID = hashlib.sha256(b"[deleted]").hexdigest()


def _load_posts(silver_dir: Path, date: str | None = None) -> pl.DataFrame:
    parts = sorted((Path(silver_dir) / "reddit").glob("date=*/posts_enriched.parquet"))
    if date:
        parts = [p for p in parts if p.parent.name == f"date={date}"]
    if not parts:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(p) for p in parts], how="diagonal_relaxed").filter(
        pl.col("author_id").cast(pl.Utf8) != DELETED_AUTHOR_ID
    )


def _score_authors(posts: pl.DataFrame) -> Dict[str, float]:
    profiler = AuthorProfiler()
    return {
        str(aid): profiler.build_profile(str(aid), author_posts).credibility_score
        for (aid,), author_posts in posts.partition_by("author_id", as_dict=True).items()
    }


def compute_credibility_scores(
    silver_dir: Path,
    output_path: Path | None = None,
    date: str | None = None,
) -> Dict[str, float]:
    """Compute credibility scores per author from silver-layer posts.

    Reads enriched posts from the silver layer, builds author profiles
    using the AuthorProfiler, and calculates credibility scores based
    on posting patterns, engagement metrics, and historical reliability.

    Args:
        silver_dir: Path to silver layer data directory containing
            reddit/date=*/posts_enriched.parquet files.
        output_path: Optional path to write credibility scores as Parquet.
            Parent directories are created if needed.
        date: Optional date filter (YYYY-MM-DD format). If provided,
            only processes posts from that specific date.

    Returns:
        Dictionary mapping author_id (str) to credibility_score (float).
        Scores range from 0.0 (low credibility) to 1.0 (high credibility).
        Returns empty dict if no data found.

    Example:
        >>> scores = compute_credibility_scores(Path("silver"), date="2026-04-01")
        >>> low_cred = [a for a, s in scores.items() if s < 0.3]
    """
    posts = _load_posts(silver_dir, date)
    if posts.is_empty():
        return {}
    scores = _score_authors(posts)

    if output_path:
        out_df = pl.DataFrame([
            {"author_id": aid, "credibility_score": s}
            for aid, s in scores.items()
        ])
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        out_df.write_parquet(output_path)
        logger.info("credibility_written", path=str(output_path), authors=len(scores))

    return scores


def detect_brigade(
    df: pl.DataFrame,
    time_window_min: int = 60,
    min_shared: int = 3,
) -> Dict[str, float]:
    """Detect coordinated posting patterns indicative of brigading (CRED-03).

    One busy hour on a popular ticker is news, not a brigade. What gives a group
    away is the *same* accounts turning up together again and again, so an
    author's partners are those who posted about the same asset within the time
    window on at least ``min_shared`` separate posts of each of the two.

    Args:
        df: DataFrame with columns 'author_id', 'asset', 'created_utc'
            (Unix seconds).
        time_window_min: How close in time two posts must be, in minutes.
        min_shared: Joint posts needed before two authors count as partners.

    Returns:
        Dictionary mapping author_id to brigade_score (0.0-1.0): the share of
        the author's posts made alongside a partner. Authors without partners
        are left out.
    """
    window = time_window_min * 60
    posts = (
        df.select(
            pl.col("author_id").cast(pl.Utf8),
            pl.col("asset"),
            pl.col("created_utc").cast(pl.Float64).fill_nan(None),
        )
        .drop_nulls()
        .sort(["asset", "created_utc"])
    )
    # ponytail: compares every pair inside a window, fine for tracked subreddits;
    # cap the window's size if one asset ever sees thousands of posts an hour.
    # Keyed by post, so one post naming three assets is one joint post, not three.
    companions: Dict[tuple, set] = defaultdict(set)
    for group in posts.partition_by("asset", maintain_order=True):
        authors = group["author_id"].to_list()
        times = group["created_utc"].to_list()
        lo = hi = 0
        for author, t in zip(authors, times):
            while times[lo] < t - window:
                lo += 1
            while hi < len(times) and times[hi] <= t + window:
                hi += 1
            companions[author, t] |= set(authors[lo:hi]) - {author}

    shared = Counter((a, b) for (a, _), others in companions.items() for b in others)
    totals = Counter(a for a, _ in companions)
    joint = Counter(
        a
        for (a, _), others in companions.items()
        if any(shared[a, b] >= min_shared and shared[b, a] >= min_shared for b in others)
    )
    return {a: n / totals[a] for a, n in joint.items()}


def _posts_by_asset(posts: pl.DataFrame) -> pl.DataFrame:
    """One row per post and linked asset: author_id, asset, created_utc."""
    rows = []
    for r in posts.iter_rows(named=True):
        try:
            links = json.loads(r.get("entity_links") or "[]")
        except (json.JSONDecodeError, TypeError):
            continue
        rows += [
            (str(r["author_id"]), link["asset_id"], r.get("created_utc"))
            for link in links
            if link.get("asset_id")
        ]
    return pl.DataFrame(
        rows,
        schema={"author_id": pl.Utf8, "asset": pl.Utf8, "created_utc": pl.Float64},
        orient="row",
    )


def run_credibility_pipeline(
    silver_dir: Path,
    output_dir: Path,
    date: str | None = None,
    time_window_min: int = 60,
) -> pl.DataFrame:
    """Score every author, then every asset by who is talking about it.

    Writes ``author_credibility.parquet`` (author_id, credibility_score,
    brigade_score) and ``asset_manipulation_risk.parquet`` to ``output_dir``.

    Returns:
        Per-asset risk, highest first: asset, authors, brigade_authors,
        manipulation_risk. Empty if there are no silver posts.
    """
    schema = {
        "asset": pl.Utf8,
        "authors": pl.Int64,
        "brigade_authors": pl.Int64,
        "manipulation_risk": pl.Float64,
    }
    posts = _load_posts(silver_dir, date)
    if posts.is_empty():
        logger.warning("credibility_no_posts", silver_dir=str(silver_dir))
        return pl.DataFrame(schema=schema)

    scores = _score_authors(posts)
    mentions = _posts_by_asset(posts)
    brigade = detect_brigade(mentions, time_window_min)

    rows = []
    for (asset,), group in mentions.partition_by("asset", as_dict=True).items():
        authors = group["author_id"].unique().to_list()
        flags = {a: brigade[a] for a in authors if a in brigade}
        risk = get_manipulation_risk({a: scores[a] for a in authors}, flags)
        rows.append((asset, len(authors), len(flags), risk))
    risk_df = pl.DataFrame(rows, schema=schema, orient="row").sort(
        ["manipulation_risk", "asset"], descending=[True, False]
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [(a, s, brigade.get(a, 0.0)) for a, s in sorted(scores.items())],
        schema={"author_id": pl.Utf8, "credibility_score": pl.Float64, "brigade_score": pl.Float64},
        orient="row",
    ).write_parquet(output_dir / "author_credibility.parquet")
    risk_df.write_parquet(output_dir / "asset_manipulation_risk.parquet")
    logger.info(
        "credibility_pipeline_written",
        path=str(output_dir),
        authors=len(scores),
        brigade_authors=len(brigade),
    )
    return risk_df


def get_manipulation_risk(
    credibility_scores: Dict[str, float],
    brigade_flags: Dict[str, float],
) -> float:
    """Calculate aggregate manipulation risk score (CRED-04).

    Combines individual author credibility scores and brigade detection
    flags to produce an overall manipulation risk assessment for a
    given time period or asset.

    Args:
        credibility_scores: Dictionary of author_id -> credibility_score.
            Values should be 0.0-1.0 with higher meaning more credible.
        brigade_flags: Dictionary of author_id -> brigade_score from
            detect_brigade(). Authors missing here are not suspected.

    Returns:
        Manipulation risk score from 0.0 (low risk) to 1.0 (high risk).
        Each author counts for the worse of their two signals, distrust
        (1 - credibility) or brigading, averaged over authors. Returns 0.0
        if no credibility scores provided.

    Example:
        >>> scores = {"author1": 0.8, "author2": 0.6, "author3": 0.4}
        >>> risk = get_manipulation_risk(scores, {})
        >>> print(f"Risk: {risk:.2f}")  # Risk: 0.40
    """
    if not credibility_scores:
        return 0.0
    return sum(
        max(1.0 - cred, brigade_flags.get(author, 0.0))
        for author, cred in credibility_scores.items()
    ) / len(credibility_scores)
