"""Daily backtesting engine for trading strategy evaluation.

A position is chosen from the forecast on a feature row and earns the *next*
row's ``return_1d`` for that asset. The row's own ``return_1d`` had already
happened when the forecast was made, so it is never credited to the strategy.

Example:
    >>> from imst_quant.trading.backtest import run_backtest
    >>> results = run_backtest(
    ...     features_path=Path("data/gold/features.parquet"),
    ...     predictions=predictions,
    ...     transaction_cost=0.001,
    ... )
    >>> print(f"Sharpe: {results['sharpe']:.2f}")
"""

from pathlib import Path
from typing import Dict

import polars as pl

from imst_quant.utils.risk_metrics import sharpe_ratio


def backtest_positions(
    features: pl.DataFrame,
    predictions: pl.DataFrame | None = None,
    transaction_cost: float = 0.001,
) -> pl.DataFrame:
    """Simulate one unit of notional per asset, long or short by forecast.

    Args:
        features: DataFrame with columns: date, asset_id, return_1d.
        predictions: Optional DataFrame with columns: date, asset_id, prob_up.
            Only the dates it spans are simulated. None means no positions.
        transaction_cost: Cost per unit of notional traded. It is charged on
            the change in position, so a flip costs two units and a held
            position costs nothing.

    Returns:
        One row per asset and date with a known next return: date, asset_id,
        signal, next_return, turnover, pnl.
    """
    # The next return is taken before trimming to the forecast span so that the
    # last forecast still earns its return.
    df = features.sort(["asset_id", "date"]).with_columns(
        pl.col("return_1d")
        .cast(pl.Float64)
        .fill_nan(None)
        .shift(-1)
        .over("asset_id")
        .alias("next_return")
    )
    if predictions is not None:
        df = df.join(
            predictions.select(["date", "asset_id", "prob_up"]),
            on=["date", "asset_id"],
            how="left",
            validate="m:1",
        ).filter(
            pl.col("date").is_between(
                pl.lit(predictions["date"].min()), pl.lit(predictions["date"].max())
            )
        )
        prob = pl.col("prob_up").fill_nan(None)
        signal = pl.when(prob > 0.5).then(1.0).when(prob < 0.5).then(-1.0).otherwise(0.0)
    else:
        signal = pl.lit(0.0)

    return (
        df.with_columns(signal.alias("signal"))
        .filter(pl.col("next_return").is_not_null())
        .sort(["asset_id", "date"])
        .with_columns(
            (pl.col("signal") - pl.col("signal").shift(1).over("asset_id").fill_null(0.0))
            .abs()
            .alias("turnover")
        )
        .with_columns(
            (
                pl.col("signal") * pl.col("next_return")
                - transaction_cost * pl.col("turnover")
            ).alias("pnl")
        )
        .select(["date", "asset_id", "signal", "next_return", "turnover", "pnl"])
    )


def daily_returns(positions: pl.DataFrame) -> pl.Series:
    """Equal-weight daily portfolio returns from :func:`backtest_positions`."""
    return positions.group_by("date").agg(pl.col("pnl").mean()).sort("date")["pnl"]


def summarize_positions(positions: pl.DataFrame) -> Dict[str, float | int]:
    """Aggregate :func:`backtest_positions` output into headline metrics."""
    held = positions.filter(pl.col("signal") != 0)
    return {
        "total_pnl": float(positions["pnl"].sum()),
        "sharpe": float(sharpe_ratio(daily_returns(positions))) if held.height else 0.0,
        "trades": int((positions["turnover"] > 0).sum()),
        "days": int(positions["date"].n_unique()),
        "hit_rate": (
            float((held["signal"] * held["next_return"] > 0).mean()) if held.height else 0.0
        ),
    }


def run_backtest(
    features_path: Path,
    predictions: pl.DataFrame | None = None,
    transaction_cost: float = 0.001,
) -> Dict[str, float | int]:
    """Backtest daily long/short forecasts against next-day returns.

    Args:
        features_path: Path to Parquet file containing features with
            columns: date, asset_id, return_1d.
        predictions: Optional DataFrame with columns: date, asset_id, prob_up.
            If None, uses a neutral (zero) signal for all days.
        transaction_cost: Cost per unit of notional traded (default: 0.1%).

    Returns:
        Dictionary containing:
            - total_pnl: Summed PnL, one unit of notional per asset
            - sharpe: Annualized Sharpe of equal-weight daily returns
            - trades: Number of position changes
            - days: Number of dates simulated
            - hit_rate: Share of held positions that made money before costs

    Example:
        >>> results = run_backtest(Path("features.parquet"), predictions)
        >>> print(f"Total PnL: {results['total_pnl']:.4f}")
    """
    df = pl.read_parquet(features_path)
    if "return_1d" not in df.columns:
        return {"total_pnl": 0.0, "sharpe": 0.0, "trades": 0, "days": 0, "hit_rate": 0.0}
    return summarize_positions(backtest_positions(df, predictions, transaction_cost))
