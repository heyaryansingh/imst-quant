"""Portfolio rebalancing strategy implementations.

This module provides various rebalancing strategies for portfolio management,
including calendar-based, threshold-based, and dynamic rebalancing approaches.

Functions:
    calendar_rebalance: Time-based rebalancing (monthly, quarterly, etc.)
    threshold_rebalance: Rebalance when allocations drift beyond threshold
    volatility_based_rebalance: Adjust frequency based on market volatility
    cost_aware_rebalance: Minimize transaction costs in rebalancing
    simulate_policy: Net returns, turnover and cost of one policy over history
"""

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import polars as pl


def _book(
    snapshot: pl.DataFrame, target_weights: Dict[str, float], asset_col: str, value_col: str
) -> Tuple[float, Dict[str, Tuple[float, float]]]:
    """Total value and {asset: (current weight, target weight)} for one date.

    Several lots of an asset are summed. Holdings without a target get target 0,
    so the adjustments sell them and always net to zero.
    """
    held: Dict[str, float] = {}
    for asset, value in snapshot.select(asset_col, value_col).iter_rows():
        held[asset] = held.get(asset, 0.0) + (value or 0.0)
    total = sum(held.values())
    if total <= 0:
        return total, {}
    return total, {
        a: (held.get(a, 0.0) / total, target_weights.get(a, 0.0))
        for a in [*target_weights, *(a for a in held if a not in target_weights)]
    }


def calendar_rebalance(
    df: pl.DataFrame,
    target_weights: Dict[str, float],
    frequency: str = "monthly",
    date_col: str = "date",
    asset_col: str = "asset",
    value_col: str = "value",
) -> pl.DataFrame:
    """Generate calendar-based rebalancing schedule.

    Args:
        df: DataFrame with portfolio positions over time
        target_weights: Dictionary mapping asset names to target weights
        frequency: Rebalancing frequency ('daily', 'weekly', 'monthly', 'quarterly')
        date_col: Column name for dates
        asset_col: Column name for asset identifiers
        value_col: Column name for position values

    Returns:
        DataFrame with rebalancing instructions including:
        - rebalance_date: Date of rebalancing
        - asset: Asset identifier
        - current_weight: Current portfolio weight
        - target_weight: Target weight
        - adjustment: Required position adjustment
    """
    if df.is_empty():
        return pl.DataFrame()

    # Determine rebalancing dates based on frequency
    df_with_period = df.with_columns(
        pl.col(date_col).dt.strftime(_get_period_format(frequency)).alias("period")
    )

    # Get first date of each period for rebalancing
    rebalance_dates = (
        df_with_period
        .group_by("period")
        .agg(pl.col(date_col).min().alias("rebalance_date"))
        .sort("rebalance_date")
    )

    # Calculate portfolio totals on rebalancing dates
    rebalancing_instructions = []

    for rebal_date in rebalance_dates["rebalance_date"]:
        # Get portfolio snapshot at rebalance date
        snapshot = df.filter(pl.col(date_col) == rebal_date)

        total_value, book = _book(snapshot, target_weights, asset_col, value_col)

        for asset, (current_weight, target_weight) in book.items():
            rebalancing_instructions.append({
                "rebalance_date": rebal_date,
                "asset": asset,
                "current_weight": current_weight,
                "target_weight": target_weight,
                "adjustment": (target_weight - current_weight) * total_value,
            })

    return pl.DataFrame(rebalancing_instructions)


def threshold_rebalance(
    df: pl.DataFrame,
    target_weights: Dict[str, float],
    drift_threshold: float = 0.05,
    date_col: str = "date",
    asset_col: str = "asset",
    value_col: str = "value",
) -> pl.DataFrame:
    """Generate threshold-based rebalancing triggers.

    Rebalances when any asset's weight drifts from target by more than threshold.

    Args:
        df: DataFrame with portfolio positions over time
        target_weights: Dictionary mapping asset names to target weights
        drift_threshold: Maximum allowed drift from target (e.g., 0.05 = 5%)
        date_col: Column name for dates
        asset_col: Column name for asset identifiers
        value_col: Column name for position values

    Returns:
        DataFrame with rebalancing triggers when threshold is exceeded
    """
    if df.is_empty():
        return pl.DataFrame()

    rebalance_signals = []

    for date in df[date_col].unique().sort():
        snapshot = df.filter(pl.col(date_col) == date)
        total_value, book = _book(snapshot, target_weights, asset_col, value_col)
        max_drift = max((abs(c - t) for c, t in book.values()), default=0.0)

        if max_drift > drift_threshold:
            for asset, (current_weight, target_weight) in book.items():
                rebalance_signals.append({
                    "rebalance_date": date,
                    "asset": asset,
                    "current_weight": current_weight,
                    "target_weight": target_weight,
                    "drift": abs(current_weight - target_weight),
                    "adjustment": (target_weight - current_weight) * total_value,
                    "max_drift": max_drift,
                })

    return pl.DataFrame(rebalance_signals) if rebalance_signals else pl.DataFrame()


def volatility_based_rebalance(
    df: pl.DataFrame,
    target_weights: Dict[str, float],
    vol_window: int = 20,
    vol_threshold_high: float = 0.02,
    vol_threshold_low: float = 0.01,
    date_col: str = "date",
    asset_col: str = "asset",
    returns_col: str = "returns",
) -> pl.DataFrame:
    """Adjust rebalancing frequency based on market volatility.

    Higher volatility triggers more frequent rebalancing.

    Args:
        df: DataFrame with returns data
        target_weights: Dictionary mapping asset names to target weights
        vol_window: Rolling window for volatility calculation
        vol_threshold_high: High volatility threshold (daily rebalance)
        vol_threshold_low: Low volatility threshold (monthly rebalance)
        date_col: Column name for dates
        asset_col: Column name for asset identifiers
        returns_col: Column name for returns

    Returns:
        DataFrame with volatility-adjusted rebalancing schedule
    """
    if df.is_empty():
        return pl.DataFrame()

    # Calculate rolling volatility for each asset
    df_vol = (
        df
        .sort([asset_col, date_col])
        .with_columns([
            pl.col(returns_col)
            .rolling_std(window_size=vol_window)
            .over(asset_col)
            .alias("volatility")
        ])
    )

    # Calculate portfolio-level volatility (equally weighted for simplicity)
    portfolio_vol = (
        df_vol
        .group_by(date_col)
        .agg(pl.col("volatility").mean().alias("portfolio_vol"))
        .sort(date_col)
    )

    # Determine rebalancing frequency based on volatility
    rebalance_schedule = []
    previous = None

    for row in portfolio_vol.iter_rows(named=True):
        date = row[date_col]
        vol = row["portfolio_vol"]
        last_session, previous = previous, date

        if vol is None:
            continue

        # Determine frequency based on volatility level
        if vol > vol_threshold_high:
            frequency = "daily"
        elif vol > vol_threshold_low:
            frequency = "weekly"
        else:
            frequency = "monthly"

        rebalance_schedule.append({
            "date": date,
            "portfolio_vol": vol,
            "frequency": frequency,
            "should_rebalance": _is_new_period(last_session, date, frequency),
        })

    return pl.DataFrame(rebalance_schedule)


def cost_aware_rebalance(
    df: pl.DataFrame,
    target_weights: Dict[str, float],
    transaction_cost_pct: float = 0.001,
    min_improvement: float = 0.002,
    date_col: str = "date",
    asset_col: str = "asset",
    value_col: str = "value",
) -> pl.DataFrame:
    """Minimize transaction costs in rebalancing decisions.

    Only rebalances when the weight misallocation removed, net of transaction
    costs, exceeds ``min_improvement`` of portfolio value.

    Args:
        df: DataFrame with portfolio positions
        target_weights: Dictionary mapping asset names to target weights
        transaction_cost_pct: Transaction cost as percentage (e.g., 0.001 = 0.1%)
        min_improvement: Net improvement needed to trade, as a fraction of
            portfolio value (e.g., 0.002 = 0.2%)
        date_col: Column name for dates
        asset_col: Column name for asset identifiers
        value_col: Column name for position values

    Returns:
        DataFrame with cost-efficient rebalancing instructions
    """
    if df.is_empty():
        return pl.DataFrame()

    cost_efficient_rebalancing = []

    for date in df[date_col].unique().sort():
        snapshot = df.filter(pl.col(date_col) == date)
        total_value, book = _book(snapshot, target_weights, asset_col, value_col)

        # Dollars held in the wrong place, all of which would have to be traded
        expected_benefit = sum(abs(c - t) for c, t in book.values()) * total_value
        net_benefit = expected_benefit * (1 - transaction_cost_pct)

        if net_benefit > min_improvement * total_value:
            for asset, (current_weight, target_weight) in book.items():
                adjustment = (target_weight - current_weight) * total_value
                cost_efficient_rebalancing.append({
                    "rebalance_date": date,
                    "asset": asset,
                    "current_weight": current_weight,
                    "target_weight": target_weight,
                    "adjustment": adjustment,
                    "transaction_cost": abs(adjustment) * transaction_cost_pct,
                    "expected_benefit": expected_benefit,
                    "net_benefit": net_benefit,
                })

    return pl.DataFrame(cost_efficient_rebalancing) if cost_efficient_rebalancing else pl.DataFrame()


def simulate_policy(
    dates: Sequence[Any],
    returns: np.ndarray,
    target_weights: np.ndarray,
    frequency: Optional[str] = None,
    band: Optional[float] = None,
    cost_bps: float = 10.0,
) -> Dict[str, Any]:
    """Hold target weights over history under one rebalancing policy.

    Weights drift with returns. Trades happen at the close, on the last session
    of each ``frequency`` period and whenever a weight is more than ``band`` from
    target; with neither, the portfolio is bought once and left alone. Costs are
    charged on the dollars traded, excluding the initial purchase.

    Args:
        dates: Session dates in order, one per row of ``returns``.
        returns: Simple returns, sessions x assets.
        target_weights: Target weight per asset, summing to 1.
        frequency: 'daily', 'weekly', 'monthly', 'quarterly', 'yearly' or None.
        band: Largest tolerated absolute weight drift, or None.
        cost_bps: Cost per dollar traded in basis points.

    Returns:
        Dict with net ``returns`` per session, ``rebalances``, ``turnover`` (sum of
        traded value over portfolio value), ``cost`` (sum of cost over portfolio
        value) and ``max_drift`` (largest weight drift seen at a close).
    """
    target = np.asarray(target_weights, dtype=float)
    if frequency:
        periods = pl.Series(dates).dt.strftime(_get_period_format(frequency)).to_list()
        # The last row is excluded: nothing shows whether its period ended there.
        due = [a != b for a, b in zip(periods, periods[1:])] + [False]
    else:
        due = [False] * len(returns)

    weights = target.copy()
    net = np.empty(len(returns))
    rebalances, turnover, cost, max_drift = 0, 0.0, 0.0, 0.0
    for t, r in enumerate(returns):
        growth = 1.0 + float(weights @ r)
        if growth <= 0:
            raise ValueError(f"portfolio lost everything on {dates[t]}")
        weights = weights * (1.0 + r) / growth
        drift = float(np.abs(weights - target).max())
        max_drift = max(max_drift, drift)
        if due[t] or (band is not None and drift > band):
            traded = float(np.abs(weights - target).sum())
            fee = traded * cost_bps / 10_000
            growth *= 1.0 - fee
            rebalances += 1
            turnover += traded
            cost += fee
            weights = target.copy()
        net[t] = growth - 1.0
    return {
        "returns": net,
        "rebalances": rebalances,
        "turnover": turnover,
        "cost": cost,
        "max_drift": max_drift,
    }


def _get_period_format(frequency: str) -> str:
    """Get date format string for period grouping."""
    formats = {
        "daily": "%Y-%m-%d",
        "weekly": "%G-W%V",  # ISO week, so the week of 1 January is not split in two
        "monthly": "%Y-%m",
        "quarterly": "%Y-Q%q",
        "yearly": "%Y",
    }
    return formats.get(frequency, "%Y-%m")


def _is_new_period(previous, date, frequency: str) -> bool:
    """True on the first session of each period, whatever weekday or day of month it is."""
    fmt = _get_period_format(frequency)
    return previous is None or previous.strftime(fmt) != date.strftime(fmt)
