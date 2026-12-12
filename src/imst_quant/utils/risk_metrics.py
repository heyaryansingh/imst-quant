"""Risk metrics calculations for portfolio performance analysis.

This module provides standard quantitative finance risk metrics including
Sharpe ratio, Sortino ratio, maximum drawdown, Value at Risk (VaR),
and Calmar ratio. All metrics work with Polars DataFrames for performance.

Functions:
    downside_deviation: Root-mean-square shortfall below a target
    sharpe_ratio: Risk-adjusted return metric (excess return / volatility)
    sortino_ratio: Downside-risk-adjusted return metric
    max_drawdown: Maximum peak-to-trough decline
    value_at_risk: Historical VaR at specified confidence level
    calmar_ratio: Return over maximum drawdown ratio
    calculate_all_metrics: Compute all risk metrics at once

Example:
    >>> import polars as pl
    >>> from imst_quant.utils.risk_metrics import calculate_all_metrics
    >>> returns = pl.Series("returns", [0.01, -0.02, 0.015, -0.005, 0.02])
    >>> metrics = calculate_all_metrics(returns, risk_free_rate=0.0001)
    >>> print(f"Sharpe: {metrics['sharpe']:.4f}")
"""

from typing import Dict, Union

import numpy as np
import polars as pl



def _clean_returns(returns: Union[pl.Series, pl.DataFrame], return_col: str) -> pl.Series:
    """Pick the return series and drop null/NaN/inf periods.

    Polars sums, products and std propagate NaN, and ranks NaN above every
    threshold, so a single missing period otherwise turns Sharpe, drawdown,
    Omega etc. into NaN (or books it as a gain).
    """
    ret_series = returns[return_col] if isinstance(returns, pl.DataFrame) else returns
    ret_series = ret_series.cast(pl.Float64, strict=False).drop_nulls()
    return ret_series.filter(ret_series.is_finite())

def downside_deviation(returns, target: float = 0.0) -> float:
    """Calculate downside deviation: RMS shortfall below ``target``.

    The shortfall is averaged over *every* period, not just the losing ones.
    Using the standard deviation of the losing periods instead measures how
    much the losses differ from each other, so a strategy that loses an
    identical amount every single period scores as having no downside risk
    at all.

    Args:
        returns: Any sequence of period returns (polars Series, pandas
            Series, numpy array, or list). Non-finite values are ignored.
        target: Minimum acceptable return. Defaults to 0.0.

    Returns:
        Downside deviation in the same units as the input, per period.
        Returns 0.0 when no period falls below the target.

    Example:
        >>> downside_deviation([0.02, -0.01, 0.03, -0.01])
        0.007071067811865475
    """
    values = np.asarray(returns, dtype=float).ravel()
    values = values[np.isfinite(values)]

    if values.size == 0:
        return 0.0

    shortfalls = np.minimum(values - target, 0.0)
    return float(np.sqrt(np.mean(shortfalls ** 2)))


def sharpe_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    return_col: str = "returns",
) -> float:
    """Calculate annualized Sharpe ratio.

    The Sharpe ratio measures risk-adjusted returns by dividing excess
    returns (above risk-free rate) by standard deviation of returns.

    Args:
        returns: Series or DataFrame containing return data.
        risk_free_rate: Daily risk-free rate (default: 0).
        periods_per_year: Number of periods per year for annualization
            (252 for daily, 52 for weekly, 12 for monthly).
        return_col: Column name if returns is a DataFrame.

    Returns:
        Annualized Sharpe ratio. Returns 0.0 if standard deviation is zero.

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.005])
        >>> sharpe = sharpe_ratio(returns, risk_free_rate=0.0001)
        >>> print(f"Sharpe Ratio: {sharpe:.4f}")
    """
    ret_series = _clean_returns(returns, return_col)

    excess_returns = ret_series - risk_free_rate
    mean_excess = excess_returns.mean()
    std_dev = excess_returns.std()

    if std_dev is None or std_dev == 0:
        return 0.0

    return float((mean_excess / std_dev) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    return_col: str = "returns",
) -> float:
    """Calculate annualized Sortino ratio.

    The Sortino ratio is similar to Sharpe but uses downside deviation
    instead of total standard deviation, penalizing only negative volatility.

    Args:
        returns: Series or DataFrame containing return data.
        risk_free_rate: Daily risk-free rate (default: 0).
        periods_per_year: Number of periods per year for annualization.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Annualized Sortino ratio. Returns 0.0 if downside deviation is zero.

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.005])
        >>> sortino = sortino_ratio(returns, risk_free_rate=0.0001)
        >>> print(f"Sortino Ratio: {sortino:.4f}")
    """
    ret_series = _clean_returns(returns, return_col)

    excess_returns = ret_series - risk_free_rate
    mean_excess = excess_returns.mean()

    if mean_excess is None:
        return 0.0

    downside_dev = downside_deviation(excess_returns)

    if downside_dev == 0:
        # No period fell below zero: unbounded ratio, capped for reporting.
        return 100.0 if mean_excess > 0 else 0.0

    return float((mean_excess / downside_dev) * np.sqrt(periods_per_year))


def max_drawdown(
    returns: Union[pl.Series, pl.DataFrame],
    return_col: str = "returns",
) -> float:
    """Calculate maximum drawdown from peak equity.

    Maximum drawdown measures the largest peak-to-trough decline in
    cumulative returns, expressed as a positive decimal.

    Args:
        returns: Series or DataFrame containing return data.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Maximum drawdown as a positive decimal (e.g., 0.15 = 15% drawdown).

    Example:
        >>> returns = pl.Series([0.05, -0.10, 0.02, -0.15, 0.08])
        >>> mdd = max_drawdown(returns)
        >>> print(f"Max Drawdown: {mdd:.2%}")
    """
    ret_series = _clean_returns(returns, return_col)

    # Calculate cumulative returns (equity curve)
    cumulative = (1 + ret_series).cum_prod()

    # Running maximum, seeded with the starting equity of 1 so a loss in
    # the first period counts as a drawdown
    running_max = cumulative.cum_max().clip(lower_bound=1.0)

    # Drawdown at each point
    drawdowns = (running_max - cumulative) / running_max

    max_dd = drawdowns.max()
    return float(max_dd) if max_dd is not None else 0.0


def value_at_risk(
    returns: Union[pl.Series, pl.DataFrame],
    confidence_level: float = 0.95,
    return_col: str = "returns",
) -> float:
    """Calculate historical Value at Risk (VaR).

    VaR estimates the maximum expected loss over a given time period
    at a specified confidence level using historical returns distribution.

    Args:
        returns: Series or DataFrame containing return data.
        confidence_level: Confidence level (default: 0.95 = 95%).
        return_col: Column name if returns is a DataFrame.

    Returns:
        VaR as a positive decimal (loss amount at confidence level).

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.05, 0.02])
        >>> var = value_at_risk(returns, confidence_level=0.95)
        >>> print(f"95% VaR: {var:.2%}")
    """
    ret_series = _clean_returns(returns, return_col)

    # VaR is the (1 - confidence) quantile of returns
    alpha = 1 - confidence_level
    var = ret_series.quantile(alpha, interpolation="linear")

    return float(-var) if var is not None else 0.0


def calmar_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    periods_per_year: int = 252,
    return_col: str = "returns",
) -> float:
    """Calculate Calmar ratio (annualized return / max drawdown).

    The Calmar ratio measures return relative to maximum drawdown risk,
    useful for evaluating strategies with significant drawdown periods.

    Args:
        returns: Series or DataFrame containing return data.
        periods_per_year: Number of periods per year for annualization.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Calmar ratio. Returns 0.0 if max drawdown is zero.

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.005])
        >>> calmar = calmar_ratio(returns)
        >>> print(f"Calmar Ratio: {calmar:.4f}")
    """
    ret_series = _clean_returns(returns, return_col)

    # Annualized return
    mean_return = ret_series.mean()
    if mean_return is None:
        return 0.0
    annualized_return = mean_return * periods_per_year

    # Max drawdown
    mdd = max_drawdown(ret_series)

    if mdd == 0:
        return 100.0 if annualized_return > 0 else 0.0

    return float(annualized_return / mdd)


def calculate_all_metrics(
    returns: Union[pl.Series, pl.DataFrame],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    var_confidence: float = 0.95,
    return_col: str = "returns",
) -> Dict[str, float]:
    """Calculate all risk metrics at once.

    Convenience function that computes Sharpe, Sortino, max drawdown,
    VaR, and Calmar ratio in a single call.

    Args:
        returns: Series or DataFrame containing return data.
        risk_free_rate: Daily risk-free rate for Sharpe/Sortino.
        periods_per_year: Trading periods per year for annualization.
        var_confidence: Confidence level for VaR calculation.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Dictionary with keys: sharpe, lo_sharpe (autocorrelation-adjusted), sortino, max_drawdown, var, calmar,
        omega, gain_to_pain, burke, tail_ratio, rachev, upside_potential,
        ulcer_index, martin, pain, sterling, max_dd_duration (bars),
        profit_factor, common_sense,
        total_return, annualized_return, volatility. Ratios with no
        downside (no losses / empty left tail) can be ``inf``.

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02])
        >>> metrics = calculate_all_metrics(returns)
        >>> for name, value in metrics.items():
        ...     print(f"{name}: {value:.4f}")
    """
    ret_series = _clean_returns(returns, return_col)


    # Calculate cumulative return
    total_return = float((1 + ret_series).product() - 1)

    # Calculate annualized return
    mean_return = ret_series.mean()
    annualized_return = float(mean_return * periods_per_year) if mean_return else 0.0

    # Calculate annualized volatility
    std_dev = ret_series.std()
    volatility = float(std_dev * np.sqrt(periods_per_year)) if std_dev else 0.0

    return {
        "sharpe": sharpe_ratio(ret_series, risk_free_rate, periods_per_year),
        "lo_sharpe": lo_adjusted_sharpe(ret_series, risk_free_rate, periods_per_year),
        "sortino": sortino_ratio(ret_series, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(ret_series),
        "var": value_at_risk(ret_series, var_confidence),
        "calmar": calmar_ratio(ret_series, periods_per_year),
        "omega": calculate_omega_ratio(ret_series),
        "gain_to_pain": gain_to_pain_ratio(ret_series),
        "burke": burke_ratio(ret_series, risk_free_rate, periods_per_year),
        "tail_ratio": calculate_tail_ratio(ret_series),
        "rachev": rachev_ratio(ret_series),
        "upside_potential": upside_potential_ratio(ret_series),
        "ulcer_index": ulcer_index(ret_series),
        "martin": martin_ratio(ret_series, risk_free_rate, periods_per_year),
        "pain": pain_ratio(ret_series, risk_free_rate, periods_per_year),
        "sterling": sterling_ratio(ret_series, risk_free_rate, periods_per_year),
        "max_dd_duration": float(max_drawdown_duration(ret_series)),
        "profit_factor": profit_factor(ret_series),
        "common_sense": common_sense_ratio(ret_series),
        "total_return": total_return,
        "annualized_return": annualized_return,
        "volatility": volatility,
    }


def calculate_rolling_risk_metrics(
    returns: Union[pl.Series, pl.DataFrame],
    window: int = 60,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    return_col: str = "returns",
) -> pl.DataFrame:
    """Calculate rolling risk metrics over time.

    Computes Sharpe ratio, Sortino ratio, volatility, and VaR using
    a rolling window, useful for analyzing time-varying risk characteristics.

    Args:
        returns: Series or DataFrame containing return data.
        window: Rolling window size in periods (default: 60).
        risk_free_rate: Daily risk-free rate for Sharpe/Sortino.
        periods_per_year: Trading periods per year for annualization.
        return_col: Column name if returns is a DataFrame.

    Returns:
        DataFrame with columns: rolling_sharpe, rolling_sortino,
        rolling_volatility, rolling_var.

    Example:
        >>> import polars as pl
        >>> returns = pl.Series("returns", [0.01, -0.02, 0.015] * 30)
        >>> rolling_metrics = calculate_rolling_risk_metrics(returns, window=20)
        >>> print(rolling_metrics.head())
    """
    if isinstance(returns, pl.DataFrame):
        ret_series = returns[return_col]
    else:
        ret_series = returns

    # Convert to numpy for rolling calculations
    ret_np = ret_series.to_numpy()
    n = len(ret_np)

    rolling_sharpe = []
    rolling_sortino = []
    rolling_vol = []
    rolling_var_vals = []

    for i in range(window, n + 1):
        window_returns = ret_np[i - window : i]
        window_series = pl.Series(window_returns)

        # Calculate metrics for this window
        sharpe = sharpe_ratio(window_series, risk_free_rate, periods_per_year)
        sortino = sortino_ratio(window_series, risk_free_rate, periods_per_year)
        vol = float(window_series.std() * np.sqrt(periods_per_year))
        var = value_at_risk(window_series, confidence_level=0.95)

        rolling_sharpe.append(sharpe)
        rolling_sortino.append(sortino)
        rolling_vol.append(vol)
        rolling_var_vals.append(var)

    # Pad with nulls for initial window
    padding = [None] * (window - 1)

    return pl.DataFrame({
        "rolling_sharpe": padding + rolling_sharpe,
        "rolling_sortino": padding + rolling_sortino,
        "rolling_volatility": padding + rolling_vol,
        "rolling_var": padding + rolling_var_vals,
    })


def calculate_omega_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    threshold: float = 0.0,
    return_col: str = "returns",
) -> float:
    """Calculate Omega ratio (probability-weighted gains vs losses).

    The Omega ratio measures the ratio of probability-weighted gains
    above a threshold to probability-weighted losses below the threshold.
    Higher values indicate better risk-adjusted returns.

    Args:
        returns: Series or DataFrame containing return data.
        threshold: Return threshold (default: 0.0 for risk-free rate).
        return_col: Column name if returns is a DataFrame.

    Returns:
        Omega ratio. Returns inf if no losses below threshold.

    Example:
        >>> returns = pl.Series([0.02, -0.01, 0.03, -0.02, 0.01])
        >>> omega = calculate_omega_ratio(returns, threshold=0.0)
        >>> print(f"Omega Ratio: {omega:.4f}")
    """
    ret_series = _clean_returns(returns, return_col)

    gains = ret_series.filter(ret_series > threshold) - threshold
    losses = threshold - ret_series.filter(ret_series <= threshold)

    total_gains = gains.sum() if gains.len() > 0 else 0.0
    total_losses = losses.sum() if losses.len() > 0 else 0.0

    if total_losses == 0:
        return float('inf') if total_gains > 0 else 0.0

    return float(total_gains / total_losses)


def calculate_tail_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    lower_percentile: float = 5.0,
    upper_percentile: float = 95.0,
    return_col: str = "returns",
) -> float:
    """Calculate tail ratio (right tail mean / left tail mean).

    Measures the ratio of average returns in the right tail (gains)
    to average returns in the left tail (losses). Higher values indicate
    better tail risk characteristics.

    Args:
        returns: Series or DataFrame containing return data.
        lower_percentile: Lower percentile for left tail (default: 5).
        upper_percentile: Upper percentile for right tail (default: 95).
        return_col: Column name if returns is a DataFrame.

    Returns:
        Tail ratio. Returns inf if the left tail holds no losses (mean >= 0)
        and the right tail is positive.

    Example:
        >>> import numpy as np
        >>> returns = pl.Series(np.random.randn(252) * 0.02)
        >>> tail = calculate_tail_ratio(returns)
        >>> print(f"Tail Ratio: {tail:.4f}")
    """
    ret_series = _clean_returns(returns, return_col)
    if ret_series.len() == 0:
        # quantile() of an empty series is None, which crashed the comparisons
        # below (and with them common_sense_ratio / calculate_all_metrics).
        return 0.0

    lower_threshold = ret_series.quantile(lower_percentile / 100.0, interpolation="linear")
    upper_threshold = ret_series.quantile(upper_percentile / 100.0, interpolation="linear")

    right_tail = ret_series.filter(ret_series >= upper_threshold)
    left_tail = ret_series.filter(ret_series <= lower_threshold)

    right_mean = right_tail.mean() if right_tail.len() > 0 else 0.0
    left_mean = left_tail.mean() if left_tail.len() > 0 else 0.0

    # A left tail with no losses (all-positive returns) has nothing to divide
    # by; abs() used to turn its small gains into a finite, misleading ratio.
    if left_mean > -1e-10:
        return float('inf') if right_mean > 0 else 0.0

    return float(abs(right_mean / left_mean))


def gain_to_pain_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    return_col: str = "returns",
) -> float:
    """Calculate the Gain to Pain ratio (Schwager).

    Sum of all returns divided by the absolute sum of losing-period
    returns. Unlike Sharpe/Sortino it is not annualized or scaled by
    volatility, so it is comparable across strategies with very
    different return distributions.

    Args:
        returns: Series or DataFrame containing return data.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Gain to pain ratio. Returns inf if there are no losing periods.

    Example:
        >>> returns = pl.Series([0.02, -0.01, 0.03, -0.02, 0.01])
        >>> gpr = gain_to_pain_ratio(returns)
        >>> print(f"Gain to Pain Ratio: {gpr:.4f}")
    """
    ret_series = _clean_returns(returns, return_col)

    losses = ret_series.filter(ret_series < 0)
    total_pain = abs(losses.sum()) if losses.len() > 0 else 0.0

    if total_pain == 0:
        total_gain = ret_series.sum()
        return float('inf') if total_gain and total_gain > 0 else 0.0

    return float(ret_series.sum() / total_pain)


def burke_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    return_col: str = "returns",
) -> float:
    """Calculate the Burke ratio (excess return / sqrt of sum of squared drawdowns).

    Similar to Calmar but penalizes the full drawdown path rather than
    only the single worst drawdown, so it is less sensitive to one
    outlier trough.

    Args:
        returns: Series or DataFrame containing return data.
        risk_free_rate: Daily risk-free rate.
        periods_per_year: Number of periods per year for annualization.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Burke ratio. Returns 0.0 if there are no drawdowns.

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02])
        >>> burke = burke_ratio(returns)
        >>> print(f"Burke Ratio: {burke:.4f}")
    """
    ret_series = _clean_returns(returns, return_col)

    excess_returns = ret_series - risk_free_rate
    mean_excess = excess_returns.mean()
    if mean_excess is None:
        return 0.0
    annualized_excess = mean_excess * periods_per_year

    cumulative = (1 + ret_series).cum_prod()
    running_max = cumulative.cum_max().clip(lower_bound=1.0)
    drawdowns = (running_max - cumulative) / running_max

    sum_sq_drawdown = (drawdowns ** 2).sum()

    if not sum_sq_drawdown:
        return 100.0 if annualized_excess > 0 else 0.0

    return float(annualized_excess / np.sqrt(sum_sq_drawdown))


def rachev_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    alpha: float = 0.05,
    beta: float = 0.05,
    return_col: str = "returns",
) -> float:
    """Calculate the Rachev ratio: expected tail gain over expected tail loss.

    Mean of the best ``beta`` fraction of returns divided by the absolute
    mean of the worst ``alpha`` fraction (a CVaR-to-CVaR ratio). Above 1
    means the right tail is fatter than the left. Each tail holds at least
    one observation.

    Args:
        returns: Series or DataFrame containing return data.
        alpha: Left-tail fraction, 0 < alpha <= 1.
        beta: Right-tail fraction, 0 < beta <= 1.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Rachev ratio. ``inf`` when the left tail mean is >= 0 and the right
        tail mean is positive, 0.0 when there is no data or no upside.

    Example:
        >>> rachev_ratio(pl.Series([-0.04, -0.01, 0.0, 0.01, 0.02]), alpha=0.2, beta=0.2)
        0.5
    """
    if not (0 < alpha <= 1 and 0 < beta <= 1):
        raise ValueError(f"alpha and beta must be in (0, 1], got {alpha}, {beta}")
    r = np.sort(_clean_returns(returns, return_col).to_numpy())
    if r.size == 0:
        return 0.0
    left = r[: max(1, int(np.ceil(alpha * r.size)))].mean()
    right = r[-max(1, int(np.ceil(beta * r.size))):].mean()
    if left >= 0:
        return float("inf") if right > 0 else 0.0
    return float(max(right, 0.0) / -left)


def upside_potential_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    target: float = 0.0,
    return_col: str = "returns",
) -> float:
    """Calculate the upside potential ratio (Sortino, van der Meer & Plantinga).

    Mean upside above ``target`` (shortfalls count as 0) divided by the
    downside deviation below it. Unlike Sortino the numerator ignores
    losses, so it rewards how far gains reach rather than the average.

    Args:
        returns: Series or DataFrame containing return data.
        target: Minimum acceptable return per period.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Upside potential ratio; ``inf`` with upside but no downside, 0.0
        with no upside.

    Example:
        >>> upside_potential_ratio(pl.Series([0.02, -0.02, 0.02, -0.02]))
        0.7071067811865476
    """
    r = _clean_returns(returns, return_col).to_numpy()
    if r.size == 0:
        return 0.0
    upside = np.maximum(r - target, 0.0).mean()
    dd = downside_deviation(r, target)
    if dd == 0:
        return float("inf") if upside > 0 else 0.0
    return float(upside / dd)


def _drawdown_path(r: np.ndarray) -> np.ndarray:
    """Fractional drawdown (>= 0) from the running equity peak, starting at 1.0."""
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.maximum(equity, 1.0))
    return (peak - equity) / peak


def ulcer_index(
    returns: Union[pl.Series, pl.DataFrame],
    return_col: str = "returns",
) -> float:
    """Ulcer Index (Martin): root-mean-square drawdown from the running peak.

    Penalizes both depth and duration of drawdowns, unlike max drawdown.

    Args:
        returns: Series or DataFrame containing return data.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Ulcer index as a fraction (0.05 = 5%); 0.0 when empty or never underwater.

    Example:
        >>> ulcer_index(pl.Series([0.0, -0.5, 1.0]))  # drawdowns 0, 0.5, 0
        0.2886751345948129
    """
    r = _clean_returns(returns, return_col).to_numpy()
    if r.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(_drawdown_path(r) ** 2)))


def martin_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    return_col: str = "returns",
) -> float:
    """Martin ratio / Ulcer Performance Index: annualized excess return over the Ulcer Index.

    Args:
        returns: Series or DataFrame containing return data.
        risk_free_rate: Per-period risk-free rate.
        periods_per_year: Number of periods per year for annualization.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Martin ratio; ``inf`` with positive excess return and no drawdown,
        0.0 with no drawdown otherwise.
    """
    r = _clean_returns(returns, return_col).to_numpy()
    if r.size == 0:
        return 0.0
    excess = (r.mean() - risk_free_rate) * periods_per_year
    ui = float(np.sqrt(np.mean(_drawdown_path(r) ** 2)))
    if ui == 0:
        return float("inf") if excess > 0 else 0.0
    return float(excess / ui)


def pain_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    return_col: str = "returns",
) -> float:
    """Pain ratio: annualized excess return over the Pain Index (mean drawdown).

    Args:
        returns: Series or DataFrame containing return data.
        risk_free_rate: Per-period risk-free rate.
        periods_per_year: Number of periods per year for annualization.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Pain ratio; ``inf`` with positive excess return and no drawdown,
        0.0 with no drawdown otherwise.
    """
    r = _clean_returns(returns, return_col).to_numpy()
    if r.size == 0:
        return 0.0
    excess = (r.mean() - risk_free_rate) * periods_per_year
    pain = float(_drawdown_path(r).mean())
    if pain == 0:
        return float("inf") if excess > 0 else 0.0
    return float(excess / pain)


def _drawdown_episodes(dd: np.ndarray) -> np.ndarray:
    """Max depth of each contiguous underwater run in a drawdown path."""
    depths, cur = [], 0.0
    for d in dd:
        if d > 0:
            cur = max(cur, d)
        elif cur > 0:
            depths.append(cur)
            cur = 0.0
    if cur > 0:
        depths.append(cur)
    return np.array(depths)


def sterling_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    n_worst: int = 3,
    return_col: str = "returns",
) -> float:
    """Sterling ratio: annualized excess return over the mean of the N worst drawdowns.

    Less sensitive than Calmar to a single outlier drawdown because it averages
    the depths of the ``n_worst`` deepest distinct drawdown episodes (fewer if
    the series has fewer episodes).

    Returns:
        Sterling ratio; ``inf`` with positive excess return and no drawdown,
        0.0 with no drawdown otherwise.
    """
    if n_worst < 1:
        raise ValueError("n_worst must be >= 1")
    r = _clean_returns(returns, return_col).to_numpy()
    if r.size == 0:
        return 0.0
    excess = (r.mean() - risk_free_rate) * periods_per_year
    depths = np.sort(_drawdown_episodes(_drawdown_path(r)))[::-1][:n_worst]
    if depths.size == 0:
        return float("inf") if excess > 0 else 0.0
    return float(excess / depths.mean())


def max_drawdown_duration(
    returns: Union[pl.Series, pl.DataFrame],
    return_col: str = "returns",
) -> int:
    """Longest run of consecutive periods spent below the prior equity peak.

    An unrecovered drawdown at the end of the series counts up to the last bar.
    """
    r = _clean_returns(returns, return_col).to_numpy()
    longest = cur = 0
    for d in _drawdown_path(r) if r.size else []:
        cur = cur + 1 if d > 0 else 0
        longest = max(longest, cur)
    return longest


def profit_factor(
    returns: Union[pl.Series, pl.DataFrame],
    return_col: str = "returns",
) -> float:
    """Sum of winning-period returns over the absolute sum of losing-period returns.

    Returns:
        Profit factor; ``inf`` with gains and no losses, 0.0 with no gains.
    """
    r = _clean_returns(returns, return_col).to_numpy()
    gains = float(r[r > 0].sum())
    losses = float(-r[r < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return gains / losses


def common_sense_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    return_col: str = "returns",
) -> float:
    """Common Sense Ratio: profit factor times tail ratio (95th/5th percentile tails).

    Above 1 means the strategy both wins more than it loses overall and has a
    fatter right tail than left; below 1 flags an edge that relies on rare
    large losses never arriving (short-vol / picking up pennies profiles).

    Returns:
        Common sense ratio; ``inf`` if either factor is unbounded, 0.0 if
        either is zero.
    """
    pf = profit_factor(returns, return_col)
    tr = calculate_tail_ratio(returns, return_col=return_col)
    if pf == 0 or tr == 0:
        return 0.0
    return float(pf * tr)


def lo_adjusted_sharpe(
    returns: Union[pl.Series, pl.DataFrame],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    max_lag: int = 10,
    return_col: str = "returns",
) -> float:
    """Annualized Sharpe ratio corrected for serial correlation (Lo, 2002).

    sqrt(q) annualization assumes iid returns. Positively autocorrelated
    returns (smoothed marks, illiquid holdings, trend overlays) make the
    q-period variance larger than q times the one-period variance, so the
    naive Sharpe overstates risk-adjusted skill. Lo's factor is
    q / sqrt(q + 2 * sum_{k=1}^{L} (q - k) * rho_k).

    Args:
        returns: Series or DataFrame containing return data.
        risk_free_rate: Per-period risk-free rate.
        periods_per_year: Annualization horizon q.
        max_lag: Autocorrelation lags L included; higher lags assumed zero.
            Capped at q - 1 and n // 4 to avoid fitting noise.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Adjusted annualized Sharpe; 0.0 on zero volatility, NaN when the
        sample autocorrelations imply a non-positive aggregated variance.
    """
    r = _clean_returns(returns, return_col).to_numpy() - risk_free_rate
    n = r.size
    if n < 2:
        return 0.0
    std = r.std(ddof=1)
    if std == 0:
        return 0.0
    q = periods_per_year
    lags = max(0, min(max_lag, q - 1, n // 4))
    d = r - r.mean()
    denom = float(d @ d)
    rho = [float(d[k:] @ d[:-k]) / denom for k in range(1, lags + 1)]
    agg = q + 2 * sum((q - k) * rho[k - 1] for k in range(1, lags + 1))
    if agg <= 0:
        return float("nan")
    return float(r.mean() / std * q / np.sqrt(agg))
