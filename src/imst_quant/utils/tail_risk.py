"""Tail risk analysis and extreme event quantification.

This module provides tools for analyzing tail risk, extreme events,
and downside protection strategies. Includes Conditional Value at Risk (CVaR),
extreme value theory (EVT), and tail dependency metrics.

Functions:
    conditional_var: Calculate CVaR (Expected Shortfall)
    tail_ratio: Ratio of right tail to left tail
    omega_ratio: Probability-weighted ratio of gains to losses
    extreme_value_at_risk: EVT-based VaR for extreme quantiles
    hill_tail_index: Hill estimator of the loss tail's power-law exponent
    tail_dependency: Measure tail dependency between assets
    stress_test_scenarios: Apply historical/hypothetical stress scenarios

Example:
    >>> import polars as pl
    >>> from imst_quant.utils.tail_risk import conditional_var, tail_ratio
    >>> returns = pl.Series("returns", [0.01, -0.03, 0.02, -0.05, 0.015])
    >>> cvar = conditional_var(returns, confidence_level=0.95)
    >>> print(f"95% CVaR: {cvar:.2%}")
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import polars as pl
from scipy import stats

from imst_quant.utils.risk_metrics import _clean_returns


def conditional_var(
    returns: Union[pl.Series, pl.DataFrame],
    confidence_level: float = 0.95,
    return_col: str = "returns",
) -> float:
    """Calculate Conditional Value at Risk (CVaR / Expected Shortfall).

    CVaR measures the expected loss given that the loss exceeds VaR.
    It's a coherent risk measure that captures tail risk better than VaR.

    Args:
        returns: Series or DataFrame containing return data.
        confidence_level: Confidence level (default: 0.95 = 95%).
        return_col: Column name if returns is a DataFrame.

    Returns:
        CVaR as a positive decimal (average loss in worst (1-confidence)% cases).

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.05, 0.02])
        >>> cvar = conditional_var(returns, confidence_level=0.95)
        >>> print(f"95% CVaR: {cvar:.2%}")
    """
    ret_series = _clean_returns(returns, return_col)

    # Calculate VaR threshold
    alpha = 1 - confidence_level
    var_threshold = ret_series.quantile(alpha, interpolation="linear")

    # CVaR is the mean of returns below VaR
    tail_losses = ret_series.filter(ret_series <= var_threshold)

    if tail_losses.len() == 0:
        return 0.0

    cvar = tail_losses.mean()
    return float(-cvar) if cvar is not None else 0.0


def tail_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    percentile: float = 0.95,
    return_col: str = "returns",
) -> float:
    """Calculate tail ratio (ratio of right tail to left tail).

    Tail ratio measures the asymmetry of returns distribution.
    A value > 1 indicates fatter right tail (more upside outliers).

    Args:
        returns: Series or DataFrame containing return data.
        percentile: Percentile threshold for tails (default: 0.95).
        return_col: Column name if returns is a DataFrame.

    Returns:
        Tail ratio. Returns 0.0 if left tail is zero.

    Example:
        >>> returns = pl.Series([0.05, -0.03, 0.02, -0.04, 0.08])
        >>> tr = tail_ratio(returns, percentile=0.95)
        >>> print(f"Tail Ratio: {tr:.2f}")
    """
    ret_series = _clean_returns(returns, return_col)

    # Right tail (gains)
    right_threshold = ret_series.quantile(percentile, interpolation="linear")
    right_tail = ret_series.filter(ret_series >= right_threshold).mean()

    # Left tail (losses)
    left_threshold = ret_series.quantile(1 - percentile, interpolation="linear")
    left_tail = ret_series.filter(ret_series <= left_threshold).mean()

    if left_tail is None or abs(left_tail) < 1e-10:
        return 0.0

    if right_tail is None:
        return 0.0

    return float(abs(right_tail / left_tail))


def omega_ratio(
    returns: Union[pl.Series, pl.DataFrame],
    threshold: float = 0.0,
    return_col: str = "returns",
) -> float:
    """Calculate Omega ratio (probability-weighted gains over losses).

    Omega ratio is the probability-weighted ratio of gains above a threshold
    to losses below the threshold. It captures the entire return distribution.

    Args:
        returns: Series or DataFrame containing return data.
        threshold: Return threshold (default: 0.0 for MAR = 0%).
        return_col: Column name if returns is a DataFrame.

    Returns:
        Omega ratio. Returns 0.0 if no losses below threshold.

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02])
        >>> omega = omega_ratio(returns, threshold=0.0)
        >>> print(f"Omega Ratio: {omega:.2f}")
    """
    ret_series = _clean_returns(returns, return_col)

    gains = ret_series.filter(ret_series > threshold) - threshold
    losses = threshold - ret_series.filter(ret_series < threshold)

    sum_gains = gains.sum() if gains.len() > 0 else 0.0
    sum_losses = losses.sum() if losses.len() > 0 else 0.0

    if sum_losses == 0:
        return float("inf") if sum_gains > 0 else 0.0

    return float(sum_gains / sum_losses)


def extreme_value_at_risk(
    returns: Union[pl.Series, pl.DataFrame],
    confidence_level: float = 0.99,
    block_size: int = 21,
    return_col: str = "returns",
) -> float:
    """Calculate VaR using Extreme Value Theory (EVT).

    Uses the Block Maxima method (GEV distribution) to estimate VaR
    at extreme confidence levels (e.g., 99%, 99.9%) where historical
    data is sparse.

    Args:
        returns: Series or DataFrame containing return data.
        confidence_level: Confidence level (default: 0.99 = 99%).
        block_size: Block size for maxima extraction (default: 21 days).
        return_col: Column name if returns is a DataFrame.

    Returns:
        EVT-based VaR as a positive decimal.

    Example:
        >>> returns = pl.Series(np.random.randn(1000) * 0.02)
        >>> evt_var = extreme_value_at_risk(returns, confidence_level=0.99)
        >>> print(f"99% EVT VaR: {evt_var:.2%}")
    """
    ret_series = _clean_returns(returns, return_col)

    # Convert to numpy for scipy; NaN/inf would poison block extremes and the fit
    ret_np = ret_series.to_numpy().astype(float)
    ret_np = ret_np[np.isfinite(ret_np)]
    clean = pl.Series(ret_np)

    # Extract block maxima of losses (GEV models maxima, so negate returns)
    n_blocks = len(ret_np) // block_size
    if n_blocks < 10:
        # Fall back to standard VaR if insufficient data
        var = clean.quantile(1 - confidence_level, interpolation="linear")
        return float(-var) if var is not None else 0.0

    block_max_losses = -ret_np[: n_blocks * block_size].reshape(n_blocks, block_size).min(axis=1)

    # Fit Generalized Extreme Value (GEV) distribution
    try:
        shape, loc, scale = stats.genextreme.fit(block_max_losses)

        # P(block max loss <= x) = P(single loss <= x) ** block_size, so the
        # per-period confidence level maps to confidence_level ** block_size.
        var = stats.genextreme.ppf(confidence_level**block_size, shape, loc=loc, scale=scale)
        if not np.isfinite(var):
            raise ValueError("non-finite GEV quantile")
        return float(var)

    except Exception:
        # Fall back to empirical quantile
        var = clean.quantile(1 - confidence_level, interpolation="linear")
        return float(-var) if var is not None else 0.0


def hill_tail_index(
    returns: Union[pl.Series, pl.DataFrame],
    tail_fraction: float = 0.05,
    return_col: str = "returns",
) -> Optional[float]:
    """Hill estimator of the left (loss) tail index alpha.

    Fits P(loss > x) ~ x^-alpha to the largest ``tail_fraction`` of losses.
    Lower alpha means fatter tails: alpha <= 4 implies infinite kurtosis (so
    kurtosis-based risk numbers are unstable), alpha <= 2 infinite variance
    (so volatility-based VaR understates the tail). Normal returns have no
    power-law tail and score high (roughly 4+ at typical sample sizes).

    Args:
        returns: Series or DataFrame containing return data.
        tail_fraction: Share of observations treated as the tail (default 5%).
        return_col: Column name if returns is a DataFrame.

    Returns:
        Tail index alpha, or None when fewer than 10 losses fall in the tail
        (too few for a stable estimate) or the tail losses are all equal.
    """
    if not 0 < tail_fraction < 1:
        raise ValueError(f"tail_fraction must be in (0, 1), got {tail_fraction}")
    ret_np = _clean_returns(returns, return_col).to_numpy().astype(float)
    losses = np.sort(-ret_np[np.isfinite(ret_np)])[::-1]
    k = int(len(losses) * tail_fraction)
    # Need k exceedances above a strictly positive threshold loss.
    if k < 10 or losses[k] <= 0:
        return None
    mean_log_excess = float(np.mean(np.log(losses[:k] / losses[k])))
    return 1.0 / mean_log_excess if mean_log_excess > 0 else None


def tail_dependency(
    returns1: pl.Series,
    returns2: pl.Series,
    quantile: float = 0.95,
) -> Tuple[float, float]:
    """Measure tail dependency between two asset return series.

    Tail dependency measures the probability of joint extreme events.
    Useful for understanding correlation breakdown during crises.

    Args:
        returns1: Return series for first asset.
        returns2: Return series for second asset.
        quantile: Quantile threshold for defining tail events.

    Returns:
        Tuple of (lower_tail_dependency, upper_tail_dependency).

    Example:
        >>> returns_a = pl.Series([0.01, -0.03, 0.02, -0.05, 0.015])
        >>> returns_b = pl.Series([0.015, -0.025, 0.018, -0.048, 0.012])
        >>> lower, upper = tail_dependency(returns_a, returns_b)
        >>> print(f"Lower tail dep: {lower:.2f}, Upper tail dep: {upper:.2f}")
    """
    # Align series
    if len(returns1) != len(returns2):
        raise ValueError("Return series must have the same length")

    r1 = returns1.to_numpy().astype(float)
    r2 = returns2.to_numpy().astype(float)

    # Lower tail (both assets experiencing losses)
    lower_threshold_1 = float(returns1.quantile(1 - quantile, interpolation="linear"))
    lower_threshold_2 = float(returns2.quantile(1 - quantile, interpolation="linear"))

    # Empirical tail dependence: P(asset 2 in tail | asset 1 in tail)
    in_lower_1 = r1 <= lower_threshold_1
    both_in_lower_tail = np.sum(in_lower_1 & (r2 <= lower_threshold_2))
    n_lower_1 = np.sum(in_lower_1)

    lower_tail_dep = float(both_in_lower_tail / n_lower_1) if n_lower_1 > 0 else 0.0

    # Upper tail (both assets experiencing gains)
    upper_threshold_1 = float(returns1.quantile(quantile, interpolation="linear"))
    upper_threshold_2 = float(returns2.quantile(quantile, interpolation="linear"))

    in_upper_1 = r1 >= upper_threshold_1
    both_in_upper_tail = np.sum(in_upper_1 & (r2 >= upper_threshold_2))
    n_upper_1 = np.sum(in_upper_1)

    upper_tail_dep = float(both_in_upper_tail / n_upper_1) if n_upper_1 > 0 else 0.0

    return lower_tail_dep, upper_tail_dep


def stress_test_scenarios(
    returns: Union[pl.Series, pl.DataFrame],
    scenarios: Optional[Dict[str, float]] = None,
    return_col: str = "returns",
) -> Dict[str, float]:
    """Apply stress test scenarios to portfolio returns.

    Calculates portfolio loss under various historical or hypothetical
    stress scenarios.

    Args:
        returns: Series or DataFrame containing return data.
        scenarios: Dict of scenario names to market shocks (e.g., {"2008 Crisis": -0.50}).
                  If None, uses default historical scenarios.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Dictionary mapping scenario names to estimated portfolio losses.

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02])
        >>> scenarios = {"Mild Shock": -0.10, "Severe Shock": -0.30}
        >>> losses = stress_test_scenarios(returns, scenarios=scenarios)
        >>> print(losses)
    """
    ret_series = _clean_returns(returns, return_col)

    if scenarios is None:
        # Default historical stress scenarios
        scenarios = {
            "2008 Financial Crisis": -0.50,
            "2020 COVID Crash": -0.35,
            "1987 Black Monday": -0.22,
            "2000 Dot-com Bust": -0.40,
            "Mild Recession": -0.15,
            "Severe Recession": -0.30,
        }

    # Calculate portfolio beta (simplified assumption: beta = 1 if no benchmark)
    # In practice, you'd regress against a market index
    portfolio_volatility = float(ret_series.std()) if ret_series.std() else 0.0
    market_volatility = 0.02  # Assumed market daily vol

    beta = portfolio_volatility / market_volatility if market_volatility > 0 else 1.0

    stress_results = {}
    for scenario_name, market_shock in scenarios.items():
        # Estimated portfolio loss = beta * market_shock
        portfolio_shock = beta * market_shock
        stress_results[scenario_name] = float(portfolio_shock)

    return stress_results


def calculate_all_tail_metrics(
    returns: Union[pl.Series, pl.DataFrame],
    confidence_level: float = 0.95,
    return_col: str = "returns",
) -> Dict[str, float]:
    """Calculate all tail risk metrics at once.

    Convenience function that computes CVaR, tail ratio, Omega ratio,
    and EVT VaR in a single call.

    Args:
        returns: Series or DataFrame containing return data.
        confidence_level: Confidence level for CVaR and VaR.
        return_col: Column name if returns is a DataFrame.

    Returns:
        Dictionary with keys: cvar, tail_ratio, omega_ratio, evt_var,
        hill_tail_index (None when the sample is too small).

    Example:
        >>> returns = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02])
        >>> metrics = calculate_all_tail_metrics(returns)
        >>> for name, value in metrics.items():
        ...     print(f"{name}: {value:.4f}")
    """
    ret_series = _clean_returns(returns, return_col)

    return {
        "cvar": conditional_var(ret_series, confidence_level),
        "tail_ratio": tail_ratio(ret_series, percentile=confidence_level),
        "omega_ratio": omega_ratio(ret_series, threshold=0.0),
        "evt_var": extreme_value_at_risk(ret_series, confidence_level),
        "hill_tail_index": hill_tail_index(ret_series),
    }
