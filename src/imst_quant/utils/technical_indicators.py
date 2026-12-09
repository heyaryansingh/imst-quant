"""Technical indicators for quantitative trading analysis.

This module provides common technical analysis indicators implemented
with Polars for efficient computation on large datasets.

Indicators included:
    - MACD: Moving Average Convergence Divergence
    - Bollinger Bands: Volatility bands around moving average
    - ATR: Average True Range (volatility measure)
    - ADX: Average Directional Index (trend strength)
    - Stochastic Oscillator: Momentum oscillator
    - OBV: On Balance Volume

Example:
    >>> import polars as pl
    >>> from imst_quant.utils.technical_indicators import macd, bollinger_bands
    >>> df = pl.DataFrame({"close": [100, 102, 101, 105, 108, 110]})
    >>> df = macd(df, fast=3, slow=5, signal=2)
    >>> df = bollinger_bands(df, window=3, num_std=2.0)
"""

from typing import Union

import numpy as np
import polars as pl


def _safe_ratio(
    numerator: pl.Expr,
    denominator: pl.Expr,
    fallback: float,
) -> pl.Expr:
    """Divide two expressions, substituting ``fallback`` on a zero denominator.

    Flat bars (identical high/low/close, or zero rolling standard deviation)
    make several indicator denominators exactly zero, which otherwise yields
    ``inf`` or ``NaN`` and silently poisons every downstream feature. Nulls in
    the denominator (rolling-window warmup) propagate as nulls, unchanged.

    Args:
        numerator: Expression for the dividend.
        denominator: Expression for the divisor.
        fallback: Value to use where the denominator is exactly zero.

    Returns:
        Expression evaluating to the ratio, or ``fallback`` where undefined.
    """
    return (
        pl.when(denominator == 0)
        .then(pl.lit(fallback, dtype=pl.Float64))
        .otherwise(numerator / denominator)
    )


def macd(
    df: pl.DataFrame,
    price_col: str = "close",
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pl.DataFrame:
    """Calculate Moving Average Convergence Divergence (MACD).

    MACD is a trend-following momentum indicator showing the relationship
    between two exponential moving averages (EMAs) of prices.

    Args:
        df: DataFrame containing price data.
        price_col: Name of the price column. Defaults to "close".
        fast: Period for fast EMA. Defaults to 12.
        slow: Period for slow EMA. Defaults to 26.
        signal: Period for signal line EMA. Defaults to 9.

    Returns:
        DataFrame with new columns:
        - macd_line: Fast EMA minus slow EMA
        - macd_signal: Signal line (EMA of MACD line)
        - macd_histogram: MACD line minus signal line

    Example:
        >>> df = pl.DataFrame({"close": list(range(100, 150))})
        >>> result = macd(df, fast=12, slow=26, signal=9)
        >>> "macd_line" in result.columns
        True
    """
    # Calculate EMAs
    df = df.with_columns([
        pl.col(price_col).ewm_mean(span=fast, adjust=False).alias("_ema_fast"),
        pl.col(price_col).ewm_mean(span=slow, adjust=False).alias("_ema_slow"),
    ])

    # MACD line = fast EMA - slow EMA
    df = df.with_columns(
        (pl.col("_ema_fast") - pl.col("_ema_slow")).alias("macd_line")
    )

    # Signal line = EMA of MACD line
    df = df.with_columns(
        pl.col("macd_line").ewm_mean(span=signal, adjust=False).alias("macd_signal")
    )

    # Histogram = MACD line - signal line
    df = df.with_columns(
        (pl.col("macd_line") - pl.col("macd_signal")).alias("macd_histogram")
    )

    # Clean up temporary columns
    return df.drop(["_ema_fast", "_ema_slow"])


def bollinger_bands(
    df: pl.DataFrame,
    price_col: str = "close",
    window: int = 20,
    num_std: float = 2.0,
) -> pl.DataFrame:
    """Calculate Bollinger Bands volatility indicator.

    Bollinger Bands consist of a middle band (SMA) and upper/lower bands
    that are standard deviations away from the middle band.

    Args:
        df: DataFrame containing price data.
        price_col: Name of the price column. Defaults to "close".
        window: Period for moving average and standard deviation.
            Defaults to 20.
        num_std: Number of standard deviations for bands. Defaults to 2.0.

    Returns:
        DataFrame with new columns:
        - bb_middle: Simple moving average (middle band)
        - bb_upper: Upper band (middle + num_std * std)
        - bb_lower: Lower band (middle - num_std * std)
        - bb_width: Band width as percentage of middle
        - bb_percent: Price position within bands (0-1 scale)

    Example:
        >>> df = pl.DataFrame({"close": [100, 102, 101, 105, 108, 110, 109]})
        >>> result = bollinger_bands(df, window=3)
        >>> "bb_upper" in result.columns
        True
    """
    # Calculate middle band (SMA)
    df = df.with_columns(
        pl.col(price_col).rolling_mean(window_size=window).alias("bb_middle")
    )

    # Calculate standard deviation
    df = df.with_columns(
        pl.col(price_col).rolling_std(window_size=window).alias("_bb_std")
    )

    # Calculate upper and lower bands
    df = df.with_columns([
        (pl.col("bb_middle") + num_std * pl.col("_bb_std")).alias("bb_upper"),
        (pl.col("bb_middle") - num_std * pl.col("_bb_std")).alias("bb_lower"),
    ])

    # Calculate band width as percentage
    df = df.with_columns(
        _safe_ratio(
            pl.col("bb_upper") - pl.col("bb_lower"),
            pl.col("bb_middle"),
            0.0,
        ).alias("bb_width")
    )

    # Calculate %B (where price is relative to bands)
    # Zero-width bands (flat prices) put price exactly at the midpoint.
    df = df.with_columns(
        _safe_ratio(
            pl.col(price_col) - pl.col("bb_lower"),
            pl.col("bb_upper") - pl.col("bb_lower"),
            0.5,
        ).alias("bb_percent")
    )

    return df.drop(["_bb_std"])


def atr(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    window: int = 14,
) -> pl.DataFrame:
    """Calculate Average True Range (ATR) volatility indicator.

    ATR measures market volatility by taking the average of true ranges
    over a specified period. True range considers gaps between periods.

    Args:
        df: DataFrame containing OHLC data.
        high_col: Name of the high price column. Defaults to "high".
        low_col: Name of the low price column. Defaults to "low".
        close_col: Name of the close price column. Defaults to "close".
        window: Period for ATR averaging. Defaults to 14.

    Returns:
        DataFrame with new columns:
        - true_range: Current period's true range
        - atr: Average true range over window

    Example:
        >>> df = pl.DataFrame({
        ...     "high": [105, 108, 107, 110],
        ...     "low": [100, 102, 103, 106],
        ...     "close": [103, 106, 105, 109]
        ... })
        >>> result = atr(df, window=3)
    """
    # Calculate true range components
    # TR = max(high-low, abs(high-prev_close), abs(low-prev_close))
    df = df.with_columns([
        (pl.col(high_col) - pl.col(low_col)).alias("_hl"),
        (pl.col(high_col) - pl.col(close_col).shift(1)).abs().alias("_hpc"),
        (pl.col(low_col) - pl.col(close_col).shift(1)).abs().alias("_lpc"),
    ])

    # True range is max of the three components
    df = df.with_columns(
        pl.max_horizontal(["_hl", "_hpc", "_lpc"]).alias("true_range")
    )

    # Wilder smoothing (alpha = 1/window), as in rsi(). An EMA with
    # span=window (alpha = 2/(window+1)) nearly doubles the reaction speed
    # and is not the ATR that stop/ADX thresholds are calibrated on.
    df = df.with_columns(
        pl.col("true_range").ewm_mean(alpha=1.0 / window, adjust=False).alias("atr")
    )

    return df.drop(["_hl", "_hpc", "_lpc"])


def adx(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    window: int = 14,
) -> pl.DataFrame:
    """Calculate Average Directional Index (ADX) trend strength indicator.

    ADX quantifies trend strength regardless of direction. Values above 25
    indicate a strong trend; below 20 indicates a weak or ranging market.

    Args:
        df: DataFrame containing OHLC data.
        high_col: Name of the high price column. Defaults to "high".
        low_col: Name of the low price column. Defaults to "low".
        close_col: Name of the close price column. Defaults to "close".
        window: Period for smoothing. Defaults to 14.

    Returns:
        DataFrame with new columns:
        - plus_di: Positive directional indicator
        - minus_di: Negative directional indicator
        - adx: Average directional index

    Example:
        >>> df = pl.DataFrame({
        ...     "high": [105, 108, 107, 110, 112],
        ...     "low": [100, 102, 103, 106, 108],
        ...     "close": [103, 106, 105, 109, 111]
        ... })
        >>> result = adx(df, window=3)
    """
    # First ensure we have ATR
    if "atr" not in df.columns:
        df = atr(df, high_col, low_col, close_col, window)

    # Calculate directional movement
    df = df.with_columns([
        (pl.col(high_col) - pl.col(high_col).shift(1)).alias("_up_move"),
        (pl.col(low_col).shift(1) - pl.col(low_col)).alias("_down_move"),
    ])

    # +DM and -DM
    df = df.with_columns([
        pl.when((pl.col("_up_move") > pl.col("_down_move")) & (pl.col("_up_move") > 0))
        .then(pl.col("_up_move"))
        .otherwise(0)
        .alias("_plus_dm"),
        pl.when((pl.col("_down_move") > pl.col("_up_move")) & (pl.col("_down_move") > 0))
        .then(pl.col("_down_move"))
        .otherwise(0)
        .alias("_minus_dm"),
    ])

    # Smooth DM values (Wilder, matching atr)
    df = df.with_columns([
        pl.col("_plus_dm").ewm_mean(alpha=1.0 / window, adjust=False).alias("_plus_dm_smooth"),
        pl.col("_minus_dm").ewm_mean(alpha=1.0 / window, adjust=False).alias("_minus_dm_smooth"),
    ])

    # Calculate +DI and -DI
    # A zero ATR means no range at all, so there is no directional movement.
    df = df.with_columns([
        _safe_ratio(100 * pl.col("_plus_dm_smooth"), pl.col("atr"), 0.0).alias("plus_di"),
        _safe_ratio(100 * pl.col("_minus_dm_smooth"), pl.col("atr"), 0.0).alias("minus_di"),
    ])

    # Calculate DX
    df = df.with_columns(
        _safe_ratio(
            100 * (pl.col("plus_di") - pl.col("minus_di")).abs(),
            pl.col("plus_di") + pl.col("minus_di"),
            0.0,
        ).alias("_dx")
    )

    # ADX is smoothed DX
    df = df.with_columns(
        pl.col("_dx").ewm_mean(alpha=1.0 / window, adjust=False).alias("adx")
    )

    return df.drop([
        "_up_move", "_down_move", "_plus_dm", "_minus_dm",
        "_plus_dm_smooth", "_minus_dm_smooth", "_dx"
    ])


def stochastic_oscillator(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    k_period: int = 14,
    d_period: int = 3,
) -> pl.DataFrame:
    """Calculate Stochastic Oscillator momentum indicator.

    The stochastic oscillator compares closing price to the price range
    over a period. Values above 80 suggest overbought; below 20 oversold.

    Args:
        df: DataFrame containing OHLC data.
        high_col: Name of the high price column. Defaults to "high".
        low_col: Name of the low price column. Defaults to "low".
        close_col: Name of the close price column. Defaults to "close".
        k_period: Lookback period for %K. Defaults to 14.
        d_period: Smoothing period for %D. Defaults to 3.

    Returns:
        DataFrame with new columns:
        - stoch_k: Fast stochastic (%K)
        - stoch_d: Slow stochastic (%D, smoothed %K)

    Example:
        >>> df = pl.DataFrame({
        ...     "high": [105, 108, 107, 110, 112],
        ...     "low": [100, 102, 103, 106, 108],
        ...     "close": [103, 106, 105, 109, 111]
        ... })
        >>> result = stochastic_oscillator(df, k_period=3)
    """
    # Calculate highest high and lowest low over period
    df = df.with_columns([
        pl.col(high_col).rolling_max(window_size=k_period).alias("_highest"),
        pl.col(low_col).rolling_min(window_size=k_period).alias("_lowest"),
    ])

    # Calculate %K
    # A zero-width range (flat bars) is neither overbought nor oversold.
    df = df.with_columns(
        _safe_ratio(
            100 * (pl.col(close_col) - pl.col("_lowest")),
            pl.col("_highest") - pl.col("_lowest"),
            50.0,
        ).alias("stoch_k")
    )

    # %D is smoothed %K
    df = df.with_columns(
        pl.col("stoch_k").rolling_mean(window_size=d_period).alias("stoch_d")
    )

    return df.drop(["_highest", "_lowest"])


def obv(
    df: pl.DataFrame,
    close_col: str = "close",
    volume_col: str = "volume",
) -> pl.DataFrame:
    """Calculate On Balance Volume (OBV) indicator.

    OBV uses volume flow to predict changes in stock price. Rising OBV
    indicates buying pressure; falling OBV indicates selling pressure.

    Args:
        df: DataFrame containing price and volume data.
        close_col: Name of the close price column. Defaults to "close".
        volume_col: Name of the volume column. Defaults to "volume".

    Returns:
        DataFrame with new column:
        - obv: Cumulative on balance volume

    Example:
        >>> df = pl.DataFrame({
        ...     "close": [100, 102, 101, 105, 108],
        ...     "volume": [1000, 1500, 1200, 1800, 2000]
        ... })
        >>> result = obv(df)
    """
    # Determine direction: +volume if close > prev close, -volume if lower
    # Bars with a null/NaN/inf close or volume add nothing, and the next bar
    # compares against the last good close. Otherwise one NaN volume turns
    # every later OBV value into NaN, and polars ranks a NaN close above any
    # price, booking a phantom up-bar then a phantom down-bar.
    valid = (pl.col(close_col).is_finite() & pl.col(volume_col).is_finite()).fill_null(False)
    prev = pl.when(valid).then(pl.col(close_col)).forward_fill().shift(1)
    df = df.with_columns(
        pl.when(valid & (pl.col(close_col) > prev))
        .then(pl.col(volume_col))
        .when(valid & (pl.col(close_col) < prev))
        .then(-pl.col(volume_col))
        .otherwise(0)
        .alias("_obv_change")
    )

    # Cumulative sum
    df = df.with_columns(
        pl.col("_obv_change").cum_sum().alias("obv")
    )

    return df.drop(["_obv_change"])


def vwap(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
) -> pl.DataFrame:
    """Calculate Volume Weighted Average Price (VWAP).

    VWAP gives the average price weighted by volume. It's commonly used
    as a benchmark for intraday trading quality.

    Args:
        df: DataFrame containing OHLCV data.
        high_col: Name of the high price column. Defaults to "high".
        low_col: Name of the low price column. Defaults to "low".
        close_col: Name of the close price column. Defaults to "close".
        volume_col: Name of the volume column. Defaults to "volume".

    Returns:
        DataFrame with new column:
        - vwap: Volume weighted average price

    Example:
        >>> df = pl.DataFrame({
        ...     "high": [105, 108, 107],
        ...     "low": [100, 102, 103],
        ...     "close": [103, 106, 105],
        ...     "volume": [1000, 1500, 1200]
        ... })
        >>> result = vwap(df)
    """
    # Typical price = (high + low + close) / 3
    df = df.with_columns(
        ((pl.col(high_col) + pl.col(low_col) + pl.col(close_col)) / 3).alias("_typical")
    )

    # Cumulative sums for VWAP calculation
    # Skip bars with a null/NaN/inf price or volume: a single NaN would
    # otherwise poison both running sums for the rest of the series.
    valid = (pl.col("_typical").is_finite() & pl.col(volume_col).is_finite()).fill_null(False)
    df = df.with_columns([
        pl.when(valid).then(pl.col("_typical") * pl.col(volume_col)).otherwise(0.0)
        .cum_sum().alias("_tpv_sum"),
        pl.when(valid).then(pl.col(volume_col)).otherwise(0.0).cum_sum().alias("_vol_sum"),
    ])

    # VWAP = cumulative (typical * volume) / cumulative volume; undefined
    # (null) until some volume has traded.
    df = df.with_columns(
        pl.when(pl.col("_vol_sum") > 0)
        .then(pl.col("_tpv_sum") / pl.col("_vol_sum"))
        .alias("vwap")
    )

    return df.drop(["_typical", "_tpv_sum", "_vol_sum"])


def williams_r(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 14,
) -> pl.DataFrame:
    """Calculate Williams %R momentum indicator.

    Williams %R measures overbought/oversold levels on a -100 to 0 scale.
    Values above -20 indicate overbought; below -80 indicate oversold.

    Args:
        df: DataFrame containing OHLC data.
        high_col: Name of the high price column. Defaults to "high".
        low_col: Name of the low price column. Defaults to "low".
        close_col: Name of the close price column. Defaults to "close".
        period: Lookback period. Defaults to 14.

    Returns:
        DataFrame with new column:
        - williams_r: Williams %R value (-100 to 0)

    Example:
        >>> df = pl.DataFrame({
        ...     "high": [105, 108, 107, 110, 112],
        ...     "low": [100, 102, 103, 106, 108],
        ...     "close": [103, 106, 105, 109, 111]
        ... })
        >>> result = williams_r(df, period=3)
    """
    # Calculate highest high and lowest low
    df = df.with_columns([
        pl.col(high_col).rolling_max(window_size=period).alias("_hh"),
        pl.col(low_col).rolling_min(window_size=period).alias("_ll"),
    ])

    # Williams %R = (highest - close) / (highest - lowest) * -100
    # A zero-width range maps to the midpoint of the -100..0 scale.
    df = df.with_columns(
        _safe_ratio(
            -100 * (pl.col("_hh") - pl.col(close_col)),
            pl.col("_hh") - pl.col("_ll"),
            -50.0,
        ).alias("williams_r")
    )

    return df.drop(["_hh", "_ll"])


def cci(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 20,
) -> pl.DataFrame:
    """Calculate Commodity Channel Index (CCI).

    CCI measures the current price level relative to an average price level
    over a given period. Values above +100 suggest overbought; below -100
    suggest oversold.

    Args:
        df: DataFrame containing OHLC data.
        high_col: Name of the high price column. Defaults to "high".
        low_col: Name of the low price column. Defaults to "low".
        close_col: Name of the close price column. Defaults to "close".
        period: Lookback period. Defaults to 20.

    Returns:
        DataFrame with new column:
        - cci: Commodity Channel Index

    Example:
        >>> df = pl.DataFrame({
        ...     "high": [105, 108, 107, 110, 112],
        ...     "low": [100, 102, 103, 106, 108],
        ...     "close": [103, 106, 105, 109, 111]
        ... })
        >>> result = cci(df, period=3)
    """
    # Typical price
    df = df.with_columns(
        ((pl.col(high_col) + pl.col(low_col) + pl.col(close_col)) / 3).alias("_tp")
    )

    # SMA of typical price
    df = df.with_columns(
        pl.col("_tp").rolling_mean(window_size=period).alias("_tp_sma")
    )

    # Mean absolute deviation of typical price around its window mean.
    # Standard deviation is not a substitute: for normal data it runs ~1.25x
    # the MAD, shrinking CCI so the +/-100 thresholds fire far less often.
    df = df.with_columns(
        pl.col("_tp")
        .rolling_map(lambda w: (w - w.mean()).abs().mean(), window_size=period)
        .alias("_mad")
    )

    # CCI = (TP - SMA) / (0.015 * MAD)
    # Using 0.015 as Lambert's constant. Zero deviation means price sits on
    # its own average, i.e. no deviation from the mean at all.
    df = df.with_columns(
        _safe_ratio(
            pl.col("_tp") - pl.col("_tp_sma"),
            0.015 * pl.col("_mad"),
            0.0,
        ).alias("cci")
    )

    return df.drop(["_tp", "_tp_sma", "_mad"])


def rsi(
    df: pl.DataFrame,
    price_col: str = "close",
    period: int = 14,
) -> pl.DataFrame:
    """Calculate Relative Strength Index (RSI).

    RSI is a momentum oscillator measuring the speed and magnitude of price changes.
    Values range from 0 to 100, with readings above 70 indicating overbought conditions
    and below 30 indicating oversold.

    Args:
        df: DataFrame containing price data.
        price_col: Name of the price column. Defaults to "close".
        period: Lookback period. Defaults to 14.

    Returns:
        DataFrame with new column:
        - rsi: Relative Strength Index

    Example:
        >>> df = pl.DataFrame({"close": [100, 102, 101, 105, 108, 110, 107, 109]})
        >>> result = rsi(df, period=6)
    """
    # Calculate price changes
    df = df.with_columns(
        pl.col(price_col).diff().alias("_price_change")
    )

    # Separate gains and losses
    df = df.with_columns([
        pl.when(pl.col("_price_change") > 0)
          .then(pl.col("_price_change"))
          .otherwise(0)
          .alias("_gain"),
        pl.when(pl.col("_price_change") < 0)
          .then(pl.col("_price_change").abs())
          .otherwise(0)
          .alias("_loss")
    ])

    # Calculate average gain and loss using EMA
    alpha = 1.0 / period
    df = df.with_columns([
        pl.col("_gain").ewm_mean(alpha=alpha, adjust=False).alias("_avg_gain"),
        pl.col("_loss").ewm_mean(alpha=alpha, adjust=False).alias("_avg_loss")
    ])

    # RSI = 100 - 100 / (1 + avg_gain / avg_loss), rewritten as
    # 100 * avg_gain / (avg_gain + avg_loss) so a zero average loss gives 100
    # instead of dividing by zero. Flat prices (no gains and no losses) are
    # neutral at 50.
    df = df.with_columns(
        _safe_ratio(
            100 * pl.col("_avg_gain"),
            pl.col("_avg_gain") + pl.col("_avg_loss"),
            50.0,
        ).alias("rsi")
    )

    return df.drop(["_price_change", "_gain", "_loss", "_avg_gain", "_avg_loss"])


def detect_rsi_divergence(
    df: pl.DataFrame,
    price_col: str = "close",
    rsi_col: str = "rsi",
    lookback: int = 14,
    threshold: float = 0.02,
) -> pl.DataFrame:
    """Detect bullish and bearish RSI divergences.

    Divergence occurs when price and RSI move in opposite directions, often
    signaling potential reversals.

    Bullish divergence: Price makes lower low, but RSI makes higher low
    Bearish divergence: Price makes higher high, but RSI makes lower high

    Args:
        df: DataFrame containing price and RSI data.
        price_col: Name of the price column. Defaults to "close".
        rsi_col: Name of the RSI column. Defaults to "rsi".
        lookback: Period to look back for highs/lows. Defaults to 14.
        threshold: Minimum percentage change to consider a divergence. Defaults to 0.02 (2%).

    Returns:
        DataFrame with new columns:
        - bullish_divergence: 1 if bullish divergence detected, 0 otherwise
        - bearish_divergence: 1 if bearish divergence detected, 0 otherwise

    Example:
        >>> df = pl.DataFrame({"close": [100.0 + (i % 7) + 0.5 * i for i in range(40)]})
        >>> df = rsi(df, period=14)
        >>> df = detect_rsi_divergence(df, lookback=10)
        >>> {"bullish_divergence", "bearish_divergence"} <= set(df.columns)
        True
    """
    # Calculate rolling min/max for price and RSI
    df = df.with_columns([
        pl.col(price_col).rolling_min(window_size=lookback).alias("_price_min"),
        pl.col(price_col).rolling_max(window_size=lookback).alias("_price_max"),
        pl.col(rsi_col).rolling_min(window_size=lookback).alias("_rsi_min"),
        pl.col(rsi_col).rolling_max(window_size=lookback).alias("_rsi_max"),
    ])

    # Detect price making new lows/highs
    df = df.with_columns([
        (pl.col(price_col) == pl.col("_price_min")).alias("_price_at_min"),
        (pl.col(price_col) == pl.col("_price_max")).alias("_price_at_max"),
    ])

    # Calculate percentage changes from previous extremes
    df = df.with_columns([
        (pl.col(price_col) / pl.col("_price_min").shift(lookback) - 1).alias("_price_pct_from_min"),
        (pl.col(rsi_col) / pl.col("_rsi_min").shift(lookback) - 1).alias("_rsi_pct_from_min"),
        (pl.col(price_col) / pl.col("_price_max").shift(lookback) - 1).alias("_price_pct_from_max"),
        (pl.col(rsi_col) / pl.col("_rsi_max").shift(lookback) - 1).alias("_rsi_pct_from_max"),
    ])

    # Bullish divergence: price lower, RSI higher (at price minimum)
    df = df.with_columns(
        pl.when(
            pl.col("_price_at_min") &
            (pl.col("_price_pct_from_min") < -threshold) &
            (pl.col("_rsi_pct_from_min") > 0)
        )
        .then(1)
        .otherwise(0)
        .alias("bullish_divergence")
    )

    # Bearish divergence: price higher, RSI lower (at price maximum)
    df = df.with_columns(
        pl.when(
            pl.col("_price_at_max") &
            (pl.col("_price_pct_from_max") > threshold) &
            (pl.col("_rsi_pct_from_max") < 0)
        )
        .then(1)
        .otherwise(0)
        .alias("bearish_divergence")
    )

    return df.drop([
        "_price_min", "_price_max", "_rsi_min", "_rsi_max",
        "_price_at_min", "_price_at_max",
        "_price_pct_from_min", "_rsi_pct_from_min",
        "_price_pct_from_max", "_rsi_pct_from_max"
    ])


def supertrend(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 10,
    multiplier: float = 3.0,
) -> pl.DataFrame:
    """Supertrend: ATR band around the bar midpoint that ratchets with the trend.

    Basic bands are ``(high + low) / 2 -/+ multiplier * ATR(period)`` (Wilder
    ATR). The lower band may only rise while the prior close holds above it,
    and the upper band may only fall while the prior close holds below it.
    The trend flips up when the close breaks above the upper band and down
    when it breaks below the lower band. The first ``period - 1`` rows are
    null; the trend starts up on the first full bar.

    Args:
        df: OHLC DataFrame, oldest first, no null/NaN prices.
        high_col, low_col, close_col: Column names.
        period: ATR look-back (>= 1).
        multiplier: ATR multiple (> 0).

    Returns:
        DataFrame with added ``atr``, ``supertrend`` (the active band) and
        ``st_direction`` (1 uptrend, -1 downtrend) columns.

    Example:
        >>> df = pl.DataFrame({"high": [11.0, 12, 13], "low": [9.0, 10, 11],
        ...                    "close": [10.0, 11, 12]})
        >>> supertrend(df, period=2, multiplier=1.0)["st_direction"].to_list()
        [None, 1, 1]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    if not multiplier > 0:
        raise ValueError(f"multiplier must be > 0, got {multiplier}")

    out = atr(df, high_col=high_col, low_col=low_col, close_col=close_col, window=period)
    out = out.drop("true_range")
    hl2 = ((out[high_col] + out[low_col]) / 2).to_list()
    atr_v = out["atr"].to_list()
    close = out[close_col].to_list()

    n = out.height
    line: list = [None] * n
    direction: list = [None] * n
    upper = lower = None
    for i in range(period - 1, n):
        bu = hl2[i] + multiplier * atr_v[i]
        bl = hl2[i] - multiplier * atr_v[i]
        if upper is None:
            upper, lower, d = bu, bl, 1
        else:
            prev_close = close[i - 1]
            upper = bu if (bu < upper or prev_close > upper) else upper
            lower = bl if (bl > lower or prev_close < lower) else lower
            d = direction[i - 1]
            if d == 1 and close[i] < lower:
                d = -1
            elif d == -1 and close[i] > upper:
                d = 1
        direction[i] = d
        line[i] = lower if d == 1 else upper

    return out.with_columns(
        pl.Series("supertrend", line, dtype=pl.Float64),
        pl.Series("st_direction", direction, dtype=pl.Int8),
    )


def keltner_channels(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    window: int = 20,
    multiplier: float = 1.5,
) -> pl.DataFrame:
    """Keltner channels: EMA(close) -/+ multiplier * Wilder ATR.

    The first ``window - 1`` rows are null so the EMA and ATR have warmed up.

    Args:
        df: OHLC DataFrame, oldest first.
        high_col, low_col, close_col: Column names.
        window: EMA span and ATR period (>= 1).
        multiplier: ATR multiple (> 0).

    Returns:
        DataFrame with added ``kc_middle``, ``kc_upper`` and ``kc_lower``.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if not multiplier > 0:
        raise ValueError(f"multiplier must be > 0, got {multiplier}")

    out = atr(df, high_col=high_col, low_col=low_col, close_col=close_col, window=window)
    full = pl.int_range(pl.len()) >= window - 1
    mid = pl.col(close_col).ewm_mean(span=window, adjust=False)
    out = out.with_columns(pl.when(full).then(mid).alias("kc_middle"))
    return out.with_columns(
        (pl.col("kc_middle") + multiplier * pl.col("atr")).alias("kc_upper"),
        (pl.col("kc_middle") - multiplier * pl.col("atr")).alias("kc_lower"),
    ).drop(["true_range", "atr"])


def bollinger_squeeze(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    window: int = 20,
    bb_std: float = 2.0,
    kc_mult: float = 1.5,
) -> pl.DataFrame:
    """Volatility squeeze: Bollinger Bands fully inside the Keltner channel.

    A squeeze marks unusually compressed volatility; the bar where it ends
    ("fires") often precedes a directional move. Direction is read from the
    close versus the Keltner midline.

    Args:
        df: OHLC DataFrame, oldest first.
        high_col, low_col, close_col: Column names.
        window: Shared look-back for both band sets (>= 2).
        bb_std: Bollinger standard-deviation multiple (> 0).
        kc_mult: Keltner ATR multiple (> 0).

    Returns:
        DataFrame with Bollinger and Keltner columns plus ``squeeze_on``
        (bool, null during warm-up) and ``squeeze_fired`` (True on the first
        bar after a squeeze ends).
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if not bb_std > 0:
        raise ValueError(f"bb_std must be > 0, got {bb_std}")

    out = bollinger_bands(df, price_col=close_col, window=window, num_std=bb_std)
    out = keltner_channels(
        out, high_col=high_col, low_col=low_col, close_col=close_col,
        window=window, multiplier=kc_mult,
    )
    on = (pl.col("bb_upper") < pl.col("kc_upper")) & (pl.col("bb_lower") > pl.col("kc_lower"))
    out = out.with_columns(on.alias("squeeze_on"))
    return out.with_columns(
        (pl.col("squeeze_on").shift(1) & ~pl.col("squeeze_on")).fill_null(False).alias("squeeze_fired")
    )


def parabolic_sar(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    step: float = 0.02,
    max_step: float = 0.2,
) -> pl.DataFrame:
    """Wilder's Parabolic SAR (stop and reverse).

    The SAR trails price and accelerates toward the extreme point (EP) by an
    acceleration factor that grows by ``step`` on each new extreme, capped at
    ``max_step``. It never moves inside the prior two bars' range; when price
    crosses it the trend reverses and the SAR jumps to the old EP. The trend
    starts up on the first bar (SAR = first low), whose row is null.

    Args:
        df: OHLC DataFrame, oldest first, no null/NaN prices.
        high_col, low_col: Column names.
        step: Acceleration factor start and increment (> 0).
        max_step: Acceleration factor cap (>= step).

    Returns:
        DataFrame with added ``psar``, ``psar_direction`` (1 up, -1 down) and
        ``psar_af`` columns. The SAR on each row is the stop for that bar.

    Example:
        >>> df = pl.DataFrame({"high": [10.0, 11, 12], "low": [9.0, 10, 11]})
        >>> parabolic_sar(df)["psar_direction"].to_list()
        [None, 1, 1]
    """
    if not step > 0:
        raise ValueError(f"step must be > 0, got {step}")
    if not max_step >= step:
        raise ValueError(f"max_step must be >= step, got {max_step}")

    high = df[high_col].to_list()
    low = df[low_col].to_list()
    n = df.height
    sar_out: list = [None] * n
    dir_out: list = [None] * n
    af_out: list = [None] * n
    if n:
        up, sar, ep, af = True, low[0], high[0], step
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, low[i - 1], low[i - 2] if i >= 2 else low[i - 1])
            if low[i] < sar:
                up, sar, ep, af = False, ep, low[i], step
            elif high[i] > ep:
                ep, af = high[i], min(af + step, max_step)
        else:
            sar = max(sar, high[i - 1], high[i - 2] if i >= 2 else high[i - 1])
            if high[i] > sar:
                up, sar, ep, af = True, ep, high[i], step
            elif low[i] < ep:
                ep, af = low[i], min(af + step, max_step)
        sar_out[i], dir_out[i], af_out[i] = sar, 1 if up else -1, af

    return df.with_columns(
        pl.Series("psar", sar_out, dtype=pl.Float64),
        pl.Series("psar_direction", dir_out, dtype=pl.Int8),
        pl.Series("psar_af", af_out, dtype=pl.Float64),
    )


def donchian_channels(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    window: int = 20,
) -> pl.DataFrame:
    """Donchian channels: rolling highest high / lowest low over ``window`` bars.

    A breakout is a close beyond the *prior* bar's channel (the current bar is
    always inside its own channel, so comparing to it would never fire).

    Args:
        df: OHLC DataFrame, oldest first.
        high_col, low_col, close_col: Column names.
        window: Look-back bars (>= 1).

    Returns:
        DataFrame with added ``dc_upper``, ``dc_lower``, ``dc_middle`` (null
        during warm-up) and ``dc_breakout`` (1 above prior upper, -1 below
        prior lower, 0 otherwise; null until a prior channel exists).

    Example:
        >>> df = pl.DataFrame({"high": [2.0, 3, 5], "low": [1.0, 2, 4], "close": [1.5, 2.5, 4.5]})
        >>> donchian_channels(df, window=2)["dc_breakout"].to_list()
        [None, None, 1]
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    out = df.with_columns(
        pl.col(high_col).rolling_max(window_size=window).alias("dc_upper"),
        pl.col(low_col).rolling_min(window_size=window).alias("dc_lower"),
    ).with_columns(((pl.col("dc_upper") + pl.col("dc_lower")) / 2).alias("dc_middle"))
    prev_up, prev_lo = pl.col("dc_upper").shift(1), pl.col("dc_lower").shift(1)
    return out.with_columns(
        pl.when(prev_up.is_null()).then(None)
        .when(pl.col(close_col) > prev_up).then(1)
        .when(pl.col(close_col) < prev_lo).then(-1)
        .otherwise(0).cast(pl.Int8).alias("dc_breakout")
    )


def aroon(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    period: int = 25,
) -> pl.DataFrame:
    """Aroon up/down: how recently the period's high and low were set.

    ``aroon_up = 100 * (period - bars_since_highest_high) / period`` over the
    last ``period + 1`` bars (likewise ``aroon_down`` with the low). Ties go to
    the most recent bar, so a flat market reads 100/100 (oscillator 0).

    Args:
        df: OHLC DataFrame, oldest first, no null/NaN prices.
        high_col, low_col: Column names.
        period: Look-back bars (>= 1).

    Returns:
        DataFrame with added ``aroon_up``, ``aroon_down`` and
        ``aroon_osc`` (up - down, -100..100); the first ``period`` rows are null.

    Example:
        >>> df = pl.DataFrame({"high": [1.0, 2, 3], "low": [0.5, 1.5, 2.5]})
        >>> aroon(df, period=2)["aroon_up"].to_list()
        [None, None, 100.0]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    n = df.height
    up = np.full(n, np.nan)
    down = np.full(n, np.nan)
    if n > period:
        win = period + 1
        hi = np.lib.stride_tricks.sliding_window_view(df[high_col].to_numpy().astype(float), win)
        lo = np.lib.stride_tricks.sliding_window_view(df[low_col].to_numpy().astype(float), win)
        # argmax on the reversed window = bars since the most recent extreme.
        up[period:] = 100.0 * (period - np.argmax(hi[:, ::-1], axis=1)) / period
        down[period:] = 100.0 * (period - np.argmin(lo[:, ::-1], axis=1)) / period
    return df.with_columns(
        pl.Series("aroon_up", up).fill_nan(None),
        pl.Series("aroon_down", down).fill_nan(None),
    ).with_columns((pl.col("aroon_up") - pl.col("aroon_down")).alias("aroon_osc"))


def vortex(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 14,
) -> pl.DataFrame:
    """Vortex indicator (VI+ / VI-): directional movement normalised by true range.

    ``VM+ = |high - prior low|``, ``VM- = |low - prior high|``,
    ``TR = max(high - low, |high - prior close|, |low - prior close|)``;
    ``VI± = sum(VM±, period) / sum(TR, period)``. VI+ above VI- reads as an uptrend.

    Args:
        df: OHLC DataFrame, oldest first, no null/NaN prices.
        high_col, low_col, close_col: Column names.
        period: Summation window (>= 1).

    Returns:
        DataFrame with added ``vi_plus``, ``vi_minus`` and ``vi_diff``
        (plus - minus); the first ``period`` rows are null (bar 0 has no prior
        bar). Zero total true range (flat window) gives null, not inf.

    Example:
        >>> df = pl.DataFrame({"high": [2.0, 3, 4], "low": [1.0, 2, 3], "close": [1.5, 2.5, 3.5]})
        >>> vortex(df, period=2)["vi_minus"].to_list()
        [None, None, 0.0]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    h, lo, c = pl.col(high_col), pl.col(low_col), pl.col(close_col)
    tr = pl.max_horizontal(h - lo, (h - c.shift(1)).abs(), (lo - c.shift(1)).abs())
    tr = pl.when(c.shift(1).is_null()).then(None).otherwise(tr)
    tr_sum = pl.when(tr.rolling_sum(window_size=period) > 0).then(tr.rolling_sum(window_size=period))
    out = df.with_columns(
        ((h - lo.shift(1)).abs().rolling_sum(window_size=period) / tr_sum).alias("vi_plus"),
        ((lo - h.shift(1)).abs().rolling_sum(window_size=period) / tr_sum).alias("vi_minus"),
    )
    return out.with_columns((pl.col("vi_plus") - pl.col("vi_minus")).alias("vi_diff"))


def money_flow_index(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
    period: int = 14,
) -> pl.DataFrame:
    """Money Flow Index: a volume-weighted RSI on typical price.

    Typical price ``tp = (high + low + close) / 3``; raw flow ``tp * volume``
    counts as positive when ``tp`` rose versus the prior bar and negative when
    it fell (unchanged bars count as neither).
    ``MFI = 100 * pos_sum / (pos_sum + neg_sum)`` over ``period`` bars.

    Args:
        df: OHLCV DataFrame, oldest first, no null/NaN values.
        high_col, low_col, close_col, volume_col: Column names.
        period: Summation window (>= 1).

    Returns:
        DataFrame with added ``mfi`` (0..100); the first ``period`` rows are
        null. A window with no flow at all (flat price or zero volume) reads 50.

    Example:
        >>> df = pl.DataFrame({"high": [2.0, 3, 4], "low": [1.0, 2, 3],
        ...                    "close": [1.5, 2.5, 3.5], "volume": [10.0, 10, 10]})
        >>> money_flow_index(df, period=2)["mfi"].to_list()
        [None, None, 100.0]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    tp = (pl.col(high_col) + pl.col(low_col) + pl.col(close_col)) / 3
    flow = tp * pl.col(volume_col)
    chg = tp - tp.shift(1)
    pos = pl.when(chg > 0).then(flow).otherwise(0.0).rolling_sum(window_size=period)
    neg = pl.when(chg < 0).then(flow).otherwise(0.0).rolling_sum(window_size=period)
    # Row 0 has no prior bar; mask it so the window starts at row `period`.
    valid = chg.is_not_null().cast(pl.Int32).rolling_sum(window_size=period) == period
    mfi = pl.when(~valid).then(None).when(pos + neg == 0).then(50.0).otherwise(100 * pos / (pos + neg))
    return df.with_columns(mfi.cast(pl.Float64).alias("mfi"))


def ichimoku(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    tenkan: int = 9,
    kijun: int = 26,
    senkou: int = 52,
    displacement: int = 26,
) -> pl.DataFrame:
    """Ichimoku Kinko Hyo lines, with the cloud aligned to the bar it applies to.

    Each line is a rolling ``(highest high + lowest low) / 2`` midpoint.
    ``lead_a = (tenkan + kijun) / 2`` and ``lead_b`` (the ``senkou`` midpoint)
    are plotted ``displacement`` bars ahead, so the cloud *at* bar t is the lead
    value from bar ``t - displacement``: no look-ahead. The chikou span is just
    the close shifted back, so it is left to callers (compare close to the close
    ``displacement`` bars ago).

    Args:
        df: OHLC DataFrame, oldest first, no null/NaN prices.
        high_col, low_col: Column names.
        tenkan, kijun, senkou: Midpoint windows (>= 1).
        displacement: Bars the cloud is projected forward (>= 1).

    Returns:
        DataFrame with added ``ichi_tenkan``, ``ichi_kijun``, ``ichi_lead_a``,
        ``ichi_lead_b`` (the forward cloud computed at this bar) and
        ``ichi_senkou_a``, ``ichi_senkou_b`` (the cloud in force at this bar);
        null during warm-up.

    Example:
        >>> df = pl.DataFrame({"high": [2.0, 4, 6, 8], "low": [1.0, 3, 5, 7]})
        >>> ichimoku(df, tenkan=1, kijun=2, senkou=3, displacement=1)["ichi_senkou_b"].to_list()
        [None, None, None, 3.5]
    """
    for name, val in (("tenkan", tenkan), ("kijun", kijun), ("senkou", senkou), ("displacement", displacement)):
        if val < 1:
            raise ValueError(f"{name} must be >= 1, got {val}")

    def mid(w: int) -> pl.Expr:
        return (pl.col(high_col).rolling_max(window_size=w) + pl.col(low_col).rolling_min(window_size=w)) / 2

    out = df.with_columns(
        mid(tenkan).alias("ichi_tenkan"),
        mid(kijun).alias("ichi_kijun"),
        mid(senkou).alias("ichi_lead_b"),
    ).with_columns(((pl.col("ichi_tenkan") + pl.col("ichi_kijun")) / 2).alias("ichi_lead_a"))
    return out.with_columns(
        pl.col("ichi_lead_a").shift(displacement).alias("ichi_senkou_a"),
        pl.col("ichi_lead_b").shift(displacement).alias("ichi_senkou_b"),
    )


def chaikin_money_flow(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
    period: int = 20,
) -> pl.DataFrame:
    """Chaikin Money Flow: volume-weighted location of the close in each bar's range.

    Money-flow multiplier ``mfm = ((close - low) - (high - close)) / (high - low)``
    (+1 = closed at the high, -1 = at the low, 0 for a zero-range bar);
    ``CMF = sum(mfm * volume, period) / sum(volume, period)``, in [-1, 1].

    Args:
        df: OHLCV DataFrame, oldest first, no null/NaN values.
        high_col, low_col, close_col, volume_col: Column names.
        period: Summation window (>= 1).

    Returns:
        DataFrame with added ``cmf``; the first ``period - 1`` rows are null,
        and a window with zero total volume is null rather than NaN.

    Example:
        >>> df = pl.DataFrame({"high": [2.0, 2], "low": [1.0, 1],
        ...                    "close": [2.0, 1.0], "volume": [30.0, 10]})
        >>> chaikin_money_flow(df, period=2)["cmf"].to_list()
        [None, 0.5]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    h, lo, c, v = pl.col(high_col), pl.col(low_col), pl.col(close_col), pl.col(volume_col)
    mfm = pl.when(h > lo).then(((c - lo) - (h - c)) / (h - lo)).otherwise(0.0)
    vol_sum = v.rolling_sum(window_size=period)
    cmf = pl.when(vol_sum > 0).then((mfm * v).rolling_sum(window_size=period) / vol_sum)
    return df.with_columns(cmf.cast(pl.Float64).alias("cmf"))


def choppiness_index(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 14,
) -> pl.DataFrame:
    """Choppiness Index: how much of the window's travel went nowhere.

    ``CHOP = 100 * log10(sum(TR, period) / (max(high, period) - min(low, period))) / log10(period)``.
    Near 100 = sideways chop (lots of true range, little net range); near 0 =
    a clean trend. Common reads: > 61.8 choppy, < 38.2 trending. Bar 0's true
    range is ``high - low`` (no prior close).

    Args:
        df: OHLC DataFrame, oldest first, no null/NaN prices.
        high_col, low_col, close_col: Column names.
        period: Window (>= 2; log10(1) = 0).

    Returns:
        DataFrame with added ``chop``; the first ``period - 1`` rows are null,
        and a flat window (zero high-low range) is null rather than inf.

    Example:
        >>> df = pl.DataFrame({"high": [2.0, 3.0], "low": [1.0, 2.0], "close": [2.0, 3.0]})
        >>> chop = choppiness_index(df, period=2)["chop"].to_list()
        >>> chop[0] is None, round(chop[1], 6)
        (True, 0.0)
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    h, lo, pc = pl.col(high_col), pl.col(low_col), pl.col(close_col).shift(1)
    tr = pl.max_horizontal(h - lo, (h - pc).abs(), (lo - pc).abs())  # null pc -> h - lo
    rng = h.rolling_max(window_size=period) - lo.rolling_min(window_size=period)
    chop = pl.when(rng > 0).then(
        100 * (tr.rolling_sum(window_size=period) / rng).log10() / np.log10(period)
    )
    return df.with_columns(chop.cast(pl.Float64).alias("chop"))


def kaufman_efficiency(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 10,
    fast: int = 2,
    slow: int = 30,
) -> pl.DataFrame:
    """Kaufman Efficiency Ratio and Adaptive Moving Average (KAMA).

    ``ER = |close - close[period ago]| / sum(|close - prev close|, period)``,
    in [0, 1]: 1 = every bar moved the same way, 0 = pure noise. KAMA's
    smoothing constant ``sc = (ER * (2/(fast+1) - 2/(slow+1)) + 2/(slow+1))**2``
    so the average hugs price in clean trends and freezes in chop:
    ``kama = kama_prev + sc * (close - kama_prev)``, seeded with the close on
    the first bar where ER exists.

    Args:
        df: DataFrame with a close column, oldest first, no null/NaN values.
        close_col: Close column name.
        period: ER lookback (>= 1).
        fast, slow: Fastest/slowest EMA spans (1 <= fast < slow).

    Returns:
        DataFrame with added ``er`` and ``kama``; the first ``period`` rows are
        null. A window with no movement at all has ER 0 (KAMA then barely moves).

    Example:
        >>> df = pl.DataFrame({"close": [1.0, 2, 3, 4]})
        >>> out = kaufman_efficiency(df, period=2)
        >>> out["er"].to_list()
        [None, None, 1.0, 1.0]
        >>> out["kama"].to_list()[2]
        3.0
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    if not 1 <= fast < slow:
        raise ValueError(f"need 1 <= fast < slow, got fast={fast}, slow={slow}")

    c = pl.col(close_col)
    noise = c.diff().abs().rolling_sum(window_size=period)
    er = pl.when(noise > 0).then((c - c.shift(period)).abs() / noise).otherwise(
        pl.when(noise.is_not_null()).then(0.0)
    )
    out = df.with_columns(er.cast(pl.Float64).alias("er"))

    fast_sc, slow_sc = 2 / (fast + 1), 2 / (slow + 1)
    closes = out[close_col].cast(pl.Float64).to_numpy()
    ers = out["er"].to_numpy()
    kama = np.full(len(closes), np.nan)
    if len(closes) > period:
        kama[period] = closes[period]
        for i in range(period + 1, len(closes)):
            sc = (ers[i] * (fast_sc - slow_sc) + slow_sc) ** 2
            kama[i] = kama[i - 1] + sc * (closes[i] - kama[i - 1])
    return out.with_columns(pl.Series("kama", kama).fill_nan(None))


def elder_ray(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 13,
) -> pl.DataFrame:
    """Elder Ray: bull and bear power around an EMA of the close.

    ``bull_power = high - EMA(close, period)`` (how far buyers pushed above
    value) and ``bear_power = low - EMA(close, period)`` (how far sellers
    pushed below it). Also adds ``ema`` and its one-bar slope ``ema_slope``.

    Args:
        df: OHLC DataFrame, oldest first, no null/NaN prices.
        high_col, low_col, close_col: Column names.
        period: EMA span (>= 1).

    Returns:
        DataFrame with added ``ema``, ``ema_slope``, ``bull_power``,
        ``bear_power``; the first ``period - 1`` rows are null (EMA warm-up).

    Example:
        >>> df = pl.DataFrame({"high": [3.0, 4], "low": [1.0, 2], "close": [2.0, 3]})
        >>> out = elder_ray(df, period=1)
        >>> out["bull_power"].to_list(), out["bear_power"].to_list()
        ([1.0, 1.0], [-1.0, -1.0])
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    ema = pl.col(close_col).ewm_mean(span=period, adjust=False, min_samples=period)
    out = df.with_columns(ema.cast(pl.Float64).alias("ema"))
    return out.with_columns(
        pl.col("ema").diff().alias("ema_slope"),
        (pl.col(high_col) - pl.col("ema")).alias("bull_power"),
        (pl.col(low_col) - pl.col("ema")).alias("bear_power"),
    )


PIVOT_LEVELS = ("s3", "s2", "s1", "pivot", "r1", "r2", "r3")


def pivot_points(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    method: str = "classic",
) -> pl.DataFrame:
    """Floor pivot points for each bar, built from the *previous* bar (no look-ahead).

    ``pivot = (H + L + C) / 3`` of the prior bar, range ``R = H - L``.

    - classic: ``r1 = 2P - L``, ``s1 = 2P - H``, ``r2/s2 = P +/- R``,
      ``r3 = H + 2(P - L)``, ``s3 = L - 2(H - P)``.
    - fibonacci: ``r1/r2/r3 = P + 0.382R / 0.618R / 1.0R``, supports mirrored.

    Args:
        df: OHLC DataFrame (e.g. daily bars to get the next session's levels),
            oldest first, no null/NaN prices.
        high_col, low_col, close_col: Column names.
        method: ``"classic"`` or ``"fibonacci"``.

    Returns:
        DataFrame with added ``s3, s2, s1, pivot, r1, r2, r3``; row 0 is null.

    Example:
        >>> df = pl.DataFrame({"high": [12.0, 0], "low": [9.0, 0], "close": [9.0, 0]})
        >>> pivot_points(df).row(1, named=True)["pivot"], pivot_points(df)["r1"][1]
        (10.0, 11.0)
    """
    if method not in ("classic", "fibonacci"):
        raise ValueError(f"method must be 'classic' or 'fibonacci', got {method!r}")

    h, lo, c = (pl.col(x).shift(1) for x in (high_col, low_col, close_col))
    p = (h + lo + c) / 3
    rng = h - lo
    if method == "classic":
        levels = {"s3": lo - 2 * (h - p), "s2": p - rng, "s1": 2 * p - h,
                  "r1": 2 * p - lo, "r2": p + rng, "r3": h + 2 * (p - lo)}
    else:
        levels = {f"{side}{i}": p + sign * k * rng
                  for i, k in enumerate((0.382, 0.618, 1.0), 1)
                  for side, sign in (("r", 1), ("s", -1))}
    levels["pivot"] = p
    return df.with_columns([levels[k].cast(pl.Float64).alias(k) for k in PIVOT_LEVELS])


def stoch_rsi(
    df: pl.DataFrame,
    close_col: str = "close",
    rsi_period: int = 14,
    stoch_period: int = 14,
    k_smooth: int = 3,
    d_smooth: int = 3,
) -> pl.DataFrame:
    """Stochastic RSI: where RSI sits inside its own recent range, 0-100.

    ``raw = 100 * (rsi - min(rsi, n)) / (max(rsi, n) - min(rsi, n))``;
    ``stochrsi_k`` is ``raw`` smoothed by a ``k_smooth`` SMA and ``stochrsi_d``
    is ``k`` smoothed by a ``d_smooth`` SMA. A window where RSI never moved
    reads a neutral 50 instead of dividing by zero.

    Args:
        df: DataFrame with a close column, oldest first, no null/NaN values.
        close_col: Close column name.
        rsi_period, stoch_period, k_smooth, d_smooth: Lookbacks (>= 1).

    Returns:
        DataFrame with added ``stochrsi_k`` and ``stochrsi_d``; warmup rows are null.

    Example:
        >>> df = pl.DataFrame({"close": [1.0, 2, 3, 2, 1]})
        >>> stoch_rsi(df, rsi_period=2, stoch_period=2, k_smooth=1, d_smooth=1)["stochrsi_k"].to_list()
        [None, 100.0, 50.0, 0.0, 0.0]
    """
    for name, v in (("rsi_period", rsi_period), ("stoch_period", stoch_period),
                    ("k_smooth", k_smooth), ("d_smooth", d_smooth)):
        if v < 1:
            raise ValueError(f"{name} must be >= 1, got {v}")

    r = rsi(df.select(pl.col(close_col).cast(pl.Float64)), price_col=close_col, period=rsi_period)["rsi"]
    lo = r.rolling_min(window_size=stoch_period)
    hi = r.rolling_max(window_size=stoch_period)
    raw = pl.select(_safe_ratio(100 * (pl.lit(r) - pl.lit(lo)), pl.lit(hi) - pl.lit(lo), 50.0)).to_series()
    k = raw.rolling_mean(window_size=k_smooth).clip(0.0, 100.0)  # rolling-sum float noise
    d = k.rolling_mean(window_size=d_smooth).clip(0.0, 100.0)
    return df.with_columns(k.alias("stochrsi_k"), d.alias("stochrsi_d"))


def trix(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 15,
    signal: int = 9,
) -> pl.DataFrame:
    """TRIX: percent rate of change of a triple-smoothed EMA, plus a signal line.

    ``ema3 = EMA(EMA(EMA(close, period)))``, ``trix = 100 * ema3.pct_change()``
    (percent per bar), ``trix_signal = EMA(trix, signal)``. Triple smoothing
    filters out moves shorter than ``period``, so zero-line and signal crosses
    flag the underlying trend turning.

    Args:
        df: DataFrame with a close column, oldest first, no null/NaN values,
            prices > 0.
        close_col: Close column name.
        period: EMA span (>= 1).
        signal: Signal EMA span (>= 1).

    Returns:
        DataFrame with added ``trix`` and ``trix_signal``; row 0 is null.

    Example:
        >>> df = pl.DataFrame({"close": [10.0, 10, 10]})
        >>> trix(df, period=2, signal=2)["trix"].to_list()
        [None, 0.0, 0.0]
    """
    if period < 1 or signal < 1:
        raise ValueError(f"period and signal must be >= 1, got {period}, {signal}")

    ema3 = pl.col(close_col).cast(pl.Float64)
    for _ in range(3):
        ema3 = ema3.ewm_mean(span=period, adjust=False)
    out = df.with_columns((100 * ema3.pct_change()).alias("trix"))
    return out.with_columns(
        pl.col("trix").ewm_mean(span=signal, adjust=False, ignore_nulls=True).alias("trix_signal")
    )


def connors_rsi(
    df: pl.DataFrame,
    close_col: str = "close",
    rsi_period: int = 3,
    streak_period: int = 2,
    rank_period: int = 100,
) -> pl.DataFrame:
    """Connors RSI: mean of price RSI, up/down-streak RSI and return percent rank, 0-100.

    - ``crsi_rsi``: RSI of close over ``rsi_period``.
    - ``crsi_streak``: signed run length of consecutive up (+) / down (-) closes
      (an unchanged close resets it to 0), and its RSI over ``streak_period``.
    - ``crsi_rank``: percent of the previous ``rank_period`` one-bar returns
      strictly below today's.

    ``crsi = (rsi + streak_rsi + rank) / 3``. Built for short-term mean
    reversion: low readings (< 10) are oversold, high (> 90) overbought.

    Args:
        df: DataFrame with a close column, oldest first, no null/NaN values, prices > 0.
        close_col: Close column name.
        rsi_period, streak_period, rank_period: Lookbacks (>= 1).

    Returns:
        DataFrame with added ``crsi_streak`` and ``crsi``; ``crsi`` is null
        until ``rank_period`` past returns exist.

    Example:
        >>> df = pl.DataFrame({"close": [10.0, 11, 12, 12, 11]})
        >>> connors_rsi(df, rank_period=2)["crsi_streak"].to_list()
        [0, 1, 2, 0, -1]
    """
    for name, v in (("rsi_period", rsi_period), ("streak_period", streak_period),
                    ("rank_period", rank_period)):
        if v < 1:
            raise ValueError(f"{name} must be >= 1, got {v}")

    closes = df[close_col].cast(pl.Float64).to_numpy()
    n = len(closes)
    streak = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        if closes[i] > closes[i - 1]:
            streak[i] = streak[i - 1] + 1 if streak[i - 1] > 0 else 1
        elif closes[i] < closes[i - 1]:
            streak[i] = streak[i - 1] - 1 if streak[i - 1] < 0 else -1
    rets = np.full(n, np.nan)
    rets[1:] = closes[1:] / closes[:-1] - 1
    rank = np.full(n, np.nan)
    for i in range(rank_period + 1, n):
        rank[i] = 100.0 * np.mean(rets[i - rank_period:i] < rets[i])

    price_rsi = rsi(pl.DataFrame({"c": closes}), price_col="c", period=rsi_period)["rsi"].to_numpy()
    streak_rsi = rsi(pl.DataFrame({"c": streak.astype(float)}), price_col="c",
                     period=streak_period)["rsi"].to_numpy()
    crsi = (price_rsi + streak_rsi + rank) / 3
    return df.with_columns(
        pl.Series("crsi_streak", streak),
        pl.Series("crsi", crsi).fill_nan(None),
    )


def indicator_confluence(df: pl.DataFrame, chop_threshold: float = 61.8) -> dict:
    """Combine trend, momentum and money-flow indicators into one vote on the last bar.

    Votes (each +1 bullish, -1 bearish, 0 neutral):

    - trend: MACD histogram sign, Aroon oscillator sign, Vortex VI+ vs VI-,
      Supertrend direction. Weighted 0.5 when the Choppiness Index (14) is
      above ``chop_threshold`` (trend signals whipsaw in sideways markets).
    - momentum (contrarian): RSI(14) >= 70 bearish, <= 30 bullish.
    - volume (only if a ``volume`` column exists): MFI(14) >= 80 bearish /
      <= 20 bullish, and CMF(20) beyond +/-0.05.

    An indicator still warming up (null on the last bar) is left out of both
    the numerator and the weight total.

    Args:
        df: OHLC(V) DataFrame with ``high``, ``low``, ``close`` (and optionally
            ``volume``) columns, oldest first, no null/NaN values.
        chop_threshold: Choppiness level above which trend votes are halved.

    Returns:
        Dict with ``score`` (weighted mean vote, -1..1, 0 when nothing voted),
        ``votes`` (name -> vote, None if unavailable), ``chop`` (last value or
        None), ``choppy`` (bool) and ``n_votes`` (indicators that voted).

    Example:
        >>> n = 60
        >>> df = pl.DataFrame({"high": [10.5 + i for i in range(n)],
        ...                    "low": [9.5 + i for i in range(n)],
        ...                    "close": [10.4 + i for i in range(n)]})
        >>> res = indicator_confluence(df)
        >>> res["votes"]["supertrend"], res["choppy"]
        (1, False)
    """
    def last(frame: pl.DataFrame, col: str):
        v = frame[col][-1]
        return None if v is None or not np.isfinite(v) else float(v)

    def sign(v, dead: float = 0.0):
        return None if v is None else (v > dead) - (v < -dead)

    chop = last(choppiness_index(df), "chop")
    choppy = chop is not None and chop > chop_threshold
    trend_w = 0.5 if choppy else 1.0

    r = last(rsi(df), "rsi")
    st = last(supertrend(df), "st_direction")
    votes = {
        "macd": sign(last(macd(df), "macd_histogram")),
        "aroon": sign(last(aroon(df), "aroon_osc")),
        "vortex": sign(last(vortex(df), "vi_diff")),
        "supertrend": None if st is None else int(st),
        "rsi": None if r is None else (r <= 30) - (r >= 70),
    }
    weights = {k: trend_w for k in ("macd", "aroon", "vortex", "supertrend")}
    weights["rsi"] = 1.0
    if "volume" in df.columns:
        m = last(money_flow_index(df), "mfi")
        votes["mfi"] = None if m is None else (m <= 20) - (m >= 80)
        votes["cmf"] = sign(last(chaikin_money_flow(df), "cmf"), 0.05)
        weights["mfi"] = weights["cmf"] = 1.0

    cast = {k: v for k, v in votes.items() if v is not None}
    total = sum(weights[k] for k in cast)
    score = sum(weights[k] * v for k, v in cast.items()) / total if total else 0.0
    return {"score": score, "votes": votes, "chop": chop, "choppy": choppy, "n_votes": len(cast)}


def ultimate_oscillator(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    periods: tuple = (7, 14, 28),
) -> pl.DataFrame:
    """Ultimate Oscillator (Williams): buying pressure over true range on three horizons, 0-100.

    ``bp = close - min(low, prev_close)``, ``tr = max(high, prev_close) - min(low, prev_close)``,
    ``avg_k = sum(bp, k) / sum(tr, k)`` and ``uo = 100 * (4*avg_s + 2*avg_m + avg_l) / 7``.
    A window with zero total range reads 0.5 (neutral) instead of dividing by zero.

    Args:
        df: DataFrame with high/low/close, oldest first, no null/NaN values.
        high_col, low_col, close_col: Column names.
        periods: (short, medium, long) lookbacks, each >= 1.

    Returns:
        DataFrame with added ``uo``; null until the long window has a previous close.

    Example:
        >>> df = pl.DataFrame({"high": [2.0] * 4, "low": [1.0] * 4, "close": [2.0] * 4})
        >>> ultimate_oscillator(df, periods=(1, 2, 3))["uo"].to_list()
        [None, None, None, 100.0]
    """
    if len(periods) != 3 or min(periods) < 1:
        raise ValueError(f"periods must be three lookbacks >= 1, got {periods}")

    prev = pl.col(close_col).shift(1)
    lo = pl.min_horizontal(pl.col(low_col), prev)
    bp = pl.col(close_col) - lo
    tr = pl.max_horizontal(pl.col(high_col), prev) - lo
    # Row 0 has no prev close; null it so windows only count real bars.
    bp = pl.when(prev.is_null()).then(None).otherwise(bp)
    tr = pl.when(prev.is_null()).then(None).otherwise(tr)

    def avg(k: int) -> pl.Expr:
        s_tr = tr.rolling_sum(k)
        return pl.when(s_tr > 0).then(bp.rolling_sum(k) / s_tr).otherwise(
            pl.when(s_tr.is_null()).then(None).otherwise(0.5)
        )

    s, m, l = periods
    return df.with_columns((100 * (4 * avg(s) + 2 * avg(m) + avg(l)) / 7).alias("uo"))


def fisher_transform(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    period: int = 10,
) -> pl.DataFrame:
    """Ehlers Fisher Transform of the median price, plus its one-bar trigger.

    The median price ``(high + low) / 2`` is scaled to [-1, 1] within its
    ``period`` range, smoothed (``v = 0.66 * x + 0.67 * v_prev``, clipped to
    +/-0.999) and mapped through ``0.5 * ln((1 + v) / (1 - v))`` with half of
    the prior value carried forward. The result is near-Gaussian, so turns at
    extremes (|fisher| > ~1.5) are sharp reversal cues. ``fisher_trigger`` is
    the previous bar's value; fisher crossing it marks the turn. A flat window
    scales to the midpoint (0).

    Args:
        df: DataFrame with high/low, oldest first, no null/NaN values.
        high_col, low_col: Column names.
        period: Range lookback (>= 2).

    Returns:
        DataFrame with added ``fisher`` and ``fisher_trigger``; null during warmup.

    Example:
        >>> df = pl.DataFrame({"high": [2.0] * 4, "low": [1.0] * 4})
        >>> fisher_transform(df, period=2)["fisher"].to_list()
        [None, 0.0, 0.0, 0.0]
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    hi = df[high_col].cast(pl.Float64).to_numpy()
    lo = df[low_col].cast(pl.Float64).to_numpy()
    mid = (hi + lo) / 2
    n = len(mid)
    fish = np.full(n, np.nan)
    v_prev = f_prev = 0.0
    for i in range(period - 1, n):
        win = mid[i - period + 1:i + 1]
        rng = win.max() - win.min()
        x = (mid[i] - win.min()) / rng - 0.5 if rng > 0 else 0.0
        v = float(np.clip(0.66 * x + 0.67 * v_prev, -0.999, 0.999))
        f_prev = fish[i] = 0.5 * np.log((1 + v) / (1 - v)) + 0.5 * f_prev
        v_prev = v
    fs = pl.Series("fisher", fish).fill_nan(None)
    return df.with_columns(fs, fs.shift(1).alias("fisher_trigger"))


def ppo(
    df: pl.DataFrame,
    close_col: str = "close",
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pl.DataFrame:
    """Percentage Price Oscillator: MACD expressed as percent of the slow EMA.

    ``ppo = 100 * (EMA(fast) - EMA(slow)) / EMA(slow)``, ``ppo_signal = EMA(ppo, signal)``,
    ``ppo_hist = ppo - ppo_signal``. Unlike MACD it is scale-free, so values
    compare across tickers and across price levels of one ticker.

    Args:
        df: DataFrame with a close column, oldest first, prices > 0.
        close_col: Close column name.
        fast, slow: EMA spans with 1 <= fast < slow.
        signal: Signal EMA span (>= 1).

    Returns:
        DataFrame with added ``ppo``, ``ppo_signal`` and ``ppo_hist``.

    Example:
        >>> ppo(pl.DataFrame({"close": [10.0, 10, 10]}), fast=2, slow=3, signal=2)["ppo"].to_list()
        [0.0, 0.0, 0.0]
    """
    if not 1 <= fast < slow or signal < 1:
        raise ValueError(f"need 1 <= fast < slow and signal >= 1, got {fast}, {slow}, {signal}")

    c = pl.col(close_col).cast(pl.Float64)
    slow_ema = c.ewm_mean(span=slow, adjust=False)
    out = df.with_columns((100 * (c.ewm_mean(span=fast, adjust=False) - slow_ema) / slow_ema).alias("ppo"))
    out = out.with_columns(pl.col("ppo").ewm_mean(span=signal, adjust=False).alias("ppo_signal"))
    return out.with_columns((pl.col("ppo") - pl.col("ppo_signal")).alias("ppo_hist"))


def chande_momentum(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 14,
) -> pl.DataFrame:
    """Chande Momentum Oscillator: net up-move share of total movement, in [-100, 100].

    ``cmo = 100 * (sum_up - sum_down) / (sum_up + sum_down)`` over ``period``
    close-to-close changes. Unlike RSI it is unsmoothed and symmetric around 0;
    readings beyond +/-50 are conventionally overbought/oversold. A window with
    no movement is 0 (neutral), not NaN.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        period: Number of changes summed (>= 1).

    Returns:
        DataFrame with added ``cmo``; null for the first ``period`` rows.

    Example:
        >>> chande_momentum(pl.DataFrame({"close": [1.0, 2, 3, 4]}), period=2)["cmo"].to_list()
        [None, None, 100.0, 100.0]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    d = pl.col(close_col).cast(pl.Float64).diff()
    up = d.clip(lower_bound=0).rolling_sum(period)
    down = (-d).clip(lower_bound=0).rolling_sum(period)
    return df.with_columns(_safe_ratio(100 * (up - down), up + down, 0.0).alias("cmo"))


def awesome_oscillator(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    fast: int = 5,
    slow: int = 34,
) -> pl.DataFrame:
    """Bill Williams' Awesome Oscillator: fast minus slow SMA of the median price.

    ``ao = SMA((high + low) / 2, fast) - SMA((high + low) / 2, slow)``.
    Positive means short-term momentum above the longer baseline; zero-line
    crosses and the bar-over-bar change (``ao_delta``, "green"/"red" bars) are
    the usual signals.

    Args:
        df: DataFrame with high/low, oldest first.
        high_col, low_col: Column names.
        fast, slow: SMA windows with 1 <= fast < slow.

    Returns:
        DataFrame with added ``ao`` and ``ao_delta``; null during warmup.

    Example:
        >>> df = pl.DataFrame({"high": [2.0] * 4, "low": [1.0] * 4})
        >>> awesome_oscillator(df, fast=1, slow=2)["ao"].to_list()
        [None, 0.0, 0.0, 0.0]
    """
    if not 1 <= fast < slow:
        raise ValueError(f"need 1 <= fast < slow, got {fast}, {slow}")

    mid = (pl.col(high_col).cast(pl.Float64) + pl.col(low_col).cast(pl.Float64)) / 2
    out = df.with_columns((mid.rolling_mean(fast) - mid.rolling_mean(slow)).alias("ao"))
    return out.with_columns(pl.col("ao").diff().alias("ao_delta"))


def _wma(expr: pl.Expr, window: int) -> pl.Expr:
    """Linearly weighted moving average (newest bar weight ``window``)."""
    # ponytail: sum of shifted terms (O(window) exprs); polars rolling weights panic on nulls
    total = window * (window + 1) / 2
    acc = window * expr
    for k in range(1, window):
        acc = acc + (window - k) * expr.shift(k)  # '+' keeps warmup nulls (sum_horizontal fills 0)
    return acc / total


def hull_ma(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 20,
) -> pl.DataFrame:
    """Hull Moving Average: low-lag trend line ``WMA(2*WMA(n/2) - WMA(n), sqrt(n))``.

    Doubling the half-period WMA and subtracting the full one cancels most of
    the lag, and the final ``sqrt(n)`` WMA smooths the result. ``hma_slope`` is
    the bar-over-bar change; its sign flips mark trend turns.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        period: Base window (>= 2).

    Returns:
        DataFrame with added ``hma`` and ``hma_slope``; null during warmup.

    Example:
        >>> hull_ma(pl.DataFrame({"close": [3.0] * 6}), period=4)["hma"].to_list()
        [None, None, None, None, 3.0, 3.0]
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    c = pl.col(close_col).cast(pl.Float64)
    raw = 2 * _wma(c, period // 2) - _wma(c, period)
    out = df.with_columns(_wma(raw, max(int(period ** 0.5), 1)).alias("hma"))
    return out.with_columns(pl.col("hma").diff().alias("hma_slope"))


def coppock_curve(
    df: pl.DataFrame,
    close_col: str = "close",
    long_roc: int = 14,
    short_roc: int = 11,
    wma_period: int = 10,
) -> pl.DataFrame:
    """Coppock Curve: WMA of the sum of two rates of change (percent).

    ``coppock = WMA(ROC(long_roc) + ROC(short_roc), wma_period)``. Built for
    monthly bars as a long-horizon bottom finder: a turn up from below zero is
    the classic buy signal.

    Args:
        df: DataFrame with a close column, oldest first, prices > 0.
        close_col: Close column name.
        long_roc, short_roc: ROC lookbacks (>= 1).
        wma_period: Smoothing window (>= 1).

    Returns:
        DataFrame with added ``coppock``; null during warmup.

    Example:
        >>> df = pl.DataFrame({"close": [5.0] * 5})
        >>> coppock_curve(df, long_roc=2, short_roc=1, wma_period=2)["coppock"].to_list()
        [None, None, None, 0.0, 0.0]
    """
    if min(long_roc, short_roc, wma_period) < 1:
        raise ValueError("long_roc, short_roc and wma_period must be >= 1")

    c = pl.col(close_col).cast(pl.Float64)
    roc_sum = 100 * (c / c.shift(long_roc) - 1) + 100 * (c / c.shift(short_roc) - 1)
    return df.with_columns(_wma(roc_sum, wma_period).alias("coppock"))


def know_sure_thing(
    df: pl.DataFrame,
    close_col: str = "close",
    roc_periods: tuple = (10, 15, 20, 30),
    sma_periods: tuple = (10, 10, 10, 15),
    signal: int = 9,
) -> pl.DataFrame:
    """Pring's Know Sure Thing: weighted sum of four smoothed rates of change.

    ``kst = sum_i (i + 1) * SMA(ROC(roc_periods[i]), sma_periods[i])`` with
    weights 1..4, so longer cycles count more; ``kst_signal = SMA(kst, signal)``.
    Zero-line and signal-line crosses are the trade cues.

    Args:
        df: DataFrame with a close column, oldest first, prices > 0.
        close_col: Close column name.
        roc_periods, sma_periods: Four lookbacks each (all >= 1).
        signal: Signal SMA window (>= 1).

    Returns:
        DataFrame with added ``kst`` and ``kst_signal``; null during warmup.

    Example:
        >>> df = pl.DataFrame({"close": [5.0] * 4})
        >>> know_sure_thing(df, roc_periods=(1,) * 4, sma_periods=(1,) * 4, signal=1)["kst"].to_list()
        [None, 0.0, 0.0, 0.0]
    """
    if len(roc_periods) != 4 or len(sma_periods) != 4:
        raise ValueError("roc_periods and sma_periods need exactly 4 values")
    if min(*roc_periods, *sma_periods, signal) < 1:
        raise ValueError("all periods must be >= 1")

    c = pl.col(close_col).cast(pl.Float64)
    kst = sum(
        (i + 1) * (100 * (c / c.shift(r) - 1)).rolling_mean(s)
        for i, (r, s) in enumerate(zip(roc_periods, sma_periods))
    )
    out = df.with_columns(kst.alias("kst"))
    return out.with_columns(pl.col("kst").rolling_mean(signal).alias("kst_signal"))


def mass_index(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    ema_period: int = 9,
    sum_period: int = 25,
) -> pl.DataFrame:
    """Dorsey's Mass Index: range-expansion gauge that flags trend reversals.

    ``ratio = EMA(high - low) / EMA(EMA(high - low))`` and ``mass_index`` is
    its ``sum_period`` rolling sum. A "reversal bulge" is the index rising above
    27 then falling back below 26.5. Zero-range bars give ratio 1 (neutral),
    so a flat market sits at exactly ``sum_period``.

    Args:
        df: DataFrame with high/low, oldest first.
        high_col, low_col: Column names.
        ema_period: EMA span (>= 1).
        sum_period: Summation window (>= 1).

    Returns:
        DataFrame with added ``mass_index``; null during warmup.

    Example:
        >>> df = pl.DataFrame({"high": [2.0] * 3, "low": [2.0] * 3})
        >>> mass_index(df, ema_period=2, sum_period=2)["mass_index"].to_list()
        [None, 2.0, 2.0]
    """
    if ema_period < 1 or sum_period < 1:
        raise ValueError("ema_period and sum_period must be >= 1")

    rng = pl.col(high_col).cast(pl.Float64) - pl.col(low_col).cast(pl.Float64)
    e1 = rng.ewm_mean(span=ema_period, adjust=False)
    ratio = _safe_ratio(e1, e1.ewm_mean(span=ema_period, adjust=False), 1.0)
    return df.with_columns(ratio.rolling_sum(sum_period).alias("mass_index"))


def true_strength_index(
    df: pl.DataFrame,
    close_col: str = "close",
    long: int = 25,
    short: int = 13,
    signal: int = 7,
) -> pl.DataFrame:
    """Blau's True Strength Index: double-smoothed momentum in [-100, 100].

    ``tsi = 100 * EMA(EMA(d, long), short) / EMA(EMA(|d|, long), short)`` with
    ``d`` the close-to-close change; ``tsi_signal = EMA(tsi, signal)``. The
    double EMA removes most noise while keeping the sign of persistent drift.
    A window with no movement is 0 (neutral).

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        long, short, signal: EMA spans (all >= 1).

    Returns:
        DataFrame with added ``tsi`` and ``tsi_signal``; null on the first row.

    Example:
        >>> true_strength_index(pl.DataFrame({"close": [1.0, 2, 3]}), long=2, short=2, signal=2)["tsi"].to_list()
        [None, 100.0, 100.0]
    """
    if min(long, short, signal) < 1:
        raise ValueError("long, short and signal must be >= 1")

    d = pl.col(close_col).cast(pl.Float64).diff()

    def ds(x: pl.Expr) -> pl.Expr:
        return x.ewm_mean(span=long, adjust=False).ewm_mean(span=short, adjust=False)

    out = df.with_columns(_safe_ratio(100 * ds(d), ds(d.abs()), 0.0).alias("tsi"))
    return out.with_columns(pl.col("tsi").ewm_mean(span=signal, adjust=False).alias("tsi_signal"))


def detrended_price_oscillator(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 20,
) -> pl.DataFrame:
    """Detrended Price Oscillator (causal form): strips trend to expose cycles.

    ``dpo = close.shift(period // 2 + 1) - SMA(close, period)``: the price from
    half a window back against the current average. Comparing to a lagged
    price instead of the centered SMA keeps it free of look-ahead. Peaks and
    troughs of ``dpo`` mark the dominant cycle; its zero crosses are
    half-cycles.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        period: SMA window (>= 2).

    Returns:
        DataFrame with added ``dpo``; null during warmup.

    Example:
        >>> detrended_price_oscillator(pl.DataFrame({"close": [2.0] * 4}), period=2)["dpo"].to_list()
        [None, None, 0.0, 0.0]
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    c = pl.col(close_col).cast(pl.Float64)
    return df.with_columns((c.shift(period // 2 + 1) - c.rolling_mean(period)).alias("dpo"))


def force_index(
    df: pl.DataFrame,
    close_col: str = "close",
    volume_col: str = "volume",
    short: int = 2,
    long: int = 13,
) -> pl.DataFrame:
    """Elder's Force Index: price change times volume, EMA-smoothed.

    ``raw = (close - close.shift(1)) * volume``; ``fi_short`` and ``fi_long``
    are its EMAs. ``fi_long`` gauges who controls the trend (bulls > 0, bears
    < 0); ``fi_short`` dipping against the trend marks pullback entries.

    Args:
        df: DataFrame with close/volume, oldest first.
        close_col, volume_col: Column names.
        short, long: EMA spans (>= 1).

    Returns:
        DataFrame with added ``fi_short`` and ``fi_long``; null on the first row.

    Example:
        >>> df = pl.DataFrame({"close": [1.0, 2, 3], "volume": [10.0, 10, 10]})
        >>> force_index(df, short=1, long=1)["fi_long"].to_list()
        [None, 10.0, 10.0]
    """
    if short < 1 or long < 1:
        raise ValueError("short and long must be >= 1")

    raw = pl.col(close_col).cast(pl.Float64).diff() * pl.col(volume_col).cast(pl.Float64)
    return df.with_columns(
        raw.ewm_mean(span=short, adjust=False).alias("fi_short"),
        raw.ewm_mean(span=long, adjust=False).alias("fi_long"),
    )


def ease_of_movement(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    volume_col: str = "volume",
    period: int = 14,
    scale: float = 1e6,
) -> pl.DataFrame:
    """Arms' Ease of Movement: how far price moves per unit of volume.

    ``emv = scale * (mid - mid.shift(1)) * (high - low) / volume`` with
    ``mid = (high + low) / 2``; ``emv_sma`` is its ``period`` SMA. Large
    positive values mean price rises easily on light volume; near zero means
    heavy volume is needed to move it. Zero-volume bars give 0, not inf.

    Args:
        df: DataFrame with high/low/volume, oldest first.
        high_col, low_col, volume_col: Column names.
        period: SMA window (>= 1).
        scale: Volume scaling constant (> 0); only affects magnitude.

    Returns:
        DataFrame with added ``emv`` and ``emv_sma``; null during warmup.

    Example:
        >>> df = pl.DataFrame({"high": [2.0, 3, 4], "low": [1.0, 2, 3], "volume": [1e6] * 3})
        >>> ease_of_movement(df, period=1)["emv"].to_list()
        [None, 1.0, 1.0]
    """
    if period < 1 or scale <= 0:
        raise ValueError("need period >= 1 and scale > 0")

    h, lo = pl.col(high_col).cast(pl.Float64), pl.col(low_col).cast(pl.Float64)
    mid = (h + lo) / 2
    num = scale * mid.diff() * (h - lo)
    # _safe_ratio's fallback would mask the first-row null on zero volume
    emv = pl.when(num.is_null()).then(None).otherwise(
        _safe_ratio(num, pl.col(volume_col).cast(pl.Float64), 0.0))
    out = df.with_columns(emv.alias("emv"))
    return out.with_columns(pl.col("emv").rolling_mean(period).alias("emv_sma"))


def schaff_trend_cycle(
    df: pl.DataFrame,
    close_col: str = "close",
    fast: int = 23,
    slow: int = 50,
    cycle: int = 10,
) -> pl.DataFrame:
    """Schaff Trend Cycle: MACD run through two smoothed stochastics, in [0, 100].

    ``macd = EMA(fast) - EMA(slow)``; a ``cycle``-bar stochastic of ``macd`` is
    smoothed with an alpha-0.5 EMA, and the same stochastic+smoothing is
    applied once more. Faster than MACD at turns; 25/75 are the usual
    oversold/overbought lines. A flat stochastic window reads 50.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        fast, slow: MACD EMA spans with 1 <= fast < slow.
        cycle: Stochastic lookback (>= 2).

    Returns:
        DataFrame with added ``stc``; null during warmup.

    Example:
        >>> schaff_trend_cycle(pl.DataFrame({"close": [3.0] * 5}), fast=1, slow=2, cycle=2)["stc"].to_list()
        [None, None, 50.0, 50.0, 50.0]
    """
    if not 1 <= fast < slow or cycle < 2:
        raise ValueError("need 1 <= fast < slow and cycle >= 2")

    def stoch_smooth(x: pl.Expr) -> pl.Expr:
        lo, hi = x.rolling_min(cycle), x.rolling_max(cycle)
        return _safe_ratio(100 * (x - lo), hi - lo, 50.0).ewm_mean(alpha=0.5, adjust=False)

    c = pl.col(close_col).cast(pl.Float64)
    macd_line = c.ewm_mean(span=fast, adjust=False) - c.ewm_mean(span=slow, adjust=False)
    return df.with_columns(stoch_smooth(stoch_smooth(macd_line)).alias("stc"))


def chaikin_oscillator(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
    fast: int = 3,
    slow: int = 10,
) -> pl.DataFrame:
    """Chaikin Oscillator: MACD of the Accumulation/Distribution line.

    ``adl = cumsum(mfm * volume)`` with the CMF money-flow multiplier (0 on
    zero-range bars); ``chaikin_osc = EMA(adl, fast) - EMA(adl, slow)``.
    Positive and rising means accumulation is accelerating.

    Args:
        df: OHLCV DataFrame, oldest first.
        high_col, low_col, close_col, volume_col: Column names.
        fast, slow: EMA spans with 1 <= fast < slow.

    Returns:
        DataFrame with added ``adl`` and ``chaikin_osc``.

    Example:
        >>> df = pl.DataFrame({"high": [2.0] * 3, "low": [1.0] * 3,
        ...                    "close": [2.0] * 3, "volume": [10.0] * 3})
        >>> chaikin_oscillator(df, fast=1, slow=2)["adl"].to_list()
        [10.0, 20.0, 30.0]
    """
    if not 1 <= fast < slow:
        raise ValueError(f"need 1 <= fast < slow, got {fast}, {slow}")

    h, lo, c = (pl.col(x).cast(pl.Float64) for x in (high_col, low_col, close_col))
    mfm = pl.when(h > lo).then(((c - lo) - (h - c)) / (h - lo)).otherwise(0.0)
    out = df.with_columns((mfm * pl.col(volume_col).cast(pl.Float64)).cum_sum().alias("adl"))
    adl = pl.col("adl")
    return out.with_columns(
        (adl.ewm_mean(span=fast, adjust=False) - adl.ewm_mean(span=slow, adjust=False)).alias("chaikin_osc"))


def klinger_oscillator(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
    fast: int = 34,
    slow: int = 55,
    signal: int = 13,
) -> pl.DataFrame:
    """Klinger Volume Oscillator: EMA(fast) - EMA(slow) of trend-signed volume.

    The volume force is ``volume * sign(hlc3 - hlc3[-1])`` (0 on the first bar
    and when hlc3 is unchanged); ``kvo`` is the MACD-style gap between its two
    EMAs and ``kvo_signal`` an EMA of ``kvo``.

    Args:
        df: OHLCV DataFrame, oldest first.
        high_col, low_col, close_col, volume_col: Column names.
        fast, slow: EMA spans with 1 <= fast < slow.
        signal: Signal EMA span (>= 1).

    Returns:
        DataFrame with added ``kvo`` and ``kvo_signal``.

    Example:
        >>> df = pl.DataFrame({"high": [2.0, 3.0, 4.0], "low": [1.0, 2.0, 3.0],
        ...                    "close": [1.5, 2.5, 3.5], "volume": [10.0] * 3})
        >>> klinger_oscillator(df, fast=1, slow=2, signal=1)["kvo"].round(2).to_list()
        [0.0, 3.33, 1.11]
    """
    if not 1 <= fast < slow or signal < 1:
        raise ValueError("need 1 <= fast < slow and signal >= 1")

    hlc = sum(pl.col(c).cast(pl.Float64) for c in (high_col, low_col, close_col)) / 3
    vf = (hlc - hlc.shift(1)).sign().fill_null(0.0) * pl.col(volume_col).cast(pl.Float64)
    out = df.with_columns((vf.ewm_mean(span=fast, adjust=False) - vf.ewm_mean(span=slow, adjust=False)).alias("kvo"))
    return out.with_columns(pl.col("kvo").ewm_mean(span=signal, adjust=False).alias("kvo_signal"))


def relative_vigor_index(
    df: pl.DataFrame,
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 10,
) -> pl.DataFrame:
    """Relative Vigor Index: closes tend to finish near highs in uptrends.

    ``rvgi = SMA(w(close - open), period) / SMA(w(high - low), period)`` where
    ``w`` is the 1-2-2-1 weighted average over the last four bars (0 when the
    range sum is zero); ``rvgi_signal`` applies the same 1-2-2-1 weighting to
    ``rvgi``.

    Args:
        df: OHLC DataFrame, oldest first.
        open_col, high_col, low_col, close_col: Column names.
        period: SMA window (>= 1).

    Returns:
        DataFrame with added ``rvgi`` and ``rvgi_signal``; null during warmup.

    Example:
        >>> df = pl.DataFrame({"open": [1.0] * 10, "high": [3.0] * 10,
        ...                    "low": [1.0] * 10, "close": [2.0] * 10})
        >>> r = relative_vigor_index(df, period=2)
        >>> [r["rvgi"][-1], r["rvgi_signal"][-1]]
        [0.5, 0.5]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    def w(x: pl.Expr) -> pl.Expr:
        return (x + 2 * x.shift(1) + 2 * x.shift(2) + x.shift(3)) / 6

    o, h, lo, c = (pl.col(x).cast(pl.Float64) for x in (open_col, high_col, low_col, close_col))
    num, den = w(c - o).rolling_mean(period), w(h - lo).rolling_mean(period)
    out = df.with_columns(_safe_ratio(num, den, 0.0).alias("rvgi"))
    return out.with_columns(w(pl.col("rvgi")).alias("rvgi_signal"))


def price_volume_trend(
    df: pl.DataFrame,
    close_col: str = "close",
    volume_col: str = "volume",
) -> pl.DataFrame:
    """Price Volume Trend: cumulative volume weighted by the percent price change.

    ``pvt = cumsum(volume * (close / close[-1] - 1))`` with 0 on the first bar.
    Unlike OBV, a 0.1% move adds only 0.1% of the bar's volume.

    Args:
        df: DataFrame with close and volume columns, oldest first.
        close_col, volume_col: Column names.

    Returns:
        DataFrame with added ``pvt``.

    Example:
        >>> df = pl.DataFrame({"close": [1.0, 2.0, 4.0], "volume": [10.0] * 3})
        >>> price_volume_trend(df)["pvt"].to_list()
        [0.0, 10.0, 20.0]
    """
    c = pl.col(close_col).cast(pl.Float64)
    step = (pl.col(volume_col).cast(pl.Float64) * (c / c.shift(1) - 1)).fill_null(0.0)
    return df.with_columns(step.cum_sum().alias("pvt"))


def volume_indices(
    df: pl.DataFrame,
    close_col: str = "close",
    volume_col: str = "volume",
    signal: int = 255,
) -> pl.DataFrame:
    """Negative and Positive Volume Index, both starting at 1000.

    NVI compounds the price return only on bars where volume fell versus the
    prior bar (the "smart money" quiet days); PVI only where volume rose (the
    crowd). Each is paired with an EMA of span ``signal`` (255 is the classic
    one-year line).

    Args:
        df: DataFrame with close and volume columns, oldest first.
        close_col, volume_col: Column names.
        signal: EMA span (>= 1).

    Returns:
        DataFrame with added ``nvi``, ``pvi``, ``nvi_signal`` and ``pvi_signal``.

    Example:
        >>> df = pl.DataFrame({"close": [100.0, 110.0, 121.0], "volume": [5.0, 3.0, 4.0]})
        >>> out = volume_indices(df, signal=2)
        >>> out["nvi"].round(2).to_list(), out["pvi"].round(2).to_list()
        ([1000.0, 1100.0, 1100.0], [1000.0, 1000.0, 1100.0])
    """
    if signal < 1:
        raise ValueError(f"signal must be >= 1, got {signal}")

    c, v = pl.col(close_col).cast(pl.Float64), pl.col(volume_col).cast(pl.Float64)
    growth = c / c.shift(1)
    nvi = 1000 * pl.when(v < v.shift(1)).then(growth).otherwise(1.0).cum_prod()
    pvi = 1000 * pl.when(v > v.shift(1)).then(growth).otherwise(1.0).cum_prod()
    out = df.with_columns(nvi.alias("nvi"), pvi.alias("pvi"))
    return out.with_columns(
        pl.col("nvi").ewm_mean(span=signal, adjust=False).alias("nvi_signal"),
        pl.col("pvi").ewm_mean(span=signal, adjust=False).alias("pvi_signal"))


def qstick(
    df: pl.DataFrame,
    open_col: str = "open",
    close_col: str = "close",
    period: int = 8,
) -> pl.DataFrame:
    """Qstick: simple moving average of the candle body ``close - open``.

    Positive means closes have been finishing above opens (buying pressure),
    negative the reverse; the zero line separates the two regimes.

    Args:
        df: DataFrame with open and close columns, oldest first.
        open_col, close_col: Column names.
        period: SMA window (>= 1).

    Returns:
        DataFrame with added ``qstick``; null during warmup.

    Example:
        >>> df = pl.DataFrame({"open": [1.0] * 3, "close": [2.0] * 3})
        >>> qstick(df, period=2)["qstick"].to_list()
        [None, 1.0, 1.0]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    body = pl.col(close_col).cast(pl.Float64) - pl.col(open_col).cast(pl.Float64)
    return df.with_columns(body.rolling_mean(period).alias("qstick"))


def balance_of_power(
    df: pl.DataFrame,
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 14,
) -> pl.DataFrame:
    """Balance of Power: who closes the bar, bulls or bears, in [-1, 1].

    ``raw = (close - open) / (high - low)`` (0 on zero-range bars) and
    ``bop = SMA(raw, period)``. Positive means buyers are pushing closes away
    from opens.

    Args:
        df: OHLC DataFrame, oldest first.
        open_col, high_col, low_col, close_col: Column names.
        period: SMA window (>= 1).

    Returns:
        DataFrame with added ``bop_raw`` and ``bop``; ``bop`` null during warmup.

    Example:
        >>> df = pl.DataFrame({"open": [1.0] * 3, "high": [3.0] * 3,
        ...                    "low": [1.0] * 3, "close": [2.0] * 3})
        >>> balance_of_power(df, period=2)["bop"].to_list()
        [None, 0.5, 0.5]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    o, h, lo, c = (pl.col(x).cast(pl.Float64) for x in (open_col, high_col, low_col, close_col))
    out = df.with_columns(_safe_ratio(c - o, h - lo, 0.0).alias("bop_raw"))
    return out.with_columns(pl.col("bop_raw").rolling_mean(period).alias("bop"))


def vertical_horizontal_filter(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 28,
) -> pl.DataFrame:
    """Vertical Horizontal Filter: trending vs congested market.

    ``vhf = (max(close) - min(close)) / sum(|close - close[-1]|)`` over the
    last ``period`` bar-to-bar changes (``period + 1`` closes). Near 1 means price moved in a straight line (trend);
    small values mean lots of back-and-forth for little net range (chop).
    Zero total movement yields 0.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Column name.
        period: Lookback window (>= 2).

    Returns:
        DataFrame with added ``vhf``; null during warmup.

    Example:
        >>> df = pl.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]})
        >>> vertical_horizontal_filter(df, period=3)["vhf"].to_list()
        [None, None, None, 1.0]
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    c = pl.col(close_col).cast(pl.Float64)
    span = c.rolling_max(period + 1) - c.rolling_min(period + 1)
    travel = c.diff().abs().rolling_sum(period)
    return df.with_columns(_safe_ratio(span, travel, 0.0).alias("vhf"))


def random_walk_index(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 14,
) -> pl.DataFrame:
    """Random Walk Index: is the move bigger than a random walk would make?

    For each lookback ``k`` in ``2..period``:
    ``up_k = (high - low[-k]) / (ATR_k * sqrt(k))`` and
    ``down_k = (high[-k] - low) / (ATR_k * sqrt(k))`` where ``ATR_k`` is the
    k-bar mean true range. ``rwi_high``/``rwi_low`` take the max over ``k``.
    Values above 1 mean the move beats a random walk of the same volatility.

    Args:
        df: OHLC DataFrame, oldest first.
        high_col, low_col, close_col: Column names.
        period: Longest lookback (>= 2).

    Returns:
        DataFrame with added ``rwi_high`` and ``rwi_low``; null until ``period``
        bars of history exist.
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    h, lo, c = (pl.col(x).cast(pl.Float64) for x in (high_col, low_col, close_col))
    tr = pl.max_horizontal(h - lo, (h - c.shift(1)).abs(), (lo - c.shift(1)).abs())
    ups, downs = [], []
    for k in range(2, period + 1):
        denom = tr.rolling_mean(k) * (k ** 0.5)
        ups.append(_safe_ratio(h - lo.shift(k), denom, 0.0))
        downs.append(_safe_ratio(h.shift(k) - lo, denom, 0.0))
    # ponytail: max_horizontal skips nulls, so mask until the longest lookback is ready
    ready = lo.shift(period).is_not_null()
    return df.with_columns(
        pl.when(ready).then(pl.max_horizontal(ups)).alias("rwi_high"),
        pl.when(ready).then(pl.max_horizontal(downs)).alias("rwi_low"),
    )


def stochastic_momentum_index(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 10,
    smooth1: int = 3,
    smooth2: int = 3,
    signal: int = 10,
) -> pl.DataFrame:
    """Stochastic Momentum Index (Blau): close relative to the range midpoint.

    ``d = close - (HH + LL) / 2`` and ``r = HH - LL`` over ``period`` bars;
    ``smi = 100 * EMA(EMA(d)) / (0.5 * EMA(EMA(r)))`` with spans ``smooth1``
    then ``smooth2``. Bounded in [-100, 100]; +/-40 are the usual
    overbought/oversold lines. ``smi_signal`` is an EMA of span ``signal``.
    A zero range yields 0.

    Args:
        df: OHLC DataFrame, oldest first.
        high_col, low_col, close_col: Column names.
        period: High/low lookback (>= 1).
        smooth1, smooth2, signal: EMA spans (>= 1).

    Returns:
        DataFrame with added ``smi`` and ``smi_signal``; null during warmup.
    """
    for name, val in (("period", period), ("smooth1", smooth1),
                      ("smooth2", smooth2), ("signal", signal)):
        if val < 1:
            raise ValueError(f"{name} must be >= 1, got {val}")

    h, lo, c = (pl.col(x).cast(pl.Float64) for x in (high_col, low_col, close_col))
    hh, ll = h.rolling_max(period), lo.rolling_min(period)

    def dbl(e: pl.Expr) -> pl.Expr:
        return e.ewm_mean(span=smooth1, adjust=False).ewm_mean(span=smooth2, adjust=False)

    smi = 100 * _safe_ratio(dbl(c - (hh + ll) / 2), 0.5 * dbl(hh - ll), 0.0)
    out = df.with_columns(smi.alias("smi"))
    return out.with_columns(pl.col("smi").ewm_mean(span=signal, adjust=False).alias("smi_signal"))


def mcginley_dynamic(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 14,
) -> pl.DataFrame:
    """McGinley Dynamic: a moving average that speeds up when price runs away.

    ``md[0] = close[0]`` and
    ``md[t] = md[t-1] + (close - md[t-1]) / (period * (close / md[t-1]) ** 4)``.
    The fourth-power term makes the line chase falling prices faster than
    rising ones, cutting the lag of a plain EMA in selloffs.

    Args:
        df: DataFrame with a positive close column, oldest first.
        close_col: Column name.
        period: Smoothing constant (>= 1).

    Returns:
        DataFrame with added ``mcginley``.

    Example:
        >>> df = pl.DataFrame({"close": [10.0, 10.0, 10.0]})
        >>> mcginley_dynamic(df, period=5)["mcginley"].to_list()
        [10.0, 10.0, 10.0]
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    closes = df[close_col].cast(pl.Float64).to_list()
    md, out = None, []
    for c in closes:  # ponytail: recursive, plain loop; numba if it ever shows up in a profile
        if c is None or md is None or md <= 0:
            md = c
        else:
            md = md + (c - md) / (period * (c / md) ** 4)
        out.append(md)
    return df.with_columns(pl.Series("mcginley", out, dtype=pl.Float64))


def chande_kroll_stop(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 10,
    multiplier: float = 1.0,
    stop_period: int = 9,
) -> pl.DataFrame:
    """Chande Kroll Stop: volatility trailing stops for longs and shorts.

    ``first_high = HH(period) - multiplier * ATR(period)`` and
    ``first_low = LL(period) + multiplier * ATR(period)``; then
    ``ck_stop_short = max(first_high, stop_period)`` and
    ``ck_stop_long = min(first_low, stop_period)``. Close above both lines is
    bullish, below both bearish, between them undecided. ATR is Wilder's.

    Args:
        df: OHLC DataFrame, oldest first.
        high_col, low_col, close_col: Column names.
        period: High/low and ATR window (>= 1).
        multiplier: ATR multiple (>= 0).
        stop_period: Window for the second max/min pass (>= 1).

    Returns:
        DataFrame with added ``ck_stop_long`` and ``ck_stop_short``.
    """
    if period < 1 or stop_period < 1:
        raise ValueError(f"period and stop_period must be >= 1, got {period}, {stop_period}")
    if multiplier < 0:
        raise ValueError(f"multiplier must be >= 0, got {multiplier}")

    a = atr(df.select(high_col, low_col, close_col), high_col=high_col, low_col=low_col,
            close_col=close_col, window=period)["atr"]
    h, lo = pl.col(high_col).cast(pl.Float64), pl.col(low_col).cast(pl.Float64)
    first_high = h.rolling_max(period) - multiplier * a
    first_low = lo.rolling_min(period) + multiplier * a
    return df.with_columns(
        first_low.rolling_min(stop_period).alias("ck_stop_long"),
        first_high.rolling_max(stop_period).alias("ck_stop_short"),
    )


def elder_impulse(
    df: pl.DataFrame,
    close_col: str = "close",
    ema_period: int = 13,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pl.DataFrame:
    """Elder Impulse System: bar colour from trend inertia and momentum.

    ``+1`` (green) when both the EMA and the MACD histogram rose versus the
    prior bar, ``-1`` (red) when both fell, ``0`` (blue) otherwise. Elder's rule:
    no new shorts on green, no new longs on red.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Column name.
        ema_period: Trend EMA span (>= 1).
        fast, slow, signal: MACD spans (fast < slow).

    Returns:
        DataFrame with added ``impulse`` (Int8); null on the first bar.
    """
    if ema_period < 1 or signal < 1 or not 1 <= fast < slow:
        raise ValueError("need ema_period, signal >= 1 and 1 <= fast < slow")

    hist = macd(df.select(close_col), price_col=close_col, fast=fast, slow=slow,
                signal=signal)["macd_histogram"]
    ema = pl.col(close_col).cast(pl.Float64).ewm_mean(span=ema_period, adjust=False)
    up = (ema.diff() > 0) & (hist.diff() > 0)
    down = (ema.diff() < 0) & (hist.diff() < 0)
    impulse = pl.when(up).then(1).when(down).then(-1).otherwise(0)
    return df.with_columns(
        pl.when(ema.diff().is_null()).then(None).otherwise(impulse).cast(pl.Int8).alias("impulse"))


def williams_alligator(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    jaw: int = 13,
    teeth: int = 8,
    lips: int = 5,
    jaw_shift: int = 8,
    teeth_shift: int = 5,
    lips_shift: int = 3,
) -> pl.DataFrame:
    """Williams Alligator: three shifted smoothed MAs of the median price.

    Each line is Wilder's smoothed MA (alpha ``1/n``) of ``(high + low) / 2``,
    delayed by its shift so the value at bar ``t`` is the one Williams plots
    there (computed from data up to ``t - shift``, i.e. causal). Lines fanned
    out lips > teeth > jaw = the alligator eating an uptrend, reversed = a
    downtrend, tangled = sleeping (no trend).

    Args:
        df: DataFrame with high and low columns, oldest first.
        high_col, low_col: Column names.
        jaw, teeth, lips: Smoothing periods (>= 1).
        jaw_shift, teeth_shift, lips_shift: Forward shifts (>= 0).

    Returns:
        DataFrame with added ``gator_jaw``, ``gator_teeth`` and ``gator_lips``.
    """
    if min(jaw, teeth, lips) < 1 or min(jaw_shift, teeth_shift, lips_shift) < 0:
        raise ValueError("periods must be >= 1 and shifts >= 0")

    median = (pl.col(high_col).cast(pl.Float64) + pl.col(low_col).cast(pl.Float64)) / 2
    return df.with_columns(
        median.ewm_mean(alpha=1.0 / n, adjust=False).shift(s).alias(name)
        for name, n, s in (("gator_jaw", jaw, jaw_shift), ("gator_teeth", teeth, teeth_shift),
                           ("gator_lips", lips, lips_shift))
    )


def williams_fractals(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    span: int = 2,
) -> pl.DataFrame:
    """Williams Fractals: local swing highs and lows.

    Bar ``i`` is an up fractal when its high is strictly above the highs of the
    ``span`` bars on each side; a down fractal mirrors that on lows. A fractal
    needs ``span`` later bars, so it is only *confirmed* ``span`` bars after it
    forms: never trade on a flag less than ``span`` bars old (the last ``span``
    rows are always False).

    Args:
        df: DataFrame with high and low columns, oldest first.
        high_col, low_col: Column names.
        span: Bars required on each side (>= 1).

    Returns:
        DataFrame with added boolean ``fractal_up`` and ``fractal_down``.

    Example:
        >>> df = pl.DataFrame({"high": [1.0, 2.0, 5.0, 2.0, 1.0],
        ...                    "low": [1.0, 0.5, 2.0, 0.5, 1.0]})
        >>> williams_fractals(df)["fractal_up"].to_list()
        [False, False, True, False, False]
    """
    if span < 1:
        raise ValueError(f"span must be >= 1, got {span}")

    h, lo = pl.col(high_col).cast(pl.Float64), pl.col(low_col).cast(pl.Float64)
    offsets = [k for k in range(-span, span + 1) if k]
    up = pl.all_horizontal([h > h.shift(k) for k in offsets])
    down = pl.all_horizontal([lo < lo.shift(k) for k in offsets])
    return df.with_columns(up.fill_null(False).alias("fractal_up"),
                           down.fill_null(False).alias("fractal_down"))


def linear_regression_channel(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 50,
) -> pl.DataFrame:
    """Rolling least-squares fit of price on time.

    For each bar, fits ``close ~ a + b * t`` over the trailing ``period`` bars
    (causal) and reports the slope per bar, the fit's R^2 (trend cleanliness),
    the fitted value at the current bar and the residual standard deviation,
    which gives the usual +/- k-sigma regression channel.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Column name.
        period: Fit window (>= 3).

    Returns:
        DataFrame with added ``lr_slope``, ``lr_r2``, ``lr_fit`` and
        ``lr_resid_std`` (null for the first ``period - 1`` rows; R^2 is null
        on a perfectly flat window).

    Example:
        >>> df = pl.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]})
        >>> linear_regression_channel(df, period=3)["lr_slope"].to_list()
        [None, None, 1.0, 1.0]
    """
    if period < 3:
        raise ValueError(f"period must be >= 3, got {period}")

    y = df[close_col].cast(pl.Float64).to_numpy()
    nulls = [None] * min(period - 1, len(y))
    if len(y) < period:
        return df.with_columns(pl.Series(name, nulls, dtype=pl.Float64)
                               for name in ("lr_slope", "lr_r2", "lr_fit", "lr_resid_std"))

    w = np.lib.stride_tricks.sliding_window_view(y, period)
    xc = np.arange(period) - (period - 1) / 2  # centred time keeps the fit well conditioned
    mean = w.mean(axis=1)
    slope = (w @ xc) / (xc @ xc)
    resid = w - (mean[:, None] + slope[:, None] * xc)
    ss_res = (resid ** 2).sum(axis=1)
    ss_tot = ((w - mean[:, None]) ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(ss_tot > 0, 1 - ss_res / ss_tot, np.nan)
    cols = {
        "lr_slope": slope,
        "lr_r2": r2,
        "lr_fit": mean + slope * xc[-1],
        "lr_resid_std": np.sqrt(ss_res / (period - 2)),
    }
    return df.with_columns(
        pl.Series(name, np.concatenate([np.full(period - 1, np.nan), v]), nan_to_null=True)
        for name, v in cols.items())


def center_of_gravity(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 10,
) -> pl.DataFrame:
    """Ehlers Center of Gravity oscillator.

    ``cg = (period + 1) / 2 - sum_{i=0}^{period-1} (i + 1) * P[t-i] / sum P[t-i]``,
    i.e. how far the price-weighted "mass" of the window sits toward the recent
    end, centred on zero. Rising prices pull the mass forward (cg > 0). The
    signal line is cg lagged one bar; crosses mark turning points with very
    little lag.

    Args:
        df: DataFrame with a positive close column, oldest first.
        close_col: Column name.
        period: Window length (>= 2).

    Returns:
        DataFrame with added ``cog`` and ``cog_signal``.
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    p = pl.col(close_col).cast(pl.Float64)
    num = pl.sum_horizontal([(i + 1) * p.shift(i) for i in range(period)])
    den = p.rolling_sum(period)
    # sum_horizontal ignores nulls, so gate on the window being full
    cog = pl.when(den.is_null()).then(None).otherwise((period + 1) / 2 - num / den)
    return df.with_columns(cog.alias("cog")).with_columns(pl.col("cog").shift(1).alias("cog_signal"))


def relative_volatility_index(
    df: pl.DataFrame,
    close_col: str = "close",
    std_period: int = 10,
    period: int = 14,
) -> pl.DataFrame:
    """Dorsey Relative Volatility Index (RVI).

    RSI's structure applied to volatility instead of price change: the rolling
    standard deviation of close is credited to "up" on bars that close higher
    and to "down" on bars that close lower, each Wilder-smoothed over
    ``period``. ``rvi = 100 * up / (up + down)``; above 50 means volatility is
    concentrated on up days (a confirmation filter for long signals).

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Column name.
        std_period: Standard-deviation window (>= 2).
        period: Wilder smoothing period (>= 1).

    Returns:
        DataFrame with added ``rvi`` (null until the first full std window;
        50 when both sides are zero).
    """
    if std_period < 2 or period < 1:
        raise ValueError("std_period must be >= 2 and period >= 1")

    c = pl.col(close_col).cast(pl.Float64)
    sd = c.rolling_std(std_period)
    chg = c.diff()
    alpha = 1.0 / period
    up = pl.when(chg > 0).then(sd).otherwise(0.0).ewm_mean(alpha=alpha, adjust=False, ignore_nulls=True)
    down = pl.when(chg < 0).then(sd).otherwise(0.0).ewm_mean(alpha=alpha, adjust=False, ignore_nulls=True)
    total = up + down
    rvi = pl.when(sd.is_null()).then(None).when(total > 0).then(100 * up / total).otherwise(50.0)
    return df.with_columns(rvi.alias("rvi"))


def chaikin_volatility(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    ema_period: int = 10,
    roc_period: int = 10,
) -> pl.DataFrame:
    """Chaikin Volatility: rate of change of the smoothed high-low range.

    ``hl_ema = EMA(high - low, ema_period)`` and
    ``chaikin_vol = 100 * (hl_ema / hl_ema.shift(roc_period) - 1)``. A sharp
    rise means ranges are expanding quickly (often near panicky bottoms or
    breakouts); a fall means ranges are contracting.

    Args:
        df: DataFrame with high and low columns, oldest first.
        high_col, low_col: Column names.
        ema_period: Range EMA span (>= 1).
        roc_period: Rate-of-change lookback (>= 1).

    Returns:
        DataFrame with added ``hl_ema`` and ``chaikin_vol`` (null when the
        lagged range is zero).
    """
    if ema_period < 1 or roc_period < 1:
        raise ValueError("ema_period and roc_period must be >= 1")

    rng = pl.col(high_col).cast(pl.Float64) - pl.col(low_col).cast(pl.Float64)
    ema = rng.ewm_mean(span=ema_period, adjust=False)
    prev = ema.shift(roc_period)
    return df.with_columns(
        ema.alias("hl_ema"),
        pl.when(prev > 0).then(100 * (ema / prev - 1)).otherwise(None).alias("chaikin_vol"),
    )


def pretty_good_oscillator(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 14,
) -> pl.DataFrame:
    """Pretty Good Oscillator (Mark Johnson).

    ``pgo = (close - SMA(close, period)) / EMA(true_range, period)``: distance
    from the moving average in units of average true range. Johnson's rule:
    above +3 starts a long-term long, below -3 a short; the trade is exited
    when PGO returns to zero.

    Args:
        df: DataFrame with high/low/close columns, oldest first.
        high_col, low_col, close_col: Column names.
        period: SMA and ATR period (>= 1).

    Returns:
        DataFrame with added ``pgo`` (null until the SMA is defined, or when
        the average true range is zero).
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    h, lo, c = (pl.col(x).cast(pl.Float64) for x in (high_col, low_col, close_col))
    prev = c.shift(1)
    tr = pl.max_horizontal(h - lo, (h - prev).abs(), (lo - prev).abs())
    atr_ema = tr.ewm_mean(span=period, adjust=False)
    sma = c.rolling_mean(period)
    return df.with_columns(pl.when(atr_ema > 0).then((c - sma) / atr_ema).otherwise(None).alias("pgo"))


def gopalakrishnan_range_index(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    period: int = 5,
) -> pl.DataFrame:
    """Gopalakrishnan Range Index (GAPO).

    ``gapo = log(HH - LL) / log(period)`` over the trailing ``period`` bars.
    Higher values mean a wider, more erratic range for the period; it is scale
    dependent, so compare a series with its own history rather than across
    instruments.

    Args:
        df: DataFrame with high and low columns, oldest first.
        high_col, low_col: Column names.
        period: Lookback (>= 2).

    Returns:
        DataFrame with added ``gapo`` (null when the range is zero).
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    rng = (pl.col(high_col).cast(pl.Float64).rolling_max(period)
           - pl.col(low_col).cast(pl.Float64).rolling_min(period))
    return df.with_columns(
        pl.when(rng > 0).then(rng.log() / np.log(period)).otherwise(None).alias("gapo"))


def zero_lag_ema(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 20,
) -> pl.DataFrame:
    """Zero-Lag EMA (Ehlers/Way).

    ``zlema = EMA(close + (close - close[lag]), period)`` with
    ``lag = (period - 1) // 2``: the de-lagged input cancels most of the EMA's
    trailing lag, so turns show up sooner at the cost of some overshoot.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        period: EMA span (>= 1).

    Returns:
        DataFrame with added ``zlema`` (null for the first ``lag`` rows).
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    c = pl.col(close_col).cast(pl.Float64)
    lag = (period - 1) // 2
    return df.with_columns((2 * c - c.shift(lag)).ewm_mean(span=period, adjust=False).alias("zlema"))


def triple_ema(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 20,
) -> pl.DataFrame:
    """Double and triple exponential moving averages (Mulloy).

    ``dema = 2*e1 - e2`` and ``tema = 3*e1 - 3*e2 + e3`` where ``e1`` is the
    EMA of close, ``e2`` the EMA of ``e1`` and ``e3`` the EMA of ``e2``. Both
    track a linear trend with zero steady-state lag.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        period: EMA span (>= 1).

    Returns:
        DataFrame with added ``ema``, ``dema`` and ``tema``.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    e1 = pl.col(close_col).cast(pl.Float64).ewm_mean(span=period, adjust=False)
    e2 = e1.ewm_mean(span=period, adjust=False)
    e3 = e2.ewm_mean(span=period, adjust=False)
    return df.with_columns(e1.alias("ema"), (2 * e1 - e2).alias("dema"), (3 * e1 - 3 * e2 + e3).alias("tema"))


def williams_ad(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
) -> pl.DataFrame:
    """Williams Accumulation/Distribution (WAD).

    With true range high ``TRH = max(high, prev_close)`` and true range low
    ``TRL = min(low, prev_close)``: an up close adds ``close - TRL``, a down
    close adds ``close - TRH`` (negative) and an unchanged close adds 0.
    ``wad`` is the running sum. Williams traded divergences between WAD and
    price rather than its level.

    Args:
        df: DataFrame with high/low/close columns, oldest first.
        high_col, low_col, close_col: Column names.

    Returns:
        DataFrame with added ``wad_delta`` and ``wad`` (first row 0).
    """
    h, lo, c = (pl.col(x).cast(pl.Float64) for x in (high_col, low_col, close_col))
    prev = c.shift(1)
    delta = (pl.when(c > prev).then(c - pl.min_horizontal(lo, prev))
             .when(c < prev).then(c - pl.max_horizontal(h, prev))
             .otherwise(0.0))
    return df.with_columns(delta.alias("wad_delta"), delta.cum_sum().alias("wad"))


def elder_safezone(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    lookback: int = 10,
    mult: float = 2.0,
    hold: int = 3,
) -> pl.DataFrame:
    """Elder SafeZone stops.

    Downside penetration is how far a low undercuts the previous low (0 when
    it does not). The long stop is ``low - mult * mean(nonzero penetrations
    over lookback)``, shifted one bar so it is known before the bar trades,
    then held at its highest value of the last ``hold`` bars so it never drops
    straight back. The short stop mirrors this with upside penetrations of the
    previous high.

    Args:
        df: DataFrame with high and low columns, oldest first.
        high_col, low_col: Column names.
        lookback: Penetration averaging window (>= 1).
        mult: Penetration multiple (> 0).
        hold: Ratchet window in bars (>= 1; 1 disables the ratchet).

    Returns:
        DataFrame with added ``safezone_long`` and ``safezone_short`` (null
        until defined, or when the window had no penetration at all).
    """
    if lookback < 1 or hold < 1 or mult <= 0:
        raise ValueError(f"need lookback >= 1, hold >= 1, mult > 0; got {lookback}, {hold}, {mult}")

    h, lo = pl.col(high_col).cast(pl.Float64), pl.col(low_col).cast(pl.Float64)

    def avg_pen(pen):
        cnt = (pen > 0).cast(pl.Float64).rolling_sum(lookback)
        return pl.when(cnt > 0).then(pen.rolling_sum(lookback) / cnt).otherwise(None)

    down = (lo.shift(1) - lo).clip(lower_bound=0)
    up = (h - h.shift(1)).clip(lower_bound=0)
    long_stop = (lo - mult * avg_pen(down)).shift(1).rolling_max(hold)
    short_stop = (h + mult * avg_pen(up)).shift(1).rolling_min(hold)
    return df.with_columns(long_stop.alias("safezone_long"), short_stop.alias("safezone_short"))


def vidya(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 20,
    cmo_period: int = 9,
) -> pl.DataFrame:
    """Chande's Variable Index Dynamic Average (VIDYA).

    An EMA whose smoothing constant is scaled by trend strength:
    ``vidya = vidya_prev + alpha * k * (close - vidya_prev)`` with
    ``alpha = 2 / (period + 1)`` and ``k = |CMO(cmo_period)| / 100``. Strong
    one-way moves let it track price; choppy markets freeze it.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        period: Base EMA period (>= 1).
        cmo_period: Chande Momentum window (>= 1).

    Returns:
        DataFrame with added ``vidya`` (seeded with the close on the first bar
        with a defined CMO; null before that).
    """
    if period < 1 or cmo_period < 1:
        raise ValueError(f"period and cmo_period must be >= 1, got {period}, {cmo_period}")

    k = chande_momentum(df, close_col=close_col, period=cmo_period)["cmo"].abs().to_numpy() / 100
    closes = df[close_col].cast(pl.Float64).to_numpy()
    alpha = 2 / (period + 1)
    out = np.full(len(closes), np.nan)
    if len(closes) > cmo_period:
        out[cmo_period] = closes[cmo_period]
        for i in range(cmo_period + 1, len(closes)):
            out[i] = out[i - 1] + alpha * k[i] * (closes[i] - out[i - 1])
    return df.with_columns(pl.Series("vidya", out).fill_nan(None))


def inverse_fisher_rsi(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 5,
    smooth: int = 9,
) -> pl.DataFrame:
    """Inverse Fisher Transform of RSI (Ehlers).

    ``x = WMA(0.1 * (RSI - 50), smooth)`` then ``ift = tanh(x)``, which pushes
    RSI readings toward -1/+1 so turns become sharp. Ehlers' rule: buy when IFT
    crosses up through -0.5, sell when it crosses down through +0.5.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        period: RSI period (>= 1).
        smooth: WMA smoothing window (>= 1).

    Returns:
        DataFrame with added ``ift_rsi`` in [-1, 1].
    """
    if period < 1 or smooth < 1:
        raise ValueError(f"period and smooth must be >= 1, got {period}, {smooth}")

    r = rsi(df.select(pl.col(close_col)), price_col=close_col, period=period)["rsi"]
    x = pl.DataFrame({"v": 0.1 * (r - 50)}).select(_wma(pl.col("v"), smooth).tanh().alias("v"))["v"]
    return df.with_columns(x.alias("ift_rsi"))


def demarker(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    period: int = 14,
) -> pl.DataFrame:
    """Tom DeMark's DeMarker oscillator, in [0, 1].

    ``demax = max(high - high_prev, 0)``, ``demin = max(low_prev - low, 0)`` and
    ``dem = SMA(demax) / (SMA(demax) + SMA(demin))`` over ``period`` bars. Above
    0.7 is overbought, below 0.3 oversold. A window with no new highs or lows
    is 0.5 (neutral), not NaN.

    Args:
        df: DataFrame with high/low columns, oldest first.
        high_col: High column name.
        low_col: Low column name.
        period: Averaging window (>= 1).

    Returns:
        DataFrame with added ``demarker``; null for the first ``period`` rows.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    up = pl.col(high_col).cast(pl.Float64).diff().clip(lower_bound=0).rolling_mean(period)
    down = (-pl.col(low_col).cast(pl.Float64).diff()).clip(lower_bound=0).rolling_mean(period)
    return df.with_columns(_safe_ratio(up, up + down, 0.5).alias("demarker"))


def laguerre_rsi(
    df: pl.DataFrame,
    close_col: str = "close",
    gamma: float = 0.5,
) -> pl.DataFrame:
    """Ehlers' Laguerre RSI, in [0, 1].

    Runs close through a four-stage Laguerre filter (damping ``gamma``) and
    takes RSI over the three stage-to-stage differences instead of a bar
    window, giving a fast, low-lag oscillator. Ehlers' rule: buy when it
    crosses up through 0.2, sell when it crosses down through 0.8. A filter
    with no spread between stages reads 0.5.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        gamma: Damping factor in [0, 1); higher is smoother and slower.

    Returns:
        DataFrame with added ``laguerre_rsi`` (every stage seeded with the first close).
    """
    if not 0 <= gamma < 1:
        raise ValueError(f"gamma must be in [0, 1), got {gamma}")

    closes = df[close_col].cast(pl.Float64).to_numpy()
    out = np.full(len(closes), np.nan)
    if len(closes):
        l0 = l1 = l2 = l3 = closes[0]
        for i, c in enumerate(closes):
            p0, p1, p2 = l0, l1, l2
            l0 = (1 - gamma) * c + gamma * p0
            l1 = -gamma * l0 + p0 + gamma * p1
            l2 = -gamma * l1 + p1 + gamma * p2
            l3 = -gamma * l2 + p2 + gamma * l3
            diffs = np.array([l0 - l1, l1 - l2, l2 - l3])
            cu, cd = diffs.clip(min=0).sum(), (-diffs).clip(min=0).sum()
            out[i] = cu / (cu + cd) if cu + cd > 0 else 0.5
    return df.with_columns(pl.Series("laguerre_rsi", out))


def alma(
    df: pl.DataFrame,
    close_col: str = "close",
    window: int = 9,
    offset: float = 0.85,
    sigma: float = 6.0,
) -> pl.DataFrame:
    """Arnaud Legoux Moving Average.

    A Gaussian-weighted average whose peak sits ``offset`` of the way through
    the window toward the newest bar (``m = offset * (window - 1)``,
    ``s = window / sigma``, ``w_i = exp(-(i - m)^2 / (2 s^2))``). Offset near 1
    hugs price; near 0 it smooths like an SMA.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        window: Window length (>= 1).
        offset: Gaussian peak position in [0, 1].
        sigma: Gaussian width divisor (> 0); larger is sharper.

    Returns:
        DataFrame with added ``alma``; null for the first ``window - 1`` rows.
    """
    if window < 1 or not 0 <= offset <= 1 or sigma <= 0:
        raise ValueError(f"need window >= 1, offset in [0, 1], sigma > 0; got {window}, {offset}, {sigma}")

    m, s = offset * (window - 1), window / sigma
    w = np.exp(-((np.arange(window) - m) ** 2) / (2 * s * s))
    w /= w.sum()
    closes = df[close_col].cast(pl.Float64).to_numpy()
    out = np.full(len(closes), np.nan)
    if len(closes) >= window:
        out[window - 1:] = np.lib.stride_tricks.sliding_window_view(closes, window) @ w
    return df.with_columns(pl.Series("alma", out).fill_nan(None))


def trend_intensity_index(
    df: pl.DataFrame,
    close_col: str = "close",
    period: int = 60,
) -> pl.DataFrame:
    """M.H. Pee's Trend Intensity Index, in [0, 100].

    ``dev = close - SMA(close, period)``; over the last ``period // 2`` bars
    ``tii = 100 * sum(dev > 0) / (sum(dev > 0) + sum(|dev < 0|))``. Above 80 is
    a strong uptrend, below 20 a strong downtrend. No deviation reads 50.

    Args:
        df: DataFrame with a close column, oldest first.
        close_col: Close column name.
        period: SMA period (>= 2).

    Returns:
        DataFrame with added ``tii``; null until ``period + period // 2 - 1`` rows exist.
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    c = pl.col(close_col).cast(pl.Float64)
    dev = c - c.rolling_mean(period)
    half = period // 2
    pos = dev.clip(lower_bound=0).rolling_sum(half)
    neg = (-dev).clip(lower_bound=0).rolling_sum(half)
    return df.with_columns(_safe_ratio(100 * pos, pos + neg, 50.0).alias("tii"))


def heikin_ashi(
    df: pl.DataFrame,
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
) -> pl.DataFrame:
    """Heikin-Ashi candles.

    ``ha_close = (O + H + L + C) / 4``; ``ha_open`` starts at ``(O + C) / 2``
    and then averages the previous HA open and close; ``ha_high`` /
    ``ha_low`` are the max / min of the bar high / low and the HA open and close.

    Args:
        df: DataFrame with OHLC columns, oldest first.

    Returns:
        DataFrame with added ``ha_open``, ``ha_high``, ``ha_low``, ``ha_close``.
    """
    o, h, l, c = (df[x].cast(pl.Float64).to_numpy() for x in (open_col, high_col, low_col, close_col))
    ha_close = (o + h + l + c) / 4
    ha_open = np.empty_like(ha_close)
    if len(ha_close):
        ha_open[0] = (o[0] + c[0]) / 2
        for i in range(1, len(ha_close)):
            ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2
    return df.with_columns(
        pl.Series("ha_open", ha_open),
        pl.Series("ha_high", np.maximum.reduce([h, ha_open, ha_close])),
        pl.Series("ha_low", np.minimum.reduce([l, ha_open, ha_close])),
        pl.Series("ha_close", ha_close),
    )


def frama(
    df: pl.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 16,
) -> pl.DataFrame:
    """Ehlers' Fractal Adaptive Moving Average.

    Over the last ``period`` bars (even), ``N1``/``N2`` are the high-low range
    of each half divided by ``period / 2`` and ``N3`` the whole range divided by
    ``period``. Fractal dimension ``D = (ln(N1 + N2) - ln N3) / ln 2`` (1 = trend,
    2 = noise) sets ``alpha = exp(-4.6 (D - 1))`` clipped to [0.01, 1] and
    ``frama = alpha * close + (1 - alpha) * frama[-1]``. Flat windows keep the
    previous alpha.

    Args:
        df: DataFrame with high/low/close columns, oldest first.
        period: Lookback (even, >= 2).

    Returns:
        DataFrame with added ``frama``, ``frama_alpha`` and ``frama_dim``; null
        for the first ``period - 1`` rows.
    """
    if period < 2 or period % 2:
        raise ValueError(f"period must be an even integer >= 2, got {period}")

    h, l, c = (df[x].cast(pl.Float64).to_numpy() for x in (high_col, low_col, close_col))
    n, half = len(c), period // 2
    filt, alphas, dims = (np.full(n, np.nan) for _ in range(3))
    alpha, dim = 1.0, 1.0
    for i in range(period - 1, n):
        a, b = slice(i - period + 1, i - half + 1), slice(i - half + 1, i + 1)
        n1 = (h[a].max() - l[a].min()) / half
        n2 = (h[b].max() - l[b].min()) / half
        n3 = (max(h[a].max(), h[b].max()) - min(l[a].min(), l[b].min())) / period
        if n1 + n2 > 0 and n3 > 0:
            dim = (np.log(n1 + n2) - np.log(n3)) / np.log(2)
            alpha = float(np.clip(np.exp(-4.6 * (dim - 1)), 0.01, 1.0))
        prev = filt[i - 1] if i > period - 1 else c[i]
        filt[i], alphas[i], dims[i] = alpha * c[i] + (1 - alpha) * prev, alpha, dim
    return df.with_columns(
        pl.Series("frama", filt).fill_nan(None),
        pl.Series("frama_alpha", alphas).fill_nan(None),
        pl.Series("frama_dim", dims).fill_nan(None),
    )

