#!/usr/bin/env python
"""IMST-Quant CLI: Unified command-line interface for the trading pipeline.

Usage:
    imst --help                     Show all commands
    imst ingest --reddit --market   Ingest data from sources
    imst process --all              Run full data processing pipeline
    imst analyze --sentiment        Run sentiment analysis
    imst backtest --model lstm      Train model and run backtest
"""

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import structlog

from imst_quant.utils.tax_lots import MATCHING_METHODS

logger = structlog.get_logger()


def create_parser() -> argparse.ArgumentParser:
    """Create the main argument parser with all CLI subcommands.

    Returns:
        Configured ArgumentParser with ingest, process, analyze, backtest,
        and status subcommands.
    """
    parser = argparse.ArgumentParser(
        prog="imst",
        description="IMST-Quant: Influence-aware Multi-Source Sentiment Trading",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  imst ingest --reddit --limit 500      Ingest 500 Reddit posts per subreddit
  imst ingest --market --start 2024-01-01
  imst process --all                    Run full Raw -> Bronze -> Silver pipeline
  imst analyze --sentiment              Generate sentiment aggregates
  imst analyze --influence --year 2024 --month 1
  imst backtest --model lstm --epochs 20
        """,
    )
    parser.add_argument(
        "--version", action="version", version="%(prog)s 0.1.0"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose output"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- ingest subcommand ---
    ingest_parser = subparsers.add_parser(
        "ingest", help="Ingest data from Reddit, equity markets, and crypto exchanges"
    )
    ingest_parser.add_argument(
        "--reddit", action="store_true", help="Ingest Reddit posts"
    )
    ingest_parser.add_argument(
        "--market", action="store_true", help="Ingest equity market data (yfinance)"
    )
    ingest_parser.add_argument(
        "--crypto", action="store_true", help="Ingest crypto data (CCXT)"
    )
    ingest_parser.add_argument(
        "--all", action="store_true", help="Ingest from all sources"
    )
    ingest_parser.add_argument(
        "--limit", type=int, default=100, help="Max posts per subreddit (default: 100)"
    )
    ingest_parser.add_argument(
        "--start", help="Start date YYYY-MM-DD (default: 90 days ago)"
    )
    ingest_parser.add_argument(
        "--end", help="End date YYYY-MM-DD (default: today)"
    )

    # --- process subcommand ---
    process_parser = subparsers.add_parser(
        "process", help="Process data through the medallion architecture"
    )
    process_parser.add_argument(
        "--raw-to-bronze", action="store_true", help="Convert raw JSON to bronze Parquet"
    )
    process_parser.add_argument(
        "--bronze-to-silver", action="store_true", help="Convert bronze to silver (entity linking)"
    )
    process_parser.add_argument(
        "--build-features", action="store_true", help="Build gold feature vectors"
    )
    process_parser.add_argument(
        "--all", action="store_true", help="Run all processing steps"
    )
    process_parser.add_argument(
        "--date", help="Process only this date YYYY-MM-DD"
    )

    # --- analyze subcommand ---
    analyze_parser = subparsers.add_parser(
        "analyze", help="Run analysis: sentiment, influence, or credibility"
    )
    analyze_parser.add_argument(
        "--sentiment", action="store_true", help="Run sentiment analysis pipeline"
    )
    analyze_parser.add_argument(
        "--sentiment-model",
        choices=["textblob", "finbert"],
        default="textblob",
        help="Sentiment scorer: textblob (fast baseline) or finbert, a financial "
             "language model downloaded on first use (default: textblob)",
    )
    analyze_parser.add_argument(
        "--influence", action="store_true", help="Train GNN influence model"
    )
    analyze_parser.add_argument(
        "--credibility", action="store_true", help="Run credibility profiling"
    )
    analyze_parser.add_argument(
        "--year", type=int, help="Year for influence analysis"
    )
    analyze_parser.add_argument(
        "--month", type=int, help="Month for influence analysis"
    )
    analyze_parser.add_argument(
        "--date", help="Process only this date YYYY-MM-DD"
    )

    # --- backtest subcommand ---
    backtest_parser = subparsers.add_parser(
        "backtest", help="Train forecasting models and run backtests"
    )
    backtest_parser.add_argument(
        "--model",
        choices=["lstm", "cnn", "transformer", "lightgbm", "ensemble"],
        default="lstm",
        help="Model type (default: lstm). 'ensemble' averages the forecasts saved "
             "by earlier runs of the other models",
    )
    backtest_parser.add_argument(
        "--epochs", type=int, default=20, help="Training epochs (default: 20)"
    )
    backtest_parser.add_argument(
        "--window", type=int, default=5, help="Lookback window (default: 5)"
    )
    backtest_parser.add_argument(
        "--transaction-cost",
        type=float,
        default=0.001,
        help="Transaction cost as decimal (default: 0.001)",
    )
    backtest_parser.add_argument(
        "--train-only", action="store_true", help="Only train, skip backtest"
    )
    backtest_parser.add_argument(
        "--backtest-only", action="store_true",
        help="Backtest the forecasts saved by an earlier run of this model",
    )
    backtest_parser.add_argument(
        "--test-fraction", type=float, default=0.3,
        help="Share of dates held out and backtested out of sample (default: 0.3)",
    )

    # --- status subcommand ---
    status_parser = subparsers.add_parser(
        "status", help="Show pipeline status and data statistics"
    )

    # --- portfolio subcommand ---
    portfolio_parser = subparsers.add_parser(
        "portfolio", help="Analyze portfolio performance and risk metrics"
    )
    portfolio_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    portfolio_parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.0,
        help="Daily risk-free rate for Sharpe/Sortino (default: 0)",
    )
    portfolio_parser.add_argument(
        "--var-confidence",
        type=float,
        default=0.95,
        help="Confidence level for VaR calculation (default: 0.95)",
    )
    portfolio_parser.add_argument(
        "--asset", help="Filter to specific asset (default: all)"
    )
    portfolio_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- correlation subcommand ---
    correlation_parser = subparsers.add_parser(
        "correlation", help="Analyze asset correlations and relationships"
    )
    correlation_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    correlation_parser.add_argument(
        "--asset1", help="First asset for pairwise correlation analysis"
    )
    correlation_parser.add_argument(
        "--asset2", help="Second asset for pairwise correlation analysis"
    )
    correlation_parser.add_argument(
        "--rolling-window",
        type=int,
        default=60,
        help="Window size for rolling correlation (default: 60)",
    )
    correlation_parser.add_argument(
        "--method",
        choices=["pearson", "spearman"],
        default="pearson",
        help="Correlation method (default: pearson)",
    )
    correlation_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- validate subcommand ---
    validate_parser = subparsers.add_parser(
        "validate", help="Validate data quality and integrity"
    )
    validate_parser.add_argument(
        "--data", help="Path to data file to validate", required=True
    )
    validate_parser.add_argument(
        "--type",
        choices=["ohlcv", "returns", "all"],
        default="all",
        help="Type of validation to run (default: all)",
    )
    validate_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- report subcommand ---
    report_parser = subparsers.add_parser(
        "report", help="Generate and export backtest reports"
    )
    report_parser.add_argument(
        "--features", help="Path to features file for backtest"
    )
    report_parser.add_argument(
        "--predictions",
        help="Forecasts to trade, as saved by 'imst backtest' (date, asset_id, prob_up). "
             "Default: report an equal-weight buy and hold",
    )
    report_parser.add_argument(
        "--transaction-cost", type=float, default=0.001,
        help="Cost per unit traded (default: 0.001)",
    )
    report_parser.add_argument(
        "--strategy", default="default", help="Strategy name for report"
    )
    report_parser.add_argument(
        "--output", help="Output path for report (without extension)"
    )
    report_parser.add_argument(
        "--format",
        choices=["json", "csv", "html", "all"],
        default="all",
        help="Export format (default: all)",
    )

    # --- montecarlo subcommand ---
    montecarlo_parser = subparsers.add_parser(
        "montecarlo", help="Run Monte Carlo simulations for risk assessment"
    )
    montecarlo_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    montecarlo_parser.add_argument(
        "--simulations",
        type=int,
        default=10000,
        help="Number of Monte Carlo simulations (default: 10000)",
    )
    montecarlo_parser.add_argument(
        "--horizon",
        type=int,
        default=252,
        help="Simulation horizon in trading days (default: 252)",
    )
    montecarlo_parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level for VaR/ES (default: 0.95)",
    )
    montecarlo_parser.add_argument(
        "--method",
        choices=["historical", "parametric", "gbm"],
        default="historical",
        help="Simulation method (default: historical)",
    )
    montecarlo_parser.add_argument(
        "--seed", type=int, help="Random seed for reproducibility"
    )
    montecarlo_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- benchmark subcommand ---
    benchmark_parser = subparsers.add_parser(
        "benchmark", help="Compare strategy performance against benchmarks"
    )
    benchmark_parser.add_argument(
        "--strategy", help="Path to strategy returns file", required=True
    )
    benchmark_parser.add_argument(
        "--benchmark", help="Path to benchmark returns file or ticker (e.g., SPY)"
    )
    benchmark_parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.0,
        help="Daily risk-free rate for alpha calculation (default: 0)",
    )
    benchmark_parser.add_argument(
        "--rolling-window",
        type=int,
        default=60,
        help="Window for rolling metrics (default: 60)",
    )
    benchmark_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- regime subcommand ---
    regime_parser = subparsers.add_parser(
        "regime", help="Detect market regimes (volatility, trend, combined)"
    )
    regime_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    regime_parser.add_argument(
        "--type",
        choices=["volatility", "trend", "combined"],
        default="combined",
        help="Type of regime detection (default: combined)",
    )
    regime_parser.add_argument(
        "--asset", help="Filter to specific asset (default: all)"
    )
    regime_parser.add_argument(
        "--volatility-window",
        type=int,
        default=20,
        help="Window for volatility calculation (default: 20)",
    )
    regime_parser.add_argument(
        "--trend-window",
        type=int,
        default=50,
        help="Window for trend calculation (default: 50)",
    )
    regime_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- journal subcommand ---
    journal_parser = subparsers.add_parser(
        "journal", help="Trade journal for logging and analyzing trades"
    )
    journal_parser.add_argument(
        "--action",
        choices=["log", "close", "list", "stats", "report", "export"],
        default="list",
        help="Journal action (default: list)",
    )
    journal_parser.add_argument(
        "--symbol", help="Trading symbol for new trade"
    )
    journal_parser.add_argument(
        "--direction",
        choices=["long", "short"],
        help="Trade direction",
    )
    journal_parser.add_argument(
        "--entry-price", type=float, help="Entry price"
    )
    journal_parser.add_argument(
        "--quantity", type=float, help="Position size"
    )
    journal_parser.add_argument(
        "--reason", help="Trade rationale"
    )
    journal_parser.add_argument(
        "--trade-id", help="Trade ID for close action"
    )
    journal_parser.add_argument(
        "--exit-price", type=float, help="Exit price for close action"
    )
    journal_parser.add_argument(
        "--setup", help="Setup type (e.g., breakout, pullback)"
    )
    journal_parser.add_argument(
        "--stop-loss", type=float, help="Stop loss price"
    )
    journal_parser.add_argument(
        "--take-profit", type=float, help="Take profit price"
    )
    journal_parser.add_argument(
        "--output", help="Output path for export"
    )
    journal_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- seasonality subcommand ---
    seasonality_parser = subparsers.add_parser(
        "seasonality", help="Analyze seasonal patterns in returns"
    )
    seasonality_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    seasonality_parser.add_argument(
        "--type",
        choices=["dow", "monthly", "tom", "holiday", "all"],
        default="all",
        help="Type of seasonality analysis (default: all)",
    )
    seasonality_parser.add_argument(
        "--asset", help="Filter to specific asset (default: all)"
    )
    seasonality_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- liquidity subcommand ---
    liquidity_parser = subparsers.add_parser(
        "liquidity", help="Analyze market liquidity and trading costs"
    )
    liquidity_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    liquidity_parser.add_argument(
        "--asset", help="Filter to specific asset (default: all)"
    )
    liquidity_parser.add_argument(
        "--order-size",
        type=float,
        help="Order size for market impact estimation",
    )
    liquidity_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- pairs subcommand ---
    pairs_parser = subparsers.add_parser(
        "pairs", help="Cointegration analysis for pairs trading"
    )
    pairs_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    pairs_parser.add_argument(
        "--asset1", help="First asset for pair analysis"
    )
    pairs_parser.add_argument(
        "--asset2", help="Second asset for pair analysis"
    )
    pairs_parser.add_argument(
        "--scan", action="store_true", help="Scan all pairs for cointegration"
    )
    pairs_parser.add_argument(
        "--significance",
        type=float,
        default=0.05,
        help="Significance level for cointegration test (default: 0.05)",
    )
    pairs_parser.add_argument(
        "--min-half-life",
        type=float,
        default=1.0,
        help="Minimum half-life in periods (default: 1)",
    )
    pairs_parser.add_argument(
        "--max-half-life",
        type=float,
        default=60.0,
        help="Maximum half-life in periods (default: 60)",
    )
    pairs_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- optimize subcommand ---
    optimize_parser = subparsers.add_parser(
        "optimize", help="Portfolio optimization (mean-variance, risk parity, HRP)"
    )
    optimize_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    optimize_parser.add_argument(
        "--method",
        choices=["sharpe", "variance", "risk-parity", "hrp"],
        default="sharpe",
        help="Optimization method (default: sharpe)",
    )
    optimize_parser.add_argument(
        "--target-return",
        type=float,
        help="Target annual return (for target-return optimization)",
    )
    optimize_parser.add_argument(
        "--target-volatility",
        type=float,
        help="Target annual volatility (for target-risk optimization)",
    )
    optimize_parser.add_argument(
        "--allow-short", action="store_true", help="Allow short positions"
    )
    optimize_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- orderflow subcommand ---
    orderflow_parser = subparsers.add_parser(
        "orderflow", help="Order flow analysis (VPIN, volume imbalance, toxicity)"
    )
    orderflow_parser.add_argument(
        "--data", help="Path to tick/trade data file", required=True
    )
    orderflow_parser.add_argument(
        "--window",
        type=int,
        default=50,
        help="Rolling window for calculations (default: 50)",
    )
    orderflow_parser.add_argument(
        "--vpin-bucket-size",
        type=float,
        default=10000.0,
        help="Volume per bucket for VPIN (default: 10000)",
    )
    orderflow_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- factors subcommand ---
    factors_parser = subparsers.add_parser(
        "factors", help="Factor exposure and risk decomposition analysis"
    )
    factors_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    factors_parser.add_argument(
        "--type",
        choices=["exposures", "decomposition", "attribution", "rolling"],
        default="exposures",
        help="Type of factor analysis (default: exposures)",
    )
    factors_parser.add_argument(
        "--asset", help="Filter to specific asset (default: all)"
    )
    factors_parser.add_argument(
        "--window",
        type=int,
        default=60,
        help="Rolling window for rolling analysis (default: 60)",
    )
    factors_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- execution subcommand ---
    execution_parser = subparsers.add_parser(
        "execution", help="Execution quality and slippage analysis"
    )
    execution_parser.add_argument(
        "--trades", help="Path to trade log file (JSON or CSV)"
    )
    execution_parser.add_argument(
        "--estimate", action="store_true", help="Estimate slippage for hypothetical order"
    )
    execution_parser.add_argument(
        "--order-size", type=float, help="Order size for estimation"
    )
    execution_parser.add_argument(
        "--avg-volume", type=float, help="Average daily volume for estimation"
    )
    execution_parser.add_argument(
        "--spread-bps", type=float, default=5.0, help="Spread in basis points (default: 5)"
    )
    execution_parser.add_argument(
        "--volatility", type=float, default=0.02, help="Daily volatility (default: 0.02)"
    )
    execution_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- streaks subcommand ---
    streaks_parser = subparsers.add_parser(
        "streaks", help="Win/loss streak analysis and statistics"
    )
    streaks_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    streaks_parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Return threshold for win classification (default: 0)",
    )
    streaks_parser.add_argument(
        "--asset", help="Filter to specific asset (default: all)"
    )
    streaks_parser.add_argument(
        "--ruin-analysis", action="store_true", help="Include gambler's ruin analysis"
    )
    streaks_parser.add_argument(
        "--bankroll",
        type=float,
        default=100.0,
        help="Bankroll units for ruin analysis (default: 100)",
    )
    streaks_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- volatility subcommand ---
    volatility_parser = subparsers.add_parser(
        "volatility", help="Volatility forecasting and analysis (EWMA, GARCH)"
    )
    volatility_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    volatility_parser.add_argument(
        "--method",
        choices=["ewma", "garch", "historical", "compare"],
        default="ewma",
        help="Volatility estimation method (default: ewma)",
    )
    volatility_parser.add_argument(
        "--span",
        type=int,
        default=20,
        help="EWMA span / Historical window (default: 20)",
    )
    volatility_parser.add_argument(
        "--asset", help="Filter to specific asset (default: all)"
    )
    volatility_parser.add_argument(
        "--forecast", action="store_true", help="Generate volatility forecasts"
    )
    volatility_parser.add_argument(
        "--cone", action="store_true", help="Generate volatility cone analysis"
    )
    volatility_parser.add_argument(
        "--range-estimators",
        action="store_true",
        help="Add OHLC range estimators (Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang); needs open/high/low/close columns",
    )
    volatility_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- distribution subcommand ---
    distribution_parser = subparsers.add_parser(
        "distribution", help="Returns distribution analysis (skewness, kurtosis, normality)"
    )
    distribution_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    distribution_parser.add_argument(
        "--asset", help="Filter to specific asset (default: all)"
    )
    distribution_parser.add_argument(
        "--normality", action="store_true", help="Run comprehensive normality tests"
    )
    distribution_parser.add_argument(
        "--tails", action="store_true", help="Analyze tail risk"
    )
    distribution_parser.add_argument(
        "--rolling-window",
        type=int,
        default=63,
        help="Window for rolling statistics (default: 63)",
    )
    distribution_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- signal subcommand ---
    signal_parser = subparsers.add_parser(
        "signal", help="Signal backtesting and validation"
    )
    signal_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    signal_parser.add_argument(
        "--signal-col", help="Column name containing the signal", required=True
    )
    signal_parser.add_argument(
        "--returns-col", default="returns", help="Column name containing returns (default: returns)"
    )
    signal_parser.add_argument(
        "--transaction-cost",
        type=float,
        default=0.001,
        help="Transaction cost as decimal (default: 0.001)",
    )
    signal_parser.add_argument(
        "--decay", action="store_true", help="Run signal decay analysis"
    )
    signal_parser.add_argument(
        "--max-lag",
        type=int,
        default=20,
        help="Maximum lag for decay analysis (default: 20)",
    )
    signal_parser.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Number of bootstrap simulations (0 to skip)",
    )
    signal_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- health subcommand ---
    health_parser = subparsers.add_parser(
        "health", help="Check data pipeline health status"
    )
    health_parser.add_argument(
        "--lookback-days",
        type=int,
        default=7,
        help="Days to check for recent data (default: 7)",
    )
    health_parser.add_argument(
        "--layer",
        choices=["raw", "bronze", "silver", "sentiment", "influence", "gold"],
        help="Check specific layer only",
    )
    health_parser.add_argument(
        "--max-age-hours",
        type=int,
        default=24,
        help="Max acceptable data age in hours (default: 24)",
    )
    health_parser.add_argument(
        "--tickers",
        help="Comma-separated tickers that must have prices "
             "(default: the configured equity tickers)",
    )
    health_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- summary subcommand ---
    summary_parser = subparsers.add_parser(
        "summary", help="Quick portfolio metrics summary"
    )
    summary_parser.add_argument(
        "--features", help="Path to features parquet file (default: gold/features.parquet)"
    )
    summary_parser.add_argument(
        "--top-n", type=int, default=10, help="Number of top holdings to show (default: 10)"
    )
    summary_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- exposure subcommand ---
    exposure_parser = subparsers.add_parser(
        "exposure", help="Analyze portfolio concentration and sector/asset exposure"
    )
    exposure_parser.add_argument(
        "--portfolio", help="Path to portfolio parquet file with [symbol, weight, sector, asset_type]"
    )
    exposure_parser.add_argument(
        "--geography", action="store_true", help="Include geographic exposure analysis"
    )
    exposure_parser.add_argument(
        "--sector-threshold", type=float, default=0.3, help="Sector concentration threshold (default: 0.3)"
    )
    exposure_parser.add_argument(
        "--position-threshold", type=float, default=0.1, help="Single position threshold (default: 0.1)"
    )
    exposure_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- risk-metrics subcommand ---
    risk_parser = subparsers.add_parser(
        "risk-metrics", help="Calculate comprehensive portfolio risk metrics"
    )
    risk_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    risk_parser.add_argument(
        "--return-col", default="returns", help="Column name for returns (default: returns)"
    )
    risk_parser.add_argument(
        "--risk-free-rate", type=float, default=0.0001, help="Daily risk-free rate (default: 0.0001)"
    )
    risk_parser.add_argument(
        "--periods", type=int, default=252, help="Trading periods per year (default: 252)"
    )
    risk_parser.add_argument(
        "--var-confidence", type=float, default=0.95, help="VaR confidence level (default: 0.95)"
    )
    risk_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- sectors subcommand ---
    sectors_parser = subparsers.add_parser(
        "sectors",
        help="Roll the latest per-asset sentiment up to GICS sectors with "
             "rotation signals and dispersion",
    )
    sectors_parser.add_argument(
        "--sentiment",
        help="Path to sentiment parquet (default: sentiment/sentiment_aggregates.parquet)",
    )
    sectors_parser.add_argument(
        "--sentiment-col", default="sentiment_index",
        help="Column name for sentiment scores (default: sentiment_index)",
    )
    sectors_parser.add_argument(
        "--asset-col",
        help="Column name for assets (default: asset_id, falling back to ticker)",
    )
    sectors_parser.add_argument(
        "--date-col", default="date",
        help="Date column; when present only each asset's latest row is used "
             "(default: date)",
    )
    sectors_parser.add_argument(
        "--threshold", type=float, default=0.1,
        help="Sentiment gap vs. the cross-sector mean that flags over/underweight "
             "(default: 0.1)",
    )
    sectors_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- circuitbreaker subcommand ---
    breaker_parser = subparsers.add_parser(
        "circuitbreaker",
        help="Backtest a tiered drawdown circuit breaker against the raw strategy",
    )
    breaker_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    breaker_parser.add_argument(
        "--return-col", default="returns", help="Column name for returns (default: returns)"
    )
    breaker_parser.add_argument(
        "--thresholds", default="0.05,0.10,0.15,0.20",
        help="Warning,reduce,hedge,halt drawdown levels (default: 0.05,0.10,0.15,0.20)",
    )
    breaker_parser.add_argument(
        "--cooldown", type=int, default=10,
        help="Periods to stay flat after a halt (default: 10)",
    )
    breaker_parser.add_argument(
        "--periods", type=int, default=252, help="Trading periods per year (default: 252)"
    )
    breaker_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- ddscale subcommand ---
    ddscale_parser = subparsers.add_parser(
        "ddscale",
        help="Backtest drawdown-scaled position sizing (linear/convex/concave/step) vs raw",
    )
    ddscale_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    ddscale_parser.add_argument(
        "--return-col", default="returns", help="Column name for returns (default: returns)"
    )
    ddscale_parser.add_argument(
        "--method", choices=["linear", "convex", "concave", "step", "all"], default="all",
        help="Scaling curve, or 'all' to compare every curve (default: all)",
    )
    ddscale_parser.add_argument(
        "--max-drawdown", type=float, default=0.20,
        help="Drawdown at which the curve reaches --floor (default: 0.20)",
    )
    ddscale_parser.add_argument(
        "--floor", type=float, default=0.25, help="Minimum scale factor (default: 0.25)"
    )
    ddscale_parser.add_argument(
        "--kill-switch", type=float, default=0.30,
        help="Drawdown that flattens the book (default: 0.30)",
    )
    ddscale_parser.add_argument(
        "--periods", type=int, default=252, help="Trading periods per year (default: 252)"
    )
    ddscale_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- options subcommand ---
    options_parser = subparsers.add_parser(
        "options",
        help="Black-Scholes price and Greeks for a call/put, or implied vol from a market price",
    )
    options_parser.add_argument("--spot", type=float, required=True, help="Underlying price")
    options_parser.add_argument("--strike", type=float, required=True, help="Strike price")
    options_parser.add_argument(
        "--days", type=float, required=True, help="Calendar days to expiry"
    )
    options_parser.add_argument(
        "--vol", type=float, default=None,
        help="Annualized volatility, e.g. 0.25 (required unless --market-price is given)",
    )
    options_parser.add_argument(
        "--rate", type=float, default=0.04, help="Risk-free rate (default: 0.04)"
    )
    options_parser.add_argument(
        "--div", type=float, default=0.0, help="Continuous dividend yield (default: 0)"
    )
    options_parser.add_argument(
        "--type", choices=["call", "put", "both"], default="both",
        help="Option type (default: both)",
    )
    options_parser.add_argument(
        "--market-price", type=float, default=None,
        help="Observed option premium; solves for implied vol (requires --type call or put)",
    )
    options_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- var-backtest subcommand ---
    var_backtest_parser = subparsers.add_parser(
        "var-backtest", help="Backtest a VaR model with Kupiec and Christoffersen tests"
    )
    var_backtest_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    var_backtest_parser.add_argument(
        "--return-col", default="returns", help="Column name for returns (default: returns)"
    )
    var_backtest_parser.add_argument(
        "--var-col",
        default=None,
        help="Column with per-period VaR forecasts. If omitted, an "
        "out-of-sample rolling historical VaR is used (see --window).",
    )
    var_backtest_parser.add_argument(
        "--window",
        type=int,
        default=250,
        help="Trailing window for the default rolling historical VaR (default: 250)",
    )
    var_backtest_parser.add_argument(
        "--var-confidence", type=float, default=0.95, help="VaR confidence level (default: 0.95)"
    )
    var_backtest_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- deflated-sharpe subcommand ---
    deflated_sharpe_parser = subparsers.add_parser(
        "deflated-sharpe",
        help="Compute the Deflated Sharpe Ratio adjusted for multiple strategy trials",
    )
    deflated_sharpe_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    deflated_sharpe_parser.add_argument(
        "--return-col", default="returns", help="Column name for returns (default: returns)"
    )
    deflated_sharpe_parser.add_argument(
        "--n-trials",
        type=int,
        default=1,
        help="Number of independent strategy variants tried before this one was selected (default: 1)",
    )
    deflated_sharpe_parser.add_argument(
        "--periods", type=int, default=252, help="Trading periods per year for annualization (default: 252)"
    )
    deflated_sharpe_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- alpha subcommand ---
    alpha_parser = subparsers.add_parser(
        "alpha",
        help="Benchmark-relative alpha metrics: Jensen's alpha, information ratio, capture",
    )
    alpha_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    alpha_parser.add_argument(
        "--return-col", default="returns", help="Column name for strategy returns (default: returns)"
    )
    alpha_parser.add_argument(
        "--benchmark-col",
        default="benchmark_returns",
        help="Column name for benchmark returns (default: benchmark_returns)",
    )
    alpha_parser.add_argument(
        "--benchmark",
        help="Optional separate parquet file holding the benchmark column",
    )
    alpha_parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.02,
        help="Annual risk-free rate as a decimal (default: 0.02)",
    )
    alpha_parser.add_argument(
        "--simulations",
        type=int,
        default=2000,
        help="Monte Carlo draws for the skill-vs-luck test (default: 2000)",
    )
    alpha_parser.add_argument(
        "--seed", type=int, help="Seed for the skill-vs-luck simulation, for reproducible output"
    )
    alpha_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- quality-check subcommand ---
    quality_parser = subparsers.add_parser(
        "quality-check", help="Validate data quality and completeness"
    )
    quality_parser.add_argument(
        "--layer",
        choices=["bronze", "silver", "gold"],
        required=True,
        help="Data layer to check"
    )
    quality_parser.add_argument(
        "--date", help="Specific date to check (YYYY-MM-DD)"
    )
    quality_parser.add_argument(
        "--fix", action="store_true", help="Attempt to fix detected issues"
    )
    quality_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- clean subcommand ---
    clean_parser = subparsers.add_parser(
        "clean", help="Clean and preprocess data using advanced utilities"
    )
    clean_parser.add_argument(
        "--input", required=True, help="Path to input parquet file"
    )
    clean_parser.add_argument(
        "--output", help="Path to output parquet file (default: input_cleaned.parquet)"
    )
    clean_parser.add_argument(
        "--remove-outliers", action="store_true", help="Remove statistical outliers"
    )
    clean_parser.add_argument(
        "--outlier-method",
        choices=["iqr", "zscore", "percentile"],
        default="iqr",
        help="Outlier detection method (default: iqr)"
    )
    clean_parser.add_argument(
        "--outlier-column", help="Column to check for outliers"
    )
    clean_parser.add_argument(
        "--outlier-threshold", type=float, default=3.0, help="Outlier threshold (default: 3.0)"
    )
    clean_parser.add_argument(
        "--fill-missing", action="store_true", help="Fill missing values"
    )
    clean_parser.add_argument(
        "--fill-method",
        choices=["forward", "backward", "linear", "mean", "median"],
        default="forward",
        help="Missing value fill method (default: forward)"
    )
    clean_parser.add_argument(
        "--fill-column", help="Column to fill missing values"
    )
    clean_parser.add_argument(
        "--validate-prices", action="store_true", help="Validate OHLCV price data"
    )
    clean_parser.add_argument(
        "--remove-duplicates", action="store_true", help="Remove duplicate rows"
    )
    clean_parser.add_argument(
        "--duplicate-subset", nargs="+", help="Columns to consider for duplicates"
    )
    clean_parser.add_argument(
        "--detect-gaps", action="store_true", help="Detect gaps in time series"
    )
    clean_parser.add_argument(
        "--timestamp-col", default="timestamp", help="Timestamp column name (default: timestamp)"
    )
    clean_parser.add_argument(
        "--expected-frequency", default="1d", help="Expected data frequency (default: 1d)"
    )
    clean_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- signal-performance subcommand ---
    signal_perf_parser = subparsers.add_parser(
        "signal-performance", help="Analyze trading signal performance metrics"
    )
    signal_perf_parser.add_argument(
        "--data", required=True, help="Path to parquet file with signal and returns columns"
    )
    signal_perf_parser.add_argument(
        "--signal-col", default="signal", help="Signal column name (default: signal)"
    )
    signal_perf_parser.add_argument(
        "--returns-col", default="returns", help="Returns column name (default: returns)"
    )
    signal_perf_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- hurst subcommand ---
    hurst_parser = subparsers.add_parser(
        "hurst",
        help="Estimate the Hurst exponent and run variance ratio tests on a return series",
    )
    hurst_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    hurst_parser.add_argument(
        "--return-col", default="returns", help="Column name for returns (default: returns)"
    )
    hurst_parser.add_argument(
        "--lags",
        default="2,5,10",
        help="Comma-separated lags for variance ratio tests (default: 2,5,10)",
    )
    hurst_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- meanreversion subcommand ---
    mean_reversion_parser = subparsers.add_parser(
        "meanreversion",
        help="Test a price or spread series for mean reversion (half-life, ADF, Hurst, variance ratio)",
    )
    mean_reversion_parser.add_argument(
        "--prices",
        required=True,
        help="Path to parquet file containing the price or spread series",
    )
    mean_reversion_parser.add_argument(
        "--price-col",
        default="close",
        help="Column name holding the price level (default: close)",
    )
    mean_reversion_parser.add_argument(
        "--rolling-window",
        type=int,
        help="If set, also report the rolling Hurst exponent over this window",
    )
    mean_reversion_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- turbulence subcommand ---
    turbulence_parser = subparsers.add_parser(
        "turbulence",
        help="Compute the Mahalanobis turbulence index and absorption ratio from multi-asset returns",
    )
    turbulence_parser.add_argument(
        "--returns",
        required=True,
        help="Path to wide parquet file with one return column per asset (non-numeric columns ignored)",
    )
    turbulence_parser.add_argument(
        "--lookback",
        type=int,
        help="Trailing window for mean/covariance estimation (default: full sample)",
    )
    turbulence_parser.add_argument(
        "--quantile",
        type=float,
        default=0.9,
        help="Quantile threshold for flagging turbulent periods (default: 0.9)",
    )
    turbulence_parser.add_argument(
        "--ar-window",
        type=int,
        help="Also report a rolling absorption ratio over this window and its trend",
    )
    turbulence_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- changepoint subcommand ---
    changepoint_parser = subparsers.add_parser(
        "changepoint",
        help="Detect mean-shift and volatility change points in a return series",
    )
    changepoint_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    changepoint_parser.add_argument(
        "--return-col", default="returns", help="Column name for returns (default: returns)"
    )
    changepoint_parser.add_argument(
        "--threshold",
        type=float,
        default=8.0,
        help="CUSUM alarm threshold in cumulated std devs (default: 8.0)",
    )
    changepoint_parser.add_argument(
        "--drift",
        type=float,
        default=0.5,
        help="CUSUM drift allowance per step (default: 0.5)",
    )
    changepoint_parser.add_argument(
        "--min-segment",
        type=int,
        default=30,
        help="Minimum segment length for variance segmentation (default: 30)",
    )
    changepoint_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- drawdown subcommand ---
    drawdown_parser = subparsers.add_parser(
        "drawdown",
        help="Analyze drawdown depth, duration and drawdown-at-risk for a return series",
    )
    drawdown_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    drawdown_parser.add_argument(
        "--return-col", default="returns", help="Column name for returns (default: returns)"
    )
    drawdown_parser.add_argument(
        "--date-col",
        default="date",
        help="Column name for dates, used to label the worst drawdowns (default: date)",
    )
    drawdown_parser.add_argument(
        "--worst",
        type=int,
        default=5,
        help="Number of worst drawdown periods to list (default: 5)",
    )
    drawdown_parser.add_argument(
        "--alpha",
        type=float,
        default=0.95,
        help="Confidence level for drawdown-at-risk and CDaR (default: 0.95)",
    )
    drawdown_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- kelly subcommand ---
    kelly_parser = subparsers.add_parser(
        "kelly",
        help="Size positions with the Kelly Criterion from a per-period PnL series",
    )
    kelly_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    kelly_parser.add_argument(
        "--return-col", default="returns", help="Column name for per-period PnL (default: returns)"
    )
    kelly_parser.add_argument(
        "--fraction",
        type=float,
        default=0.25,
        help="Kelly fraction to recommend, 1.0 being full Kelly (default: 0.25)",
    )
    kelly_parser.add_argument(
        "--capital",
        type=float,
        help="Account capital, to translate the recommended fraction into a dollar size",
    )
    kelly_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- stress subcommand ---
    stress_parser = subparsers.add_parser(
        "stress",
        help="Stress test portfolio weights against historical crisis scenarios",
    )
    stress_parser.add_argument(
        "--portfolio", help="Path to portfolio parquet file with [symbol, weight]"
    )
    stress_parser.add_argument(
        "--weight-col", default="weight", help="Column name for weights (default: weight)"
    )
    stress_parser.add_argument(
        "--symbol-col", default="symbol", help="Column name for symbols (default: symbol)"
    )
    stress_parser.add_argument(
        "--scenario",
        action="append",
        help="Scenario to run, repeatable (default: all historical scenarios)",
    )
    stress_parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="List available historical scenarios and exit",
    )
    stress_parser.add_argument(
        "--capital",
        type=float,
        help="Account capital, to translate scenario impacts into dollar losses",
    )
    stress_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- tail-risk subcommand ---
    tail_risk_parser = subparsers.add_parser(
        "tail-risk",
        help="Report tail risk metrics (CVaR, tail ratio, Omega, EVT VaR) for a return series",
    )
    tail_risk_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    tail_risk_parser.add_argument(
        "--return-col",
        default="returns",
        help="Column name for per-period returns (default: returns)",
    )
    tail_risk_parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level for CVaR and EVT VaR (default: 0.95)",
    )
    tail_risk_parser.add_argument(
        "--capital",
        type=float,
        help="Account capital, to translate CVaR and EVT VaR into dollar losses",
    )
    tail_risk_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- concentration subcommand ---
    concentration_parser = subparsers.add_parser(
        "concentration",
        help="Measure portfolio concentration (HHI, effective N, Gini, entropy)",
    )
    concentration_parser.add_argument(
        "--portfolio", help="Path to portfolio parquet file with [symbol, weight]"
    )
    concentration_parser.add_argument(
        "--weight-col", default="weight", help="Column name for weights (default: weight)"
    )
    concentration_parser.add_argument(
        "--symbol-col", default="symbol", help="Column name for symbols (default: symbol)"
    )
    concentration_parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of largest positions for the concentration ratio (default: 5)",
    )
    concentration_parser.add_argument(
        "--max-hhi",
        type=float,
        help="Fail with exit code 2 if HHI exceeds this limit, for use as a CI gate",
    )
    concentration_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- indicators subcommand ---
    indicators_parser = subparsers.add_parser(
        "indicators",
        help="Compute technical indicators (RSI, MACD, Bollinger, ATR, ADX, ...) from an OHLCV file",
    )
    indicators_parser.add_argument(
        "--prices", help="Path to prices parquet file (default: silver/prices.parquet)"
    )
    indicators_parser.add_argument(
        "--symbol", help="Symbol to filter to, if the file holds more than one"
    )
    indicators_parser.add_argument(
        "--symbol-col", default="symbol", help="Column name for symbols (default: symbol)"
    )
    indicators_parser.add_argument(
        "--close-col", default="close", help="Column name for close prices (default: close)"
    )
    indicators_parser.add_argument(
        "--rsi-period", type=int, default=14, help="RSI lookback period (default: 14)"
    )
    indicators_parser.add_argument(
        "--atr-period", type=int, default=14, help="ATR and ADX window (default: 14)"
    )
    indicators_parser.add_argument(
        "--bb-window", type=int, default=20, help="Bollinger Band window (default: 20)"
    )
    indicators_parser.add_argument(
        "--output", help="Write the full indicator frame to this parquet path"
    )
    indicators_parser.add_argument(
        "--json", action="store_true", help="Output the latest bar's values as JSON"
    )

    # --- turnover subcommand ---
    turnover_parser = subparsers.add_parser(
        "turnover",
        help="Analyze portfolio turnover and its cost drag from a weight history",
    )
    turnover_parser.add_argument(
        "--history",
        help="Path to weight history parquet with [date, symbol, weight] "
             "(default: gold/weight_history.parquet)",
    )
    turnover_parser.add_argument(
        "--date-col", default="date", help="Column name for snapshot dates (default: date)"
    )
    turnover_parser.add_argument(
        "--symbol-col", default="symbol", help="Column name for symbols (default: symbol)"
    )
    turnover_parser.add_argument(
        "--weight-col", default="weight", help="Column name for weights (default: weight)"
    )
    turnover_parser.add_argument(
        "--budget",
        type=float,
        help="Annual turnover budget in percent (e.g. 200 for 200%%)",
    )
    turnover_parser.add_argument(
        "--months-elapsed",
        type=int,
        default=0,
        help="Months elapsed in the budget period (default: 0)",
    )
    turnover_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- attribution subcommand ---
    attribution_parser = subparsers.add_parser(
        "attribution",
        help="Brinson sector attribution of active return vs a benchmark",
    )
    attribution_parser.add_argument(
        "--portfolio",
        required=True,
        help="Path to portfolio holdings parquet with [sector, weight, return]",
    )
    attribution_parser.add_argument(
        "--benchmark",
        required=True,
        help="Path to benchmark holdings parquet with [sector, weight, return]",
    )
    attribution_parser.add_argument(
        "--sector-col", default="sector", help="Column name for sectors (default: sector)"
    )
    attribution_parser.add_argument(
        "--weight-col", default="weight", help="Column name for weights (default: weight)"
    )
    attribution_parser.add_argument(
        "--return-col", default="return", help="Column name for returns (default: return)"
    )
    attribution_parser.add_argument(
        "--top", type=int, default=10, help="Number of sectors to show (default: 10)"
    )
    attribution_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- lots subcommand ---
    lots_parser = subparsers.add_parser(
        "lots",
        help="Match trades to tax lots and report realized P&L by holding period",
    )
    lots_parser.add_argument(
        "--trades",
        help="Path to trade history parquet with [date, symbol, side, quantity, "
             "price] (default: gold/trade_history.parquet)",
    )
    lots_parser.add_argument(
        "--method",
        default="fifo",
        choices=list(MATCHING_METHODS),
        help="Lot matching method (default: fifo)",
    )
    lots_parser.add_argument(
        "--symbol", help="Restrict the report to a single symbol"
    )
    lots_parser.add_argument(
        "--compare",
        action="store_true",
        help="Replay the trades under every matching method and compare",
    )
    lots_parser.add_argument(
        "--harvest",
        action="store_true",
        help="List open lots sitting at an unrealized loss (needs --prices)",
    )
    lots_parser.add_argument(
        "--prices",
        help="Path to a parquet with [symbol, price] for marking open lots",
    )
    lots_parser.add_argument(
        "--min-loss",
        type=float,
        default=0.0,
        help="Minimum loss to report when harvesting (default: 0)",
    )
    lots_parser.add_argument(
        "--date-col", default="date", help="Column name for trade dates (default: date)"
    )
    lots_parser.add_argument(
        "--symbol-col", default="symbol", help="Column name for symbols (default: symbol)"
    )
    lots_parser.add_argument(
        "--side-col", default="side", help="Column name for buy/sell (default: side)"
    )
    lots_parser.add_argument(
        "--quantity-col",
        default="quantity",
        help="Column name for share counts (default: quantity)",
    )
    lots_parser.add_argument(
        "--price-col", default="price", help="Column name for fill prices (default: price)"
    )
    lots_parser.add_argument(
        "--commission-col",
        default="commission",
        help="Optional column name for commissions (default: commission)",
    )
    lots_parser.add_argument(
        "--top", type=int, default=10, help="Number of lots to list (default: 10)"
    )
    lots_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- shrinkage subcommand ---
    shrinkage_parser = subparsers.add_parser(
        "shrinkage",
        help="Shrink the asset covariance matrix and show the effect on "
             "minimum-variance weights",
    )
    shrinkage_parser.add_argument(
        "--features", help="Path to features parquet (default: gold/features.parquet)"
    )
    shrinkage_parser.add_argument(
        "--method",
        default="compare",
        choices=["ledoit-wolf", "oas", "identity", "compare"],
        help="Shrinkage estimator, or 'compare' for all three (default: compare)",
    )
    shrinkage_parser.add_argument(
        "--intensity",
        type=float,
        help="Fixed shrinkage intensity in [0, 1] for --method identity, "
             "instead of the analytical optimum",
    )
    shrinkage_parser.add_argument(
        "--return-col",
        default="return_1d",
        help="Column name for returns (default: return_1d)",
    )
    shrinkage_parser.add_argument(
        "--asset-col",
        help="Column name for assets (default: asset_id, falling back to ticker)",
    )
    shrinkage_parser.add_argument(
        "--date-col", default="date", help="Column name for dates (default: date)"
    )
    shrinkage_parser.add_argument(
        "--min-obs",
        type=int,
        default=20,
        help="Drop assets with fewer than this many observations (default: 20)",
    )
    shrinkage_parser.add_argument(
        "--long-only",
        action="store_true",
        help="Clip minimum-variance weights at zero and renormalize",
    )
    shrinkage_parser.add_argument(
        "--top", type=int, default=10, help="Number of weights to list (default: 10)"
    )
    shrinkage_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- voltarget subcommand ---
    voltarget_parser = subparsers.add_parser(
        "voltarget",
        help="Size each asset to a target annualized volatility and backtest "
             "the scaling",
    )
    voltarget_parser.add_argument(
        "--features", help="Path to features parquet (default: gold/features.parquet)"
    )
    voltarget_parser.add_argument(
        "--target-vol",
        type=float,
        default=0.15,
        help="Target annualized volatility (default: 0.15)",
    )
    voltarget_parser.add_argument(
        "--lookback",
        type=int,
        default=20,
        help="Rolling window in days for realized volatility (default: 20)",
    )
    voltarget_parser.add_argument(
        "--max-leverage",
        type=float,
        default=2.0,
        help="Cap on exposure per asset (default: 2.0)",
    )
    voltarget_parser.add_argument(
        "--current-exposure",
        type=float,
        default=1.0,
        help="Exposure currently held in each asset, used for the rebalance "
             "check (default: 1.0)",
    )
    voltarget_parser.add_argument(
        "--threshold",
        type=float,
        default=0.10,
        help="Relative exposure deviation that triggers a rebalance (default: 0.10)",
    )
    voltarget_parser.add_argument(
        "--return-col",
        default="return_1d",
        help="Column name for returns (default: return_1d)",
    )
    voltarget_parser.add_argument(
        "--asset-col",
        help="Column name for assets (default: asset_id, falling back to ticker)",
    )
    voltarget_parser.add_argument(
        "--date-col", default="date", help="Column name for dates (default: date)"
    )
    voltarget_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- riskparity subcommand ---
    riskparity_parser = subparsers.add_parser(
        "riskparity",
        help="Risk parity portfolio weights, risk contributions and volatility "
             "across assets",
    )
    riskparity_parser.add_argument(
        "--features", help="Path to features parquet (default: gold/features.parquet)"
    )
    riskparity_parser.add_argument(
        "--method",
        choices=["equal_risk_contribution", "hierarchical", "adaptive"],
        default="equal_risk_contribution",
        help="Risk parity method (default: equal_risk_contribution)",
    )
    riskparity_parser.add_argument(
        "--lookback",
        type=int,
        default=252,
        help="Trailing days of returns used (default: 252)",
    )
    riskparity_parser.add_argument(
        "--return-col",
        default="return_1d",
        help="Column name for returns (default: return_1d)",
    )
    riskparity_parser.add_argument(
        "--asset-col",
        help="Column name for assets (default: asset_id, falling back to ticker)",
    )
    riskparity_parser.add_argument(
        "--date-col", default="date", help="Column name for dates (default: date)"
    )
    riskparity_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- behavior subcommand ---
    behavior_parser = subparsers.add_parser(
        "behavior",
        help="Audit closed journal trades for revenge trading, sizing up after "
             "losses and oversized bets, and what those habits cost",
    )
    behavior_parser.add_argument(
        "--journal",
        help="Path to trade journal JSON (default: gold/trade_journal.json)",
    )
    behavior_parser.add_argument(
        "--window-hours", type=float, default=2.0,
        help="A trade entered within this many hours of a losing exit counts as "
             "a revenge trade (default: 2)",
    )
    behavior_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- corrregime subcommand ---
    corrregime_parser = subparsers.add_parser(
        "corrregime",
        help="Classify the cross-asset correlation regime (crisis/elevated/"
             "normal/decorrelated) and flag pairs whose correlation shifted",
    )
    corrregime_parser.add_argument(
        "--features", help="Path to features parquet (default: gold/features.parquet)"
    )
    corrregime_parser.add_argument(
        "--window", type=int, default=60,
        help="Recent window used for the current regime (default: 60)",
    )
    corrregime_parser.add_argument(
        "--baseline", type=int, default=252,
        help="Trailing days for the baseline the recent window is compared to "
             "(default: 252)",
    )
    corrregime_parser.add_argument(
        "--crisis", type=float, default=0.7,
        help="Mean |correlation| at or above which the regime is crisis (default: 0.7)",
    )
    corrregime_parser.add_argument(
        "--elevated", type=float, default=0.5,
        help="Mean |correlation| at or above which the regime is elevated (default: 0.5)",
    )
    corrregime_parser.add_argument(
        "--decorrelated", type=float, default=0.15,
        help="Mean |correlation| below which the regime is decorrelated (default: 0.15)",
    )
    corrregime_parser.add_argument(
        "--change-threshold", type=float, default=0.3,
        help="Correlation change vs. the previous window that flags a pair "
             "(default: 0.3)",
    )
    corrregime_parser.add_argument(
        "--return-col", default="return_1d",
        help="Column name for returns (default: return_1d)",
    )
    corrregime_parser.add_argument(
        "--asset-col",
        help="Column name for assets (default: asset_id, falling back to ticker)",
    )
    corrregime_parser.add_argument(
        "--date-col", default="date", help="Column name for dates (default: date)"
    )
    corrregime_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- riskbudget subcommand ---
    riskbudget_parser = subparsers.add_parser(
        "riskbudget",
        help="Break a given portfolio's volatility and CVaR into per-asset "
             "contributions",
    )
    riskbudget_parser.add_argument(
        "--features", help="Path to features parquet (default: gold/features.parquet)"
    )
    riskbudget_parser.add_argument(
        "--weights",
        help="Comma-separated asset=weight pairs, e.g. AAPL=0.6,MSFT=0.4 "
             "(default: equal weight across all assets)",
    )
    riskbudget_parser.add_argument(
        "--lookback", type=int, default=252,
        help="Trailing days of returns used (default: 252)",
    )
    riskbudget_parser.add_argument(
        "--confidence", type=float, default=0.95,
        help="Confidence level for VaR/CVaR (default: 0.95)",
    )
    riskbudget_parser.add_argument(
        "--return-col", default="return_1d",
        help="Column name for returns (default: return_1d)",
    )
    riskbudget_parser.add_argument(
        "--asset-col",
        help="Column name for assets (default: asset_id, falling back to ticker)",
    )
    riskbudget_parser.add_argument(
        "--date-col", default="date", help="Column name for dates (default: date)"
    )
    riskbudget_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- fracdiff subcommand ---
    fracdiff_parser = subparsers.add_parser(
        "fracdiff",
        help="Find the minimum fractional differencing order that makes each "
             "asset's cumulative-return series stationary",
    )
    fracdiff_parser.add_argument(
        "--features", help="Path to features parquet (default: gold/features.parquet)"
    )
    fracdiff_parser.add_argument(
        "--d",
        type=float,
        help="Fixed differencing order; skips the search for the minimum d",
    )
    fracdiff_parser.add_argument(
        "--threshold",
        type=float,
        default=1e-4,
        help="FFD weight truncation cutoff (default: 1e-4)",
    )
    fracdiff_parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="ADF p-value below which a series counts as stationary (default: 0.05)",
    )
    fracdiff_parser.add_argument(
        "--return-col",
        default="return_1d",
        help="Column name for returns, cumulated into a log-price level "
             "(default: return_1d)",
    )
    fracdiff_parser.add_argument(
        "--asset-col",
        help="Column name for assets (default: asset_id, falling back to ticker)",
    )
    fracdiff_parser.add_argument(
        "--date-col", default="date", help="Column name for dates (default: date)"
    )
    fracdiff_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- comoments subcommand ---
    comoments_parser = subparsers.add_parser(
        "comoments",
        help="Downside/upside beta, coskewness and cokurtosis versus a benchmark",
    )
    comoments_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    comoments_parser.add_argument(
        "--return-col", default="returns", help="Column name for strategy returns (default: returns)"
    )
    comoments_parser.add_argument(
        "--benchmark-col",
        default="benchmark_returns",
        help="Column name for benchmark returns (default: benchmark_returns)",
    )
    comoments_parser.add_argument(
        "--benchmark",
        help="Optional separate parquet file holding the benchmark column",
    )
    comoments_parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Benchmark return separating down and up regimes (default: 0.0)",
    )
    comoments_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- barriers subcommand ---
    barriers_parser = subparsers.add_parser(
        "barriers",
        help="Triple-barrier labels (profit/stop/time) and class balance per asset",
    )
    barriers_parser.add_argument(
        "--features", help="Path to features parquet (default: gold/features.parquet)"
    )
    barriers_parser.add_argument(
        "--pt-mult", type=float, default=2.0,
        help="Profit-taking barrier width in volatility units (default: 2.0)",
    )
    barriers_parser.add_argument(
        "--sl-mult", type=float, default=2.0,
        help="Stop-loss barrier width in volatility units (default: 2.0)",
    )
    barriers_parser.add_argument(
        "--max-holding", type=int, default=10,
        help="Vertical barrier in bars (default: 10)",
    )
    barriers_parser.add_argument(
        "--vol-span", type=int, default=20,
        help="EWM span for the volatility estimate (default: 20)",
    )
    barriers_parser.add_argument(
        "--price-col", default="close", help="Column name for prices (default: close)"
    )
    barriers_parser.add_argument(
        "--asset-col",
        help="Column name for assets (default: asset_id, falling back to ticker)",
    )
    barriers_parser.add_argument(
        "--date-col", default="date", help="Column name for dates (default: date)"
    )
    barriers_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- cfvar subcommand ---
    cfvar_parser = subparsers.add_parser(
        "cfvar",
        help="Cornish-Fisher VaR/CVaR vs parametric and historical, with normality test",
    )
    cfvar_parser.add_argument(
        "--returns", help="Path to returns parquet file (default: gold/returns.parquet)"
    )
    cfvar_parser.add_argument(
        "--return-col", default="returns", help="Column name for returns (default: returns)"
    )
    cfvar_parser.add_argument(
        "--confidence", type=float, default=0.95,
        help="VaR confidence level in (0, 1) (default: 0.95)",
    )
    cfvar_parser.add_argument(
        "--risk-free", type=float, default=0.0,
        help="Per-period risk-free rate for the modified Sharpe ratio (default: 0.0)",
    )
    cfvar_parser.add_argument(
        "--periods-per-year", type=int, default=252,
        help="Periods per year for annualization (default: 252)",
    )
    cfvar_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- sentiment-strength subcommand ---
    sstrength_parser = subparsers.add_parser(
        "sentiment-strength",
        help="Rank assets by sentiment signal strength (consistency, momentum, conviction) with direction",
    )
    sstrength_parser.add_argument(
        "--data", required=True,
        help="Sentiment parquet with date and asset_id columns (e.g. sentiment pipeline output)",
    )
    sstrength_parser.add_argument(
        "--polarity-col", default="sentiment_index",
        help="Sentiment polarity column, roughly in [-1, 1] (default: sentiment_index)",
    )
    sstrength_parser.add_argument(
        "--volume-col", default="post_count", help="Post volume column (default: post_count)"
    )
    sstrength_parser.add_argument(
        "--subjectivity-col", default="subjectivity",
        help="Subjectivity column in [0, 1]; filled with neutral 0.5 if absent (default: subjectivity)",
    )
    sstrength_parser.add_argument(
        "--min-volume", type=int, default=10,
        help="Post volume where volume quality reaches 0.5 (default: 10)",
    )
    sstrength_parser.add_argument(
        "--top", type=int, default=20, help="Show the N strongest assets (default: 20)"
    )
    sstrength_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- decay subcommand ---
    decay_parser = subparsers.add_parser(
        "decay",
        help="Signal IC decay across horizons, half-life and staleness check",
    )
    decay_parser.add_argument(
        "--data", required=True, help="Path to parquet file with signal and returns columns"
    )
    decay_parser.add_argument(
        "--signal-col", default="signal", help="Signal column name (default: signal)"
    )
    decay_parser.add_argument(
        "--returns-col", default="returns", help="Returns column name (default: returns)"
    )
    decay_parser.add_argument(
        "--horizons", default="1,2,5,10,20",
        help="Comma-separated forward horizons in bars (default: 1,2,5,10,20)",
    )
    decay_parser.add_argument(
        "--window", type=int, default=60,
        help="Rolling IC / staleness window in bars (default: 60)",
    )
    decay_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- leadlag subcommand ---
    leadlag_parser = subparsers.add_parser(
        "leadlag",
        help="Granger-test whether sentiment leads returns, returns lead sentiment, or both",
    )
    leadlag_parser.add_argument(
        "--data", required=True, help="Path to parquet file with sentiment and returns columns"
    )
    leadlag_parser.add_argument(
        "--sentiment-col", default="sentiment", help="Sentiment column name (default: sentiment)"
    )
    leadlag_parser.add_argument(
        "--returns-col", default="returns", help="Returns column name (default: returns)"
    )
    leadlag_parser.add_argument(
        "--max-lag", type=int, default=5, help="Maximum lag in bars to test (default: 5)"
    )
    leadlag_parser.add_argument(
        "--significance", type=float, default=0.05,
        help="Family-wise significance level across lags (default: 0.05)",
    )
    leadlag_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- consistency subcommand ---
    consistency_parser = subparsers.add_parser(
        "consistency",
        help="Signal persistence, flip rate, consistency score and degradation events",
    )
    consistency_parser.add_argument(
        "--data", required=True, help="Path to parquet file with a signal column"
    )
    consistency_parser.add_argument(
        "--signal-col", default="signal", help="Signal column name (default: signal)"
    )
    consistency_parser.add_argument(
        "--returns-col", default=None,
        help="Optional returns column; degradation then tracks signal/return correlation "
        "instead of flip rate",
    )
    consistency_parser.add_argument(
        "--strength-col", default=None,
        help="Optional signal strength/confidence column folded into the score",
    )
    consistency_parser.add_argument(
        "--window", type=int, default=50,
        help="Degradation window in bars (default: 50)",
    )
    consistency_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- recovery subcommand ---
    recovery_parser = subparsers.add_parser(
        "recovery",
        help="Per-drawdown recovery speed, shape (V/U/L/W) and efficiency score",
    )
    recovery_parser.add_argument(
        "--data", required=True, help="Path to parquet file with a returns column"
    )
    recovery_parser.add_argument(
        "--returns-col", default="returns", help="Returns column name (default: returns)"
    )
    recovery_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- signal-corr subcommand ---
    signal_corr_parser = subparsers.add_parser(
        "signal-corr",
        help="Correlation matrix, redundant pairs, diversification and agreement across signals",
    )
    signal_corr_parser.add_argument(
        "--data", required=True, help="Path to parquet file with signal columns"
    )
    signal_corr_parser.add_argument(
        "--signals", required=True, help="Comma-separated signal column names (at least 2)"
    )
    signal_corr_parser.add_argument(
        "--method", choices=["pearson", "spearman"], default="pearson",
        help="Correlation method (default: pearson)",
    )
    signal_corr_parser.add_argument(
        "--threshold", type=float, default=0.8,
        help="Absolute correlation at which a pair is flagged redundant (default: 0.8)",
    )
    signal_corr_parser.add_argument(
        "--returns-col", default=None,
        help="Optional returns column; adds each signal's best lead/lag correlation",
    )
    signal_corr_parser.add_argument(
        "--max-lag", type=int, default=5, help="Max lead/lag in bars (default: 5)"
    )
    signal_corr_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- rolling subcommand ---
    rolling_parser = subparsers.add_parser(
        "rolling",
        help="Rolling Sharpe, Sortino, volatility and win rate with stability summary",
    )
    rolling_parser.add_argument(
        "--data", required=True, help="Path to parquet file with a returns column"
    )
    rolling_parser.add_argument(
        "--returns-col", default="returns", help="Returns column name (default: returns)"
    )
    rolling_parser.add_argument(
        "--window", type=int, default=63, help="Rolling window in periods (default: 63)"
    )
    rolling_parser.add_argument(
        "--risk-free-rate", type=float, default=0.0,
        help="Annualized risk-free rate (default: 0.0)",
    )
    rolling_parser.add_argument(
        "--periods", type=int, default=252, help="Periods per year (default: 252)"
    )
    rolling_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- calendar subcommand ---
    calendar_parser = subparsers.add_parser(
        "calendar",
        help="Year-by-month compounded return table with annual totals",
    )
    calendar_parser.add_argument(
        "--data", required=True, help="Path to parquet file with date and returns columns"
    )
    calendar_parser.add_argument(
        "--date-col", default="date", help="Column name for dates (default: date)"
    )
    calendar_parser.add_argument(
        "--returns-col", default="returns", help="Returns column name (default: returns)"
    )
    calendar_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- breakeven subcommand ---
    breakeven_parser = subparsers.add_parser(
        "breakeven",
        help="Breakeven trading cost (bps) and net Sharpe across cost levels for a position series",
    )
    breakeven_parser.add_argument(
        "--data", required=True, help="Path to parquet file with signal and returns columns"
    )
    breakeven_parser.add_argument(
        "--signal-col", default="signal", help="Position/signal column (default: signal)"
    )
    breakeven_parser.add_argument(
        "--returns-col", default="returns", help="Returns column name (default: returns)"
    )
    breakeven_parser.add_argument(
        "--date-col", default="date", help="Date column used for ordering if present (default: date)"
    )
    breakeven_parser.add_argument(
        "--costs",
        default="0,5,10,25,50",
        help="Comma-separated one-way costs in bps to evaluate (default: 0,5,10,25,50)",
    )
    breakeven_parser.add_argument(
        "--periods-per-year", type=int, default=252, help="Annualization factor (default: 252)"
    )
    breakeven_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- impact subcommand ---
    impact_parser = subparsers.add_parser(
        "impact",
        help="Pre-trade market impact: square-root, power-law and Almgren-Chriss cost across horizons",
    )
    impact_parser.add_argument(
        "--shares", type=float, required=True, help="Order size in shares (sign ignored)"
    )
    impact_parser.add_argument(
        "--price", type=float, help="Current price (default: last --price-col value in --data)"
    )
    impact_parser.add_argument(
        "--adv", type=float, help="Average daily volume in shares (default: from --data)"
    )
    impact_parser.add_argument(
        "--volatility", type=float, help="Daily volatility, e.g. 0.02 (default: from --data, else 0.02)"
    )
    impact_parser.add_argument(
        "--data", help="Optional parquet with daily volume/returns/price to derive ADV, vol and price"
    )
    impact_parser.add_argument(
        "--volume-col", default="volume", help="Volume column name (default: volume)"
    )
    impact_parser.add_argument(
        "--returns-col", default="returns", help="Returns column name (default: returns)"
    )
    impact_parser.add_argument(
        "--price-col", default="close", help="Price column name (default: close)"
    )
    impact_parser.add_argument(
        "--lookback", type=int, default=20, help="Trailing rows used for ADV/vol (default: 20)"
    )
    impact_parser.add_argument(
        "--spread-bps", type=float, default=5.0, help="Quoted bid-ask spread in bps (default: 5)"
    )
    impact_parser.add_argument(
        "--horizons",
        default="0.25,0.5,1,2,5",
        help="Comma-separated execution horizons in days for Almgren-Chriss (default: 0.25,0.5,1,2,5)",
    )
    impact_parser.add_argument(
        "--risk-aversion", type=float, default=1.0, help="Almgren-Chriss risk aversion (default: 1.0)"
    )
    impact_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- bootstrap subcommand ---
    bootstrap_parser = subparsers.add_parser(
        "bootstrap",
        help="Block-bootstrap confidence intervals for Sharpe, annual return and max drawdown",
    )
    bootstrap_parser.add_argument(
        "--data", required=True, help="Path to parquet file with a returns column"
    )
    bootstrap_parser.add_argument(
        "--returns-col", default="returns", help="Returns column name (default: returns)"
    )
    bootstrap_parser.add_argument(
        "--resamples", type=int, default=1000, help="Bootstrap paths (default: 1000)"
    )
    bootstrap_parser.add_argument(
        "--block", type=float, default=None,
        help="Mean block length in periods (default: n^(1/3))",
    )
    bootstrap_parser.add_argument(
        "--confidence", type=float, default=0.95, help="Interval level (default: 0.95)"
    )
    bootstrap_parser.add_argument(
        "--periods", type=int, default=252, help="Periods per year (default: 252)"
    )
    bootstrap_parser.add_argument("--seed", type=int, default=None, help="RNG seed")
    bootstrap_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- drift subcommand ---
    drift_parser = subparsers.add_parser(
        "drift",
        help="Weight drift vs targets: rebalance trigger, trade orders and cost estimate",
    )
    drift_parser.add_argument(
        "--portfolio", required=True,
        help="Parquet file with symbol, current weight and target weight columns",
    )
    drift_parser.add_argument("--symbol-col", default="symbol", help="Symbol column (default: symbol)")
    drift_parser.add_argument("--weight-col", default="weight", help="Current weight column (default: weight)")
    drift_parser.add_argument(
        "--target-col", default="target_weight", help="Target weight column (default: target_weight)"
    )
    drift_parser.add_argument(
        "--value", type=float, default=100_000.0, help="Portfolio value in dollars (default: 100000)"
    )
    drift_parser.add_argument(
        "--abs-threshold", type=float, default=0.05, help="Absolute drift trigger (default: 0.05)"
    )
    drift_parser.add_argument(
        "--rel-threshold", type=float, default=0.25, help="Relative drift trigger (default: 0.25)"
    )
    drift_parser.add_argument(
        "--cost-bps", type=float, default=10.0, help="Transaction cost in bps (default: 10)"
    )
    drift_parser.add_argument(
        "--min-trade", type=float, default=100.0, help="Skip orders below this dollar size (default: 100)"
    )
    drift_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- rebalance subcommand ---
    rebalance_parser = subparsers.add_parser(
        "rebalance",
        help="Compare rebalancing policies over history: never, by calendar and by "
             "drift band, net of trading costs",
    )
    rebalance_parser.add_argument(
        "--features", help="Path to features parquet (default: gold/features.parquet)"
    )
    rebalance_parser.add_argument(
        "--weights",
        help="Comma-separated asset=weight targets summing to 1, e.g. AAPL=0.6,JPM=0.4 "
             "(default: equal weight across all assets)",
    )
    rebalance_parser.add_argument(
        "--bands", default="0.05,0.1",
        help="Comma-separated drift bands to test, as absolute weight (default: 0.05,0.1)",
    )
    rebalance_parser.add_argument(
        "--cost-bps", type=float, default=10.0,
        help="Cost per dollar traded in bps (default: 10)",
    )
    rebalance_parser.add_argument(
        "--return-col", default="return_1d", help="Return column (default: return_1d)"
    )
    rebalance_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- paper subcommand ---
    paper_parser = subparsers.add_parser(
        "paper",
        help="Replay an order blotter through the paper trading simulator: "
             "P&L, drawdown, trading costs, positions and rejected orders",
    )
    paper_parser.add_argument(
        "--orders", required=True,
        help="Parquet or CSV with timestamp, symbol, side (buy/sell), quantity and price",
    )
    paper_parser.add_argument(
        "--cash", type=float, default=100_000.0, help="Starting cash (default: 100000)"
    )
    paper_parser.add_argument(
        "--slippage-bps", type=float, default=10.0, help="Slippage per fill in bps (default: 10)"
    )
    paper_parser.add_argument(
        "--commission", type=float, default=0.005, help="Commission per share (default: 0.005)"
    )
    paper_parser.add_argument(
        "--min-commission", type=float, default=1.0, help="Minimum commission per order (default: 1)"
    )
    paper_parser.add_argument(
        "--max-position", type=float, default=None,
        help="Reject orders growing a position past this dollar value (default: no limit)",
    )
    paper_parser.add_argument(
        "--no-short", action="store_true", help="Reject sells larger than the held position"
    )
    paper_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- sigvalidate subcommand ---
    sigval_parser = subparsers.add_parser(
        "sigvalidate",
        help="Signal quality gate: Sharpe, hit rate, turnover vs thresholds plus long/short/flat mix",
    )
    sigval_parser.add_argument(
        "--data", required=True, help="Parquet file with signal (-1/0/1) and per-bar return columns"
    )
    sigval_parser.add_argument("--signal-col", default="signal", help="Signal column (default: signal)")
    sigval_parser.add_argument("--returns-col", default="returns", help="Returns column (default: returns)")
    sigval_parser.add_argument("--min-sharpe", type=float, default=1.0, help="Minimum Sharpe (default: 1.0)")
    sigval_parser.add_argument("--min-hit-rate", type=float, default=0.52, help="Minimum hit rate (default: 0.52)")
    sigval_parser.add_argument(
        "--max-turnover", type=float, default=2.0, help="Maximum annual signal changes (default: 2.0)"
    )
    sigval_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- stopsweep subcommand ---
    stopsweep_parser = subparsers.add_parser(
        "stopsweep",
        help="Sweep trailing-stop distances on a price series vs buy-and-hold (return, drawdown, stops)",
    )
    stopsweep_parser.add_argument("--data", required=True, help="Parquet file with a close price column")
    stopsweep_parser.add_argument("--price-col", default="close", help="Price column (default: close)")
    stopsweep_parser.add_argument(
        "--pcts", default="0.03,0.05,0.08,0.10,0.15,0.20",
        help="Comma-separated trailing distances as fractions (default: 0.03,...,0.20)",
    )
    stopsweep_parser.add_argument(
        "--cooldown", type=int, default=5, help="Flat bars after a stop before re-entry (default: 5)"
    )
    stopsweep_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- chandelier subcommand ---
    chandelier_parser = subparsers.add_parser(
        "chandelier",
        help="Chandelier exit stops (highest high / lowest low -/+ k*ATR): current levels, distance, exit flags",
    )
    chandelier_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    chandelier_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    chandelier_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    chandelier_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    chandelier_parser.add_argument("--period", type=int, default=22, help="Look-back bars (default: 22)")
    chandelier_parser.add_argument("--mult", type=float, default=3.0, help="ATR multiple (default: 3.0)")
    chandelier_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- supertrend subcommand ---
    supertrend_parser = subparsers.add_parser(
        "supertrend",
        help="Supertrend trend filter (ratcheting ATR band): current trend, line, distance, flips",
    )
    supertrend_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    supertrend_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    supertrend_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    supertrend_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    supertrend_parser.add_argument("--period", type=int, default=10, help="ATR look-back bars (default: 10)")
    supertrend_parser.add_argument("--mult", type=float, default=3.0, help="ATR multiple (default: 3.0)")
    supertrend_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- squeeze subcommand ---
    squeeze_parser = subparsers.add_parser(
        "squeeze",
        help="Volatility squeeze (Bollinger inside Keltner): on/fired now, bars compressed, breakout direction",
    )
    squeeze_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    squeeze_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    squeeze_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    squeeze_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    squeeze_parser.add_argument("--window", type=int, default=20, help="Look-back bars (default: 20)")
    squeeze_parser.add_argument("--bb-std", type=float, default=2.0, help="Bollinger std multiple (default: 2.0)")
    squeeze_parser.add_argument("--kc-mult", type=float, default=1.5, help="Keltner ATR multiple (default: 1.5)")
    squeeze_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- psar subcommand ---
    psar_parser = subparsers.add_parser(
        "psar",
        help="Parabolic SAR stop-and-reverse: current trend, SAR stop, distance, acceleration, flips",
    )
    psar_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    psar_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    psar_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    psar_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    psar_parser.add_argument("--step", type=float, default=0.02, help="Acceleration step (default: 0.02)")
    psar_parser.add_argument("--max-step", type=float, default=0.2, help="Acceleration cap (default: 0.2)")
    psar_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- donchian subcommand ---
    donchian_parser = subparsers.add_parser(
        "donchian",
        help="Donchian channel breakout: channel bounds, position in channel, width, breakout now, last breakout",
    )
    donchian_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    donchian_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    donchian_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    donchian_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    donchian_parser.add_argument("--window", type=int, default=20, help="Look-back bars (default: 20)")
    donchian_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- aroon subcommand ---
    aroon_parser = subparsers.add_parser(
        "aroon",
        help="Aroon trend age: up/down/oscillator, trend regime, bars since period high/low, crossovers",
    )
    aroon_parser.add_argument("--data", required=True, help="Parquet file with high/low columns")
    aroon_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    aroon_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    aroon_parser.add_argument("--period", type=int, default=25, help="Look-back bars (default: 25)")
    aroon_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- vortex subcommand ---
    vortex_parser = subparsers.add_parser(
        "vortex",
        help="Vortex indicator: VI+/VI- trend direction, crossovers, bars since last cross",
    )
    vortex_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    vortex_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    vortex_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    vortex_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    vortex_parser.add_argument("--period", type=int, default=14, help="Summation window (default: 14)")
    vortex_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- mfi subcommand ---
    mfi_parser = subparsers.add_parser(
        "mfi",
        help="Money Flow Index: volume-weighted RSI, overbought/oversold zone, change, time at extremes",
    )
    mfi_parser.add_argument("--data", required=True, help="Parquet file with high/low/close/volume columns")
    mfi_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    mfi_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    mfi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    mfi_parser.add_argument("--volume-col", default="volume", help="Volume column (default: volume)")
    mfi_parser.add_argument("--period", type=int, default=14, help="Summation window (default: 14)")
    mfi_parser.add_argument("--overbought", type=float, default=80.0, help="Overbought level (default: 80)")
    mfi_parser.add_argument("--oversold", type=float, default=20.0, help="Oversold level (default: 20)")
    mfi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- cmf subcommand ---
    cmf_parser = subparsers.add_parser(
        "cmf",
        help="Chaikin Money Flow: buying/selling pressure, zero crosses, price divergence",
    )
    cmf_parser.add_argument("--data", required=True, help="Parquet file with high/low/close/volume columns")
    cmf_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    cmf_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    cmf_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    cmf_parser.add_argument("--volume-col", default="volume", help="Volume column (default: volume)")
    cmf_parser.add_argument("--period", type=int, default=20, help="Summation window (default: 20)")
    cmf_parser.add_argument("--threshold", type=float, default=0.05,
                            help="|CMF| above this reads as buying/selling pressure (default: 0.05)")
    cmf_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- chop subcommand ---
    chop_parser = subparsers.add_parser(
        "chop",
        help="Choppiness Index: trending vs sideways regime, streak, time in each regime",
    )
    chop_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    chop_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    chop_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    chop_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    chop_parser.add_argument("--period", type=int, default=14, help="Window (default: 14, min 2)")
    chop_parser.add_argument("--choppy", type=float, default=61.8, help="Choppy above this (default: 61.8)")
    chop_parser.add_argument("--trending", type=float, default=38.2, help="Trending below this (default: 38.2)")
    chop_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- kama subcommand ---
    kama_parser = subparsers.add_parser(
        "kama",
        help="Kaufman Efficiency Ratio + adaptive moving average: trend efficiency, price vs KAMA, crosses",
    )
    kama_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    kama_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    kama_parser.add_argument("--period", type=int, default=10, help="Efficiency lookback (default: 10)")
    kama_parser.add_argument("--fast", type=int, default=2, help="Fastest EMA span (default: 2)")
    kama_parser.add_argument("--slow", type=int, default=30, help="Slowest EMA span (default: 30)")
    kama_parser.add_argument("--efficient", type=float, default=0.3,
                             help="ER at or above this reads as an efficient trend (default: 0.3)")
    kama_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- elder subcommand ---
    elder_parser = subparsers.add_parser(
        "elder",
        help="Elder Ray bull/bear power around an EMA, with Elder's buy/sell setups",
    )
    elder_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    elder_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    elder_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    elder_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    elder_parser.add_argument("--period", type=int, default=13, help="EMA span (default: 13)")
    elder_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- pivots subcommand ---
    pivots_parser = subparsers.add_parser(
        "pivots",
        help="Floor pivot points (classic/fibonacci) from the last bar: next-session levels, nearest support/resistance",
    )
    pivots_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    pivots_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    pivots_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    pivots_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    pivots_parser.add_argument("--method", choices=["classic", "fibonacci"], default="classic",
                               help="Pivot formula (default: classic)")
    pivots_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- sentdiv subcommand ---
    sentdiv_parser = subparsers.add_parser(
        "sentdiv",
        help="Sentiment vs price divergence: current state, streak, and forward returns after past divergences",
    )
    sentdiv_parser.add_argument("--data", required=True, help="Parquet file with sentiment and returns columns")
    sentdiv_parser.add_argument("--sentiment-col", default="sentiment", help="Sentiment column (default: sentiment)")
    sentdiv_parser.add_argument("--return-col", default="returns", help="Per-bar returns column (default: returns)")
    sentdiv_parser.add_argument("--window", type=int, default=10, help="Trend window (default: 10)")
    sentdiv_parser.add_argument("--horizon", type=int, default=5,
                                help="Bars of forward return to score each divergence (default: 5)")
    sentdiv_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- crsi subcommand ---
    crsi_parser = subparsers.add_parser(
        "crsi",
        help="Connors RSI (price RSI + streak RSI + return rank): mean-reversion zone and streak",
    )
    crsi_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    crsi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    crsi_parser.add_argument("--rsi-period", type=int, default=3, help="Price RSI lookback (default: 3)")
    crsi_parser.add_argument("--streak-period", type=int, default=2, help="Streak RSI lookback (default: 2)")
    crsi_parser.add_argument("--rank-period", type=int, default=100, help="Return percent-rank lookback (default: 100)")
    crsi_parser.add_argument("--overbought", type=float, default=90.0, help="Overbought level (default: 90)")
    crsi_parser.add_argument("--oversold", type=float, default=10.0, help="Oversold level (default: 10)")
    crsi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- stochrsi subcommand ---
    srsi_parser = subparsers.add_parser(
        "stochrsi",
        help="Stochastic RSI %%K/%%D: overbought/oversold zone, K/D crosses, zone-confirmed signals",
    )
    srsi_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    srsi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    srsi_parser.add_argument("--rsi-period", type=int, default=14, help="RSI lookback (default: 14)")
    srsi_parser.add_argument("--stoch-period", type=int, default=14, help="Stochastic lookback (default: 14)")
    srsi_parser.add_argument("--k", type=int, default=3, help="%%K smoothing (default: 3)")
    srsi_parser.add_argument("--d", type=int, default=3, help="%%D smoothing (default: 3)")
    srsi_parser.add_argument("--overbought", type=float, default=80.0, help="Overbought level (default: 80)")
    srsi_parser.add_argument("--oversold", type=float, default=20.0, help="Oversold level (default: 20)")
    srsi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- trix subcommand ---
    trix_parser = subparsers.add_parser(
        "trix",
        help="TRIX triple-smoothed momentum: value vs signal, zero-line and signal crosses",
    )
    trix_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    trix_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    trix_parser.add_argument("--period", type=int, default=15, help="Triple-EMA span (default: 15)")
    trix_parser.add_argument("--signal", type=int, default=9, help="Signal EMA span (default: 9)")
    trix_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- uo subcommand ---
    uo_parser = subparsers.add_parser(
        "uo",
        help="Ultimate Oscillator (7/14/28 buying pressure): zone, direction, time in extremes",
    )
    uo_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    uo_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    uo_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    uo_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    uo_parser.add_argument("--periods", type=int, nargs=3, default=[7, 14, 28],
                           metavar=("SHORT", "MED", "LONG"), help="Lookbacks (default: 7 14 28)")
    uo_parser.add_argument("--overbought", type=float, default=70.0, help="Overbought level (default: 70)")
    uo_parser.add_argument("--oversold", type=float, default=30.0, help="Oversold level (default: 30)")
    uo_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- fisher subcommand ---
    fisher_parser = subparsers.add_parser(
        "fisher",
        help="Ehlers Fisher Transform: extreme readings and latest trigger-line turn",
    )
    fisher_parser.add_argument("--data", required=True, help="Parquet file with high/low columns")
    fisher_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    fisher_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    fisher_parser.add_argument("--period", type=int, default=10, help="Range lookback (default: 10)")
    fisher_parser.add_argument("--extreme", type=float, default=1.5, help="|fisher| extreme level (default: 1.5)")
    fisher_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- ppo subcommand ---
    ppo_parser = subparsers.add_parser(
        "ppo",
        help="Percentage Price Oscillator (scale-free MACD): value, signal, histogram, crosses",
    )
    ppo_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    ppo_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    ppo_parser.add_argument("--fast", type=int, default=12, help="Fast EMA span (default: 12)")
    ppo_parser.add_argument("--slow", type=int, default=26, help="Slow EMA span (default: 26)")
    ppo_parser.add_argument("--signal", type=int, default=9, help="Signal EMA span (default: 9)")
    ppo_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- cmo subcommand ---
    cmo_parser = subparsers.add_parser(
        "cmo",
        help="Chande Momentum Oscillator: value, zone, streak and latest zero cross",
    )
    cmo_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    cmo_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    cmo_parser.add_argument("--period", type=int, default=14, help="Lookback in changes (default: 14)")
    cmo_parser.add_argument("--level", type=float, default=50.0, help="|cmo| overbought/oversold level (default: 50)")
    cmo_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- ao subcommand ---
    ao_parser = subparsers.add_parser(
        "ao",
        help="Awesome Oscillator: median-price momentum, bar color streak, zero cross, saucer setup",
    )
    ao_parser.add_argument("--data", required=True, help="Parquet file with high/low columns")
    ao_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    ao_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    ao_parser.add_argument("--fast", type=int, default=5, help="Fast SMA window (default: 5)")
    ao_parser.add_argument("--slow", type=int, default=34, help="Slow SMA window (default: 34)")
    ao_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- hma subcommand ---
    hma_parser = subparsers.add_parser(
        "hma",
        help="Hull Moving Average: low-lag trend direction, slope-flip age, price distance",
    )
    hma_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    hma_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    hma_parser.add_argument("--period", type=int, default=20, help="Base window (default: 20)")
    hma_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- coppock subcommand ---
    cop_parser = subparsers.add_parser(
        "coppock",
        help="Coppock Curve: long-horizon momentum, latest turn and below-zero buy / above-zero sell turns",
    )
    cop_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    cop_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    cop_parser.add_argument("--long-roc", type=int, default=14, help="Long ROC lookback (default: 14)")
    cop_parser.add_argument("--short-roc", type=int, default=11, help="Short ROC lookback (default: 11)")
    cop_parser.add_argument("--wma", type=int, default=10, help="WMA smoothing window (default: 10)")
    cop_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- kst subcommand ---
    kst_parser = subparsers.add_parser(
        "kst",
        help="Know Sure Thing: weighted multi-cycle ROC momentum, zero and signal crosses",
    )
    kst_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    kst_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    kst_parser.add_argument("--roc", type=int, nargs=4, default=[10, 15, 20, 30],
                            metavar="N", help="Four ROC lookbacks (default: 10 15 20 30)")
    kst_parser.add_argument("--sma", type=int, nargs=4, default=[10, 10, 10, 15],
                            metavar="N", help="Four ROC smoothing windows (default: 10 10 10 15)")
    kst_parser.add_argument("--signal", type=int, default=9, help="Signal SMA window (default: 9)")
    kst_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- massindex subcommand ---
    mi_parser = subparsers.add_parser(
        "massindex",
        help="Mass Index: range expansion and reversal-bulge detection (above setup, back below trigger)",
    )
    mi_parser.add_argument("--data", required=True, help="Parquet file with high/low columns")
    mi_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    mi_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    mi_parser.add_argument("--ema", type=int, default=9, help="EMA span (default: 9)")
    mi_parser.add_argument("--sum", type=int, default=25, help="Summation window (default: 25)")
    mi_parser.add_argument("--setup", type=float, default=27.0, help="Bulge setup level (default: 27)")
    mi_parser.add_argument("--trigger", type=float, default=26.5, help="Bulge trigger level (default: 26.5)")
    mi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- tsi subcommand ---
    tsi_parser = subparsers.add_parser(
        "tsi",
        help="True Strength Index: double-smoothed momentum, zero/signal crosses and extremes",
    )
    tsi_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    tsi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    tsi_parser.add_argument("--long", type=int, default=25, help="First EMA span (default: 25)")
    tsi_parser.add_argument("--short", type=int, default=13, help="Second EMA span (default: 13)")
    tsi_parser.add_argument("--signal", type=int, default=7, help="Signal EMA span (default: 7)")
    tsi_parser.add_argument("--extreme", type=float, default=25.0,
                            help="Overbought/oversold level (default: 25)")
    tsi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- dpo subcommand ---
    dpo_parser = subparsers.add_parser(
        "dpo",
        help="Detrended Price Oscillator: cycle position and estimated dominant cycle length",
    )
    dpo_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    dpo_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    dpo_parser.add_argument("--period", type=int, default=20, help="SMA window (default: 20)")
    dpo_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- force subcommand ---
    force_parser = subparsers.add_parser(
        "force",
        help="Elder Force Index: trend control and counter-trend pullback setups",
    )
    force_parser.add_argument("--data", required=True, help="Parquet file with close/volume columns")
    force_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    force_parser.add_argument("--volume-col", default="volume", help="Volume column (default: volume)")
    force_parser.add_argument("--short", type=int, default=2, help="Short EMA span (default: 2)")
    force_parser.add_argument("--long", type=int, default=13, help="Long EMA span (default: 13)")
    force_parser.add_argument("--trend", type=int, default=22, help="Price trend EMA span (default: 22)")
    force_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- emv subcommand ---
    emv_parser = subparsers.add_parser(
        "emv",
        help="Ease of Movement: price distance per unit volume, zero crosses and effort regime",
    )
    emv_parser.add_argument("--data", required=True, help="Parquet file with high/low/volume columns")
    emv_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    emv_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    emv_parser.add_argument("--volume-col", default="volume", help="Volume column (default: volume)")
    emv_parser.add_argument("--period", type=int, default=14, help="SMA window (default: 14)")
    emv_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- stc subcommand ---
    stc_parser = subparsers.add_parser(
        "stc",
        help="Schaff Trend Cycle: fast MACD-stochastic trend turns through 25/75",
    )
    stc_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    stc_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    stc_parser.add_argument("--fast", type=int, default=23, help="Fast EMA span (default: 23)")
    stc_parser.add_argument("--slow", type=int, default=50, help="Slow EMA span (default: 50)")
    stc_parser.add_argument("--cycle", type=int, default=10, help="Stochastic lookback (default: 10)")
    stc_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- chaikinosc subcommand ---
    co_parser = subparsers.add_parser(
        "chaikinosc",
        help="Chaikin Oscillator: A/D line momentum and price/volume divergence",
    )
    co_parser.add_argument("--data", required=True, help="Parquet file with high/low/close/volume columns")
    co_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    co_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    co_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    co_parser.add_argument("--volume-col", default="volume", help="Volume column (default: volume)")
    co_parser.add_argument("--fast", type=int, default=3, help="Fast EMA span (default: 3)")
    co_parser.add_argument("--slow", type=int, default=10, help="Slow EMA span (default: 10)")
    co_parser.add_argument("--lookback", type=int, default=20,
                           help="Bars for price vs A/D divergence check (default: 20)")
    co_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- klinger subcommand ---
    kl_parser = subparsers.add_parser(
        "klinger",
        help="Klinger Volume Oscillator: trend-signed volume force vs its signal line",
    )
    kl_parser.add_argument("--data", required=True, help="Parquet file with high/low/close/volume columns")
    kl_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    kl_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    kl_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    kl_parser.add_argument("--volume-col", default="volume", help="Volume column (default: volume)")
    kl_parser.add_argument("--fast", type=int, default=34, help="Fast EMA span (default: 34)")
    kl_parser.add_argument("--slow", type=int, default=55, help="Slow EMA span (default: 55)")
    kl_parser.add_argument("--signal", type=int, default=13, help="Signal EMA span (default: 13)")
    kl_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- rvgi subcommand ---
    rv_parser = subparsers.add_parser(
        "rvgi",
        help="Relative Vigor Index: close-open vs range conviction with signal line",
    )
    rv_parser.add_argument("--data", required=True, help="Parquet file with open/high/low/close columns")
    rv_parser.add_argument("--open-col", default="open", help="Open column (default: open)")
    rv_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    rv_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    rv_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    rv_parser.add_argument("--period", type=int, default=10, help="SMA window (default: 10)")
    rv_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- pvt subcommand ---
    pvt_parser = subparsers.add_parser(
        "pvt",
        help="Price Volume Trend: percent-weighted cumulative volume, slope and price divergence",
    )
    pvt_parser.add_argument("--data", required=True, help="Parquet file with close and volume columns")
    pvt_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    pvt_parser.add_argument("--volume-col", default="volume", help="Volume column (default: volume)")
    pvt_parser.add_argument("--lookback", type=int, default=20,
                            help="Bars for slope and price vs PVT divergence check (default: 20)")
    pvt_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- nvi subcommand ---
    nvi_parser = subparsers.add_parser(
        "nvi",
        help="Negative/Positive Volume Index: smart-money vs crowd trend against their EMAs",
    )
    nvi_parser.add_argument("--data", required=True, help="Parquet file with close and volume columns")
    nvi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    nvi_parser.add_argument("--volume-col", default="volume", help="Volume column (default: volume)")
    nvi_parser.add_argument("--signal", type=int, default=255, help="Signal EMA span (default: 255)")
    nvi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- qstick subcommand ---
    qs_parser = subparsers.add_parser(
        "qstick",
        help="Qstick: average candle body, buying vs selling pressure and zero crosses",
    )
    qs_parser.add_argument("--data", required=True, help="Parquet file with open and close columns")
    qs_parser.add_argument("--open-col", default="open", help="Open column (default: open)")
    qs_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    qs_parser.add_argument("--period", type=int, default=8, help="SMA window (default: 8)")
    qs_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- bop subcommand ---
    bop_parser = subparsers.add_parser(
        "bop",
        help="Balance of Power: bulls vs bears control of each bar, smoothed",
    )
    bop_parser.add_argument("--data", required=True, help="Parquet file with open/high/low/close columns")
    bop_parser.add_argument("--open-col", default="open", help="Open column (default: open)")
    bop_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    bop_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    bop_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    bop_parser.add_argument("--period", type=int, default=14, help="SMA window (default: 14)")
    bop_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- vhf subcommand ---
    vhf_parser = subparsers.add_parser(
        "vhf",
        help="Vertical Horizontal Filter: trending vs congested regime and its percentile",
    )
    vhf_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    vhf_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    vhf_parser.add_argument("--period", type=int, default=28, help="Lookback window (default: 28)")
    vhf_parser.add_argument("--trend-level", type=float, default=0.40,
                            help="VHF at or above this reads as trending (default: 0.40)")
    vhf_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- rwi subcommand ---
    rwi_parser = subparsers.add_parser(
        "rwi",
        help="Random Walk Index: is the up/down move bigger than a random walk would make",
    )
    rwi_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    rwi_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    rwi_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    rwi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    rwi_parser.add_argument("--period", type=int, default=14, help="Longest lookback (default: 14)")
    rwi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- smi subcommand ---
    smi_parser = subparsers.add_parser(
        "smi",
        help="Stochastic Momentum Index: close vs range midpoint, zones and signal crosses",
    )
    smi_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    smi_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    smi_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    smi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    smi_parser.add_argument("--period", type=int, default=10, help="High/low lookback (default: 10)")
    smi_parser.add_argument("--smooth1", type=int, default=3, help="First EMA span (default: 3)")
    smi_parser.add_argument("--smooth2", type=int, default=3, help="Second EMA span (default: 3)")
    smi_parser.add_argument("--signal", type=int, default=10, help="Signal EMA span (default: 10)")
    smi_parser.add_argument("--level", type=float, default=40.0,
                            help="Overbought/oversold level (default: 40)")
    smi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- mcginley subcommand ---
    mcg_parser = subparsers.add_parser(
        "mcginley",
        help="McGinley Dynamic: adaptive MA, price side, slope and cross recency",
    )
    mcg_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    mcg_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    mcg_parser.add_argument("--period", type=int, default=14, help="Smoothing constant (default: 14)")
    mcg_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- kroll subcommand ---
    kroll_parser = subparsers.add_parser(
        "kroll",
        help="Chande Kroll Stop: ATR trailing stops, bias and distance to the active stop",
    )
    kroll_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    kroll_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    kroll_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    kroll_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    kroll_parser.add_argument("--period", type=int, default=10, help="High/low and ATR window (default: 10)")
    kroll_parser.add_argument("--multiplier", type=float, default=1.0, help="ATR multiple (default: 1.0)")
    kroll_parser.add_argument("--stop-period", type=int, default=9, help="Second-pass window (default: 9)")
    kroll_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- impulse subcommand ---
    imp_parser = subparsers.add_parser(
        "impulse",
        help="Elder Impulse System: green/red/blue bar colour, streak and allowed trade side",
    )
    imp_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    imp_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    imp_parser.add_argument("--ema", type=int, default=13, help="Trend EMA span (default: 13)")
    imp_parser.add_argument("--fast", type=int, default=12, help="MACD fast span (default: 12)")
    imp_parser.add_argument("--slow", type=int, default=26, help="MACD slow span (default: 26)")
    imp_parser.add_argument("--signal", type=int, default=9, help="MACD signal span (default: 9)")
    imp_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- alligator subcommand ---
    gator_parser = subparsers.add_parser(
        "alligator",
        help="Williams Alligator: eating/sleeping state, line order and how long it has held",
    )
    gator_parser.add_argument("--data", required=True, help="Parquet file with high/low columns")
    gator_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    gator_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    gator_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- fractals subcommand ---
    frac_parser = subparsers.add_parser(
        "fractals",
        help="Williams Fractals: latest confirmed swing high/low and breakout status",
    )
    frac_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    frac_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    frac_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    frac_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    frac_parser.add_argument("--span", type=int, default=2, help="Bars on each side (default: 2)")
    frac_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- pgo subcommand ---
    pgo_parser = subparsers.add_parser(
        "pgo",
        help="Pretty Good Oscillator: ATR-scaled distance from SMA and +/-3 entry / zero exit state",
    )
    pgo_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    pgo_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    pgo_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    pgo_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    pgo_parser.add_argument("--period", type=int, default=14, help="SMA/ATR period (default: 14)")
    pgo_parser.add_argument("--threshold", type=float, default=3.0, help="Entry level (default: 3.0)")
    pgo_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- gapo subcommand ---
    gapo_parser = subparsers.add_parser(
        "gapo",
        help="Gopalakrishnan Range Index: log range per period vs its own history (erratic/quiet)",
    )
    gapo_parser.add_argument("--data", required=True, help="Parquet file with high/low columns")
    gapo_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    gapo_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    gapo_parser.add_argument("--period", type=int, default=5, help="Lookback (default: 5)")
    gapo_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- zlema subcommand ---
    zlema_parser = subparsers.add_parser(
        "zlema",
        help="Zero-Lag EMA: price side, slope and bars since price crossed the de-lagged average",
    )
    zlema_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    zlema_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    zlema_parser.add_argument("--period", type=int, default=20, help="EMA span (default: 20)")
    zlema_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- tema subcommand ---
    tema_parser = subparsers.add_parser(
        "tema",
        help="TEMA vs EMA momentum (with DEMA): trend side, lead and bars since the last cross",
    )
    tema_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    tema_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    tema_parser.add_argument("--period", type=int, default=20, help="EMA span (default: 20)")
    tema_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- wad subcommand ---
    wad_parser = subparsers.add_parser(
        "wad",
        help="Williams Accumulation/Distribution: window trend and price/WAD divergence",
    )
    wad_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    wad_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    wad_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    wad_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    wad_parser.add_argument("--window", type=int, default=20, help="Divergence window (default: 20)")
    wad_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- safezone subcommand ---
    safezone_parser = subparsers.add_parser(
        "safezone",
        help="Elder SafeZone stops: penetration-based long/short stop levels, distance and breaches",
    )
    safezone_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    safezone_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    safezone_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    safezone_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    safezone_parser.add_argument("--lookback", type=int, default=10, help="Penetration window (default: 10)")
    safezone_parser.add_argument("--mult", type=float, default=2.0, help="Penetration multiple (default: 2.0)")
    safezone_parser.add_argument("--hold", type=int, default=3, help="Ratchet bars (default: 3)")
    safezone_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- vidya subcommand ---
    vidya_parser = subparsers.add_parser(
        "vidya",
        help="Chande VIDYA: CMO-adaptive average, trend strength, price side and cross recency",
    )
    vidya_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    vidya_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    vidya_parser.add_argument("--period", type=int, default=20, help="Base EMA period (default: 20)")
    vidya_parser.add_argument("--cmo-period", type=int, default=9, help="CMO window (default: 9)")
    vidya_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- ift-rsi subcommand ---
    iftrsi_parser = subparsers.add_parser(
        "ift-rsi",
        help="Inverse Fisher RSI: -1..+1 oscillator with Ehlers -0.5 buy / +0.5 sell crosses",
    )
    iftrsi_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    iftrsi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    iftrsi_parser.add_argument("--period", type=int, default=5, help="RSI period (default: 5)")
    iftrsi_parser.add_argument("--smooth", type=int, default=9, help="WMA smoothing (default: 9)")
    iftrsi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- demarker subcommand ---
    demarker_parser = subparsers.add_parser(
        "demarker",
        help="DeMarker: 0..1 exhaustion oscillator with 0.3/0.7 zones and zone-exit signals",
    )
    demarker_parser.add_argument("--data", required=True, help="Parquet file with high/low columns")
    demarker_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    demarker_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    demarker_parser.add_argument("--period", type=int, default=14, help="Averaging window (default: 14)")
    demarker_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- laguerre-rsi subcommand ---
    lrsi_parser = subparsers.add_parser(
        "laguerre-rsi",
        help="Ehlers Laguerre RSI: low-lag 0..1 oscillator with 0.2 buy / 0.8 sell crosses",
    )
    lrsi_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    lrsi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    lrsi_parser.add_argument("--gamma", type=float, default=0.5, help="Damping in [0, 1) (default: 0.5)")
    lrsi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- alma subcommand ---
    alma_parser = subparsers.add_parser(
        "alma",
        help="Arnaud Legoux MA: Gaussian-weighted average, price side, slope and cross recency",
    )
    alma_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    alma_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    alma_parser.add_argument("--window", type=int, default=9, help="Window length (default: 9)")
    alma_parser.add_argument("--offset", type=float, default=0.85, help="Gaussian peak in [0, 1] (default: 0.85)")
    alma_parser.add_argument("--sigma", type=float, default=6.0, help="Gaussian width divisor (default: 6)")
    alma_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- tii subcommand ---
    tii_parser = subparsers.add_parser(
        "tii",
        help="Trend Intensity Index: 0..100 share of closes above their SMA, 20/80 trend zones",
    )
    tii_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    tii_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    tii_parser.add_argument("--period", type=int, default=60, help="SMA period (default: 60)")
    tii_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- heikin-ashi subcommand ---
    ha_parser = subparsers.add_parser(
        "heikin-ashi",
        help="Heikin-Ashi candles: color streak, wickless strong bars and indecision",
    )
    ha_parser.add_argument("--data", required=True, help="Parquet file with OHLC columns")
    ha_parser.add_argument("--open-col", default="open", help="Open column (default: open)")
    ha_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    ha_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    ha_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    ha_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- frama subcommand ---
    frama_parser = subparsers.add_parser(
        "frama",
        help="Fractal Adaptive MA: fractal dimension, adaptive speed, price side and cross recency",
    )
    frama_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    frama_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    frama_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    frama_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    frama_parser.add_argument("--period", type=int, default=16, help="Even lookback (default: 16)")
    frama_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- rvi subcommand ---
    rvi_parser = subparsers.add_parser(
        "rvi",
        help="Dorsey Relative Volatility Index: volatility on up vs down days, zone and 50-line streak",
    )
    rvi_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    rvi_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    rvi_parser.add_argument("--std-period", type=int, default=10, help="Std-dev window (default: 10)")
    rvi_parser.add_argument("--period", type=int, default=14, help="Wilder smoothing (default: 14)")
    rvi_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- chaikin-vol subcommand ---
    cvol_parser = subparsers.add_parser(
        "chaikin-vol",
        help="Chaikin Volatility: rate of change of the smoothed high-low range, percentile, spikes",
    )
    cvol_parser.add_argument("--data", required=True, help="Parquet file with high/low columns")
    cvol_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    cvol_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    cvol_parser.add_argument("--ema-period", type=int, default=10, help="Range EMA span (default: 10)")
    cvol_parser.add_argument("--roc-period", type=int, default=10, help="ROC lookback (default: 10)")
    cvol_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- linreg subcommand ---
    lr_parser = subparsers.add_parser(
        "linreg",
        help="Rolling linear regression channel: slope, R^2 trend quality, channel position (z)",
    )
    lr_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    lr_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    lr_parser.add_argument("--period", type=int, default=50, help="Fit window (default: 50)")
    lr_parser.add_argument("--width", type=float, default=2.0,
                           help="Channel half-width in residual sigmas (default: 2.0)")
    lr_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- cog subcommand ---
    cog_parser = subparsers.add_parser(
        "cog",
        help="Ehlers Center of Gravity: oscillator side, signal crosses and cross recency",
    )
    cog_parser.add_argument("--data", required=True, help="Parquet file with a close column")
    cog_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    cog_parser.add_argument("--period", type=int, default=10, help="Window length (default: 10)")
    cog_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- confluence subcommand ---
    conf_parser = subparsers.add_parser(
        "confluence",
        help="Multi-indicator vote: MACD/Aroon/Vortex/Supertrend trend, RSI, MFI/CMF flow, chop-gated",
    )
    conf_parser.add_argument("--data", required=True, help="Parquet file with high/low/close[/volume] columns")
    conf_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    conf_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    conf_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    conf_parser.add_argument("--volume-col", default="volume",
                             help="Volume column; volume votes are skipped if it is absent (default: volume)")
    conf_parser.add_argument("--threshold", type=float, default=0.3,
                             help="|score| at or above this reads bullish/bearish (default: 0.3)")
    conf_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- ichimoku subcommand ---
    ichimoku_parser = subparsers.add_parser(
        "ichimoku",
        help="Ichimoku cloud: price vs cloud, cloud color now/ahead, TK cross, chikou confirmation, bias",
    )
    ichimoku_parser.add_argument("--data", required=True, help="Parquet file with high/low/close columns")
    ichimoku_parser.add_argument("--high-col", default="high", help="High column (default: high)")
    ichimoku_parser.add_argument("--low-col", default="low", help="Low column (default: low)")
    ichimoku_parser.add_argument("--close-col", default="close", help="Close column (default: close)")
    ichimoku_parser.add_argument("--tenkan", type=int, default=9, help="Conversion line window (default: 9)")
    ichimoku_parser.add_argument("--kijun", type=int, default=26, help="Base line window (default: 26)")
    ichimoku_parser.add_argument("--senkou", type=int, default=52, help="Leading span B window (default: 52)")
    ichimoku_parser.add_argument("--displacement", type=int, default=26, help="Cloud projection bars (default: 26)")
    ichimoku_parser.add_argument("--json", action="store_true", help="Output results as JSON")

    # --- pbo subcommand ---
    pbo_parser = subparsers.add_parser(
        "pbo",
        help="Probability of backtest overfitting (CSCV) across strategy variants",
    )
    pbo_parser.add_argument(
        "--data", required=True,
        help="Parquet file with one returns column per strategy variant",
    )
    pbo_parser.add_argument(
        "--columns", default=None,
        help="Comma-separated variant columns (default: every numeric column)",
    )
    pbo_parser.add_argument(
        "--blocks", type=int, default=16,
        help="Even number of time blocks for CSCV (default: 16)",
    )
    pbo_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )


    # --- compare subcommand ---
    compare_parser = subparsers.add_parser(
        "compare",
        help="Side-by-side equity curve leaderboard for several strategy return columns",
    )
    compare_parser.add_argument(
        "--data", required=True, help="Path to parquet file with one returns column per strategy"
    )
    compare_parser.add_argument(
        "--columns", default=None,
        help="Comma-separated strategy columns (default: every numeric column except date)",
    )
    compare_parser.add_argument(
        "--sort-by",
        choices=["sharpe", "cagr", "calmar", "total_return", "max_drawdown"],
        default="sharpe",
        help="Ranking metric, best first (default: sharpe)",
    )
    compare_parser.add_argument(
        "--periods-per-year", type=int, default=252,
        help="Periods per year for annualization (default: 252)",
    )
    compare_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    # --- taildep subcommand ---
    taildep_parser = subparsers.add_parser(
        "taildep",
        help="Pairwise tail dependence: how often assets crash (or rally) "
             "together beyond what their correlation suggests",
    )
    taildep_parser.add_argument(
        "--features", help="Path to features parquet (default: gold/features.parquet)"
    )
    taildep_parser.add_argument(
        "--quantile", type=float, default=0.95,
        help="Tail quantile; 0.95 means the worst/best 5%% of days (default: 0.95)",
    )
    taildep_parser.add_argument(
        "--top", type=int, default=10,
        help="Number of pairs to show, ranked by lower tail dependence (default: 10)",
    )
    taildep_parser.add_argument(
        "--return-col", default="return_1d",
        help="Column name for returns (default: return_1d)",
    )
    taildep_parser.add_argument(
        "--asset-col",
        help="Column name for assets (default: asset_id, falling back to ticker)",
    )
    taildep_parser.add_argument(
        "--date-col", default="date", help="Column name for dates (default: date)"
    )
    taildep_parser.add_argument(
        "--json", action="store_true", help="Output results as JSON"
    )

    return parser


def _minimum_variance_weights(cov, long_only: bool = False):
    """Solve for the unconstrained minimum-variance portfolio weights.

    Args:
        cov: N x N covariance matrix.
        long_only: If True, clip negative weights to zero and renormalize.

    Returns:
        Length-N array of weights summing to 1, or None if the covariance is
        singular enough that no weight vector can be recovered.
    """
    import numpy as np

    ones = np.ones(cov.shape[0])
    try:
        raw = np.linalg.solve(cov, ones)
    except np.linalg.LinAlgError:
        raw = np.linalg.pinv(cov) @ ones

    total = raw.sum()
    if not np.isfinite(total) or abs(total) < 1e-12:
        return None
    weights = raw / total

    if long_only:
        weights = np.clip(weights, 0.0, None)
        positive = weights.sum()
        if positive <= 0:
            return None
        weights = weights / positive

    return weights


def _weight_profile(weights, annualized_vol: float) -> dict:
    """Summarize a weight vector's leverage and concentration."""
    import numpy as np

    if weights is None:
        return {
            "solvable": False,
            "gross_leverage": None,
            "max_weight": None,
            "min_weight": None,
            "short_count": None,
            "portfolio_volatility": None,
        }
    return {
        "solvable": True,
        "gross_leverage": float(np.abs(weights).sum()),
        "max_weight": float(weights.max()),
        "min_weight": float(weights.min()),
        "short_count": int((weights < 0).sum()),
        "portfolio_volatility": annualized_vol,
    }


def _load_lot_trades(args: argparse.Namespace, df) -> list:
    """Convert a trade history frame into ordered trade dicts for the tracker.

    Args:
        args: Parsed CLI arguments carrying the column name overrides.
        df: Trade history frame, already checked for the required columns.

    Returns:
        Trades sorted oldest first, each shaped for TaxLotTracker.
    """
    has_commission = args.commission_col in df.columns
    trades = []
    for row in df.sort(args.date_col).iter_rows(named=True):
        commission = row.get(args.commission_col) if has_commission else None
        trades.append(
            {
                "date": row[args.date_col],
                "symbol": str(row[args.symbol_col]),
                "side": str(row[args.side_col]).lower(),
                "quantity": float(row[args.quantity_col]),
                "price": float(row[args.price_col]),
                "commission": float(commission) if commission is not None else 0.0,
            }
        )
    return trades


def cmd_lots(args: argparse.Namespace) -> int:
    """Match a trade history to tax lots and report realized P&L.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code, 0 on success.
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.tax_lots import (
        InsufficientLotsError,
        TaxLotTracker,
        compare_methods,
        find_harvestable_lots,
    )

    settings = Settings()

    if args.trades:
        trades_path = Path(args.trades)
    else:
        trades_path = Path(settings.data.gold_dir) / "trade_history.parquet"

    if not trades_path.exists():
        print(f"Error: Trade history file not found: {trades_path}")
        print("Expected columns: [date, symbol, side, quantity, price]")
        return 1

    if args.min_loss < 0:
        print(f"Error: --min-loss must be non-negative, got {args.min_loss}")
        return 1

    if args.harvest and not args.prices:
        print("Error: --harvest needs --prices to mark open lots to market")
        return 1

    try:
        df = pl.read_parquet(trades_path)
    except Exception as e:
        print(f"Error reading trade history file: {e}")
        return 1

    required = (
        args.date_col,
        args.symbol_col,
        args.side_col,
        args.quantity_col,
        args.price_col,
    )
    for column in required:
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in trade history file")
            print(f"Available columns: {df.columns}")
            return 1

    df = df.drop_nulls(list(required))
    if args.symbol:
        df = df.filter(pl.col(args.symbol_col) == args.symbol)
        if df.is_empty():
            print(f"Error: No trades found for symbol {args.symbol}")
            return 1

    if df.is_empty():
        print("Error: Trade history has no complete rows")
        return 1

    trades = _load_lot_trades(args, df)

    unknown = sorted({t["side"] for t in trades} - {"buy", "sell"})
    if unknown:
        print(f"Error: Unknown trade sides in history: {', '.join(unknown)}")
        print("Expected 'buy' or 'sell'")
        return 1

    prices = {}
    if args.prices:
        prices_path = Path(args.prices)
        if not prices_path.exists():
            print(f"Error: Prices file not found: {prices_path}")
            return 1
        try:
            prices_df = pl.read_parquet(prices_path)
        except Exception as e:
            print(f"Error reading prices file: {e}")
            return 1
        if args.symbol_col not in prices_df.columns or "price" not in prices_df.columns:
            print(f"Error: Prices file needs columns [{args.symbol_col}, price]")
            return 1
        prices = {
            str(row[args.symbol_col]): float(row["price"])
            for row in prices_df.drop_nulls([args.symbol_col, "price"]).iter_rows(
                named=True
            )
        }

    try:
        if args.compare:
            comparison = compare_methods(trades)
            payload = {
                "trades": len(trades),
                "method_comparison": {
                    method: {
                        "realized_pnl": summary.realized_pnl,
                        "short_term_pnl": summary.short_term_pnl,
                        "long_term_pnl": summary.long_term_pnl,
                    }
                    for method, summary in comparison.items()
                },
            }
            if args.json:
                print(json_module.dumps(payload, indent=2, default=float))
            else:
                print("\n=== Tax Lot Method Comparison ===\n")
                print(f"Trades replayed: {len(trades):,}\n")
                header = f"  {'Method':<10}{'Realized':>14}{'Short Term':>14}{'Long Term':>14}"
                print(header)
                print(f"  {'-' * 50}")
                for method, values in payload["method_comparison"].items():
                    print(
                        f"  {method:<10}"
                        f"{values['realized_pnl']:>14,.2f}"
                        f"{values['short_term_pnl']:>14,.2f}"
                        f"{values['long_term_pnl']:>14,.2f}"
                    )
                print()
                print("Lower realized P&L defers tax, it does not avoid it; the")
                print("deferred gain stays in the basis of the lots still open.")
                print()
            return 0

        tracker = TaxLotTracker(method=args.method)
        for trade in trades:
            handler = tracker.buy if trade["side"] == "buy" else tracker.sell
            handler(
                trade["symbol"],
                trade["quantity"],
                trade["price"],
                trade["date"],
                trade["commission"],
            )

        summary = tracker.summarize()
        payload = {
            "method": tracker.method,
            "trades": len(trades),
            "sale_count": summary.sale_count,
            "quantity_sold": summary.quantity_sold,
            "total_proceeds": summary.total_proceeds,
            "total_cost_basis": summary.total_cost_basis,
            "realized_pnl": summary.realized_pnl,
            "short_term_pnl": summary.short_term_pnl,
            "long_term_pnl": summary.long_term_pnl,
            "realized_gains": summary.realized_gains,
            "realized_losses": summary.realized_losses,
            "avg_holding_days": summary.avg_holding_days,
            "open_lots": len(tracker.open_lots()),
        }
        if prices:
            payload["unrealized_pnl"] = tracker.unrealized_pnl(prices)

        harvestable = []
        if args.harvest:
            harvestable = find_harvestable_lots(tracker, prices, args.min_loss)
            payload["harvestable_lots"] = [
                {
                    "symbol": lot.symbol,
                    "quantity": lot.quantity,
                    "cost_per_share": lot.cost_per_share,
                    "acquired": str(lot.acquired),
                    "unrealized_loss": (prices[lot.symbol] - lot.cost_per_share)
                    * lot.quantity,
                }
                for lot in harvestable[: args.top]
            ]

        if args.json:
            print(json_module.dumps(payload, indent=2, default=float))
        else:
            print(f"\n=== Tax Lots ({tracker.method.upper()}) ===\n")
            print(f"Trades Processed:    {payload['trades']:>12,}")
            print(f"Lot Disposals:       {payload['sale_count']:>12,}")
            print(f"Shares Sold:         {payload['quantity_sold']:>12,.0f}")
            print(f"Proceeds:            {payload['total_proceeds']:>12,.2f}")
            print(f"Cost Basis:          {payload['total_cost_basis']:>12,.2f}")
            print(f"Realized P&L:        {payload['realized_pnl']:>12,.2f}")
            print(f"  Short Term:        {payload['short_term_pnl']:>12,.2f}")
            print(f"  Long Term:         {payload['long_term_pnl']:>12,.2f}")
            print(f"Gains:               {payload['realized_gains']:>12,.2f}")
            print(f"Losses:              {payload['realized_losses']:>12,.2f}")
            print(f"Avg Holding (days):  {payload['avg_holding_days']:>12,.1f}")
            print(f"Open Lots:           {payload['open_lots']:>12,}")
            if "unrealized_pnl" in payload:
                print(f"Unrealized P&L:      {payload['unrealized_pnl']:>12,.2f}")

            if args.harvest:
                print()
                if harvestable:
                    print(f"Harvestable lots (largest loss first, top {args.top}):")
                    for entry in payload["harvestable_lots"]:
                        print(
                            f"  {entry['symbol']:<10}"
                            f"{entry['quantity']:>10,.0f} sh"
                            f"  @ {entry['cost_per_share']:>10,.2f}"
                            f"  acquired {entry['acquired']}"
                            f"  loss {entry['unrealized_loss']:>12,.2f}"
                        )
                else:
                    print("No open lots are sitting at a loss above the threshold.")
            print()
            print("Holding periods split at 365 days. Wash sale rules are not")
            print("applied, so a repurchase inside 30 days is not disallowed here.")
            print()

    except InsufficientLotsError as e:
        print(f"Error: {e}")
        return 1
    except Exception as e:
        print(f"Error analyzing tax lots: {e}")
        return 1

    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    """Handle the ingest subcommand for data collection.

    Ingests data from configured sources: Reddit posts, equity market OHLCV,
    and cryptocurrency data via CCXT.

    Args:
        args: Parsed command-line arguments including source flags and date range.

    Returns:
        Exit code (0 for success).
    """
    from imst_quant.config.settings import Settings

    settings = Settings()
    raw_dir = Path(settings.data.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    ingest_all = args.all
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=90)
    start_date = args.start or start_dt.strftime("%Y-%m-%d")
    end_date = args.end or end_dt.strftime("%Y-%m-%d")

    if args.reddit or ingest_all:
        print("Ingesting Reddit posts...")
        try:
            from imst_quant.ingestion.reddit import main as reddit_main

            # Temporarily override sys.argv for the script
            old_argv = sys.argv
            sys.argv = ["ingest_reddit", f"--limit={args.limit}"]
            try:
                reddit_main()
            finally:
                sys.argv = old_argv
        except Exception as e:
            logger.error("reddit_ingestion_failed", error=str(e))
            print(f"Warning: Reddit ingestion failed: {e}")

    if args.market or ingest_all:
        print("Ingesting equity market data...")
        try:
            from imst_quant.features.builder import RELATED_STOCKS
            from imst_quant.ingestion.market import ingest_equity_ohlcv

            # The related_return_* features need the peers' prices as well.
            peers = [
                r for t in settings.market.equity_tickers for r in RELATED_STOCKS.get(t, [])
            ]
            df = ingest_equity_ohlcv(
                list(dict.fromkeys([*settings.market.equity_tickers, *peers])),
                start_date,
                end_date,
                raw_dir,
            )
            print(f"  Equity: {len(df)} rows ingested")
        except Exception as e:
            logger.error("market_ingestion_failed", error=str(e))
            print(f"Warning: Market ingestion failed: {e}")

    if args.crypto or ingest_all:
        print("Ingesting crypto market data...")
        try:
            from imst_quant.ingestion.crypto import ingest_crypto_ohlcv

            df = ingest_crypto_ohlcv(
                "binance",
                settings.market.crypto_pairs,
                since_days=min(90, (end_dt - start_dt).days),
                output_dir=raw_dir,
            )
            print(f"  Crypto: {len(df)} rows ingested")
        except Exception as e:
            logger.error("crypto_ingestion_failed", error=str(e))
            print(f"Warning: Crypto ingestion failed: {e}")

    print("Ingestion complete.")
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    """Handle the process subcommand for medallion architecture pipeline.

    Processes data through Raw -> Bronze -> Silver -> Gold layers with
    normalization, entity linking, and feature engineering.

    Args:
        args: Parsed command-line arguments including processing stage flags.

    Returns:
        Exit code (0 for success).
    """
    from imst_quant.config.settings import Settings

    settings = Settings()
    raw_dir = Path(settings.data.raw_dir)
    bronze_dir = Path(settings.data.bronze_dir)
    silver_dir = Path(settings.data.silver_dir)
    gold_dir = Path(settings.data.gold_dir)
    sentiment_path = Path(settings.data.sentiment_dir) / "sentiment_aggregates.parquet"

    process_all = args.all

    if args.raw_to_bronze or process_all:
        print("Converting raw to bronze...")
        try:
            from imst_quant.storage.bronze import raw_to_bronze_market, raw_to_bronze_reddit

            if raw_dir.exists():
                raw_to_bronze_reddit(raw_dir, bronze_dir, date=args.date)
                raw_to_bronze_market(raw_dir, bronze_dir)
                print("  Raw -> Bronze complete")
            else:
                print("  Warning: raw_dir does not exist, skipping")
        except Exception as e:
            logger.error("raw_to_bronze_failed", error=str(e))
            print(f"Warning: Raw to bronze failed: {e}")

    if args.bronze_to_silver or process_all:
        print("Converting bronze to silver...")
        try:
            from imst_quant.storage.silver import bronze_to_silver_reddit

            bronze_to_silver_reddit(bronze_dir, silver_dir, date=args.date)
            print("  Bronze -> Silver complete")
        except Exception as e:
            logger.error("bronze_to_silver_failed", error=str(e))
            print(f"Warning: Bronze to silver failed: {e}")

    if args.build_features or process_all:
        print("Building gold feature vectors...")
        try:
            from imst_quant.features import build_daily_features

            output_path = gold_dir / "features.parquet"
            features = build_daily_features(
                bronze_dir,
                sentiment_path,
                output_path,
                assets=settings.market.equity_tickers,
            )
            if features.is_empty():
                print("  Warning: no bronze market data, features not written")
            else:
                print(f"  {len(features)} feature rows written to {output_path}")
        except Exception as e:
            logger.error("build_features_failed", error=str(e))
            print(f"Warning: Feature building failed: {e}")

    print("Processing complete.")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    """Handle the analyze subcommand for sentiment, influence, and credibility.

    Runs analysis pipelines including TextBlob or FinBERT sentiment, GNN influence modeling,
    and user credibility profiling.

    Args:
        args: Parsed command-line arguments including analysis type and date filters.

    Returns:
        Exit code (0 for success, 1 for missing required arguments).
    """
    from imst_quant.config.settings import Settings

    settings = Settings()
    silver_dir = Path(settings.data.silver_dir)
    sentiment_dir = Path(settings.data.sentiment_dir)
    influence_dir = Path(settings.data.influence_dir)

    if args.sentiment:
        print("Running sentiment analysis...")
        try:
            from imst_quant.sentiment.pipeline import silver_to_sentiment

            output_path = sentiment_dir / "sentiment_aggregates.parquet"
            silver_to_sentiment(
                silver_dir,
                output_path,
                date=args.date,
                influence_dir=influence_dir,
                model=args.sentiment_model,
            )
            print(f"  Sentiment aggregates written to {output_path}")
        except Exception as e:
            logger.error("sentiment_analysis_failed", error=str(e))
            print(f"Warning: Sentiment analysis failed: {e}")

    if args.influence:
        if not args.year or not args.month:
            print("Error: --year and --month are required for influence analysis")
            return 1

        print(f"Training GNN influence model for {args.year}-{args.month:02d}...")
        try:
            from imst_quant.influence.pipeline import run_influence_month

            result = run_influence_month(
                silver_dir,
                influence_dir,
                args.year,
                args.month,
                min_interactions=50,
            )
            if result:
                print("  Influence model trained successfully")
            else:
                print("  Skipped (insufficient data)")
        except Exception as e:
            logger.error("influence_analysis_failed", error=str(e))
            print(f"Warning: Influence analysis failed: {e}")

    if args.credibility:
        print("Running credibility profiling...")
        try:
            from imst_quant.credibility.pipeline import run_credibility_pipeline

            credibility_dir = Path(settings.data.credibility_dir)
            risk = run_credibility_pipeline(silver_dir, credibility_dir, date=args.date)
            if risk.is_empty():
                print("  Skipped (no silver posts linked to an asset)")
            else:
                print(f"  {'Asset':<10} {'Authors':>8} {'Brigade':>8} {'Risk':>6}")
                for asset, authors, brigade, score in risk.head(10).iter_rows():
                    print(f"  {asset:<10} {authors:>8} {brigade:>8} {score:>6.2f}")
                print(f"  Scores written to {credibility_dir}")
        except Exception as e:
            logger.error("credibility_analysis_failed", error=str(e))
            print(f"Warning: Credibility profiling failed: {e}")

    print("Analysis complete.")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    """Handle the backtest subcommand for model training and evaluation.

    Trains forecasting models (LSTM, CNN, Transformer, LightGBM) on feature
    vectors and runs historical backtests with configurable transaction costs.

    Args:
        args: Parsed command-line arguments including model type, epochs, and flags.

    Returns:
        Exit code (0 for success, 1 for missing features or training failure).
    """
    from imst_quant.config.settings import Settings

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)
    features_path = gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        print("Run 'imst process --build-features' first.")
        return 1

    predictions_path = gold_dir / f"{args.model}_predictions.parquet"
    model_path = gold_dir / (
        "lightgbm_model.txt" if args.model == "lightgbm" else f"{args.model}_model.pt"
    )

    if args.model == "ensemble":
        if args.train_only:
            print("Error: the ensemble has no model of its own to train")
            return 1
        from imst_quant.models.out_of_sample import average_predictions

        members = [
            p
            for m in ("lstm", "cnn", "transformer", "lightgbm")
            if (p := gold_dir / f"{m}_predictions.parquet").exists()
        ]
        if len(members) < 2:
            print(f"Error: The ensemble needs saved forecasts from two models, found {len(members)}")
            print("Run 'imst backtest --model <name>' for each member first.")
            return 1
        combined = average_predictions(members)
        if combined.is_empty():
            print("Error: The saved forecasts have no dates in common")
            return 1
        combined.write_parquet(predictions_path)
        print(f"Ensemble of {', '.join(p.stem.removesuffix('_predictions') for p in members)}")
    elif not args.backtest_only:
        print(f"Training {args.model.upper()} forecaster...")
        try:
            if args.train_only:
                # Nothing is held out: this is the model to deploy.
                if args.model == "lightgbm":
                    from imst_quant.models.lightgbm_model import train_lightgbm

                    if train_lightgbm(features_path, output_path=model_path) is None:
                        raise RuntimeError("lightgbm is not installed")
                else:
                    from imst_quant.models.train import train_forecaster

                    train_forecaster(
                        features_path=features_path,
                        model_type=args.model,
                        output_path=model_path,
                        window=args.window,
                        epochs=args.epochs,
                    )
            else:
                from imst_quant.models.out_of_sample import out_of_sample_predictions

                out_of_sample_predictions(
                    features_path,
                    model_type=args.model,
                    window=args.window,
                    epochs=args.epochs,
                    test_fraction=args.test_fraction,
                    model_path=model_path,
                ).write_parquet(predictions_path)
                print(f"  Forecasts saved to {predictions_path}")
            print(f"  Model saved to {model_path}")
        except Exception as e:
            logger.error("training_failed", error=str(e))
            print(f"Warning: Training failed: {e}")
            return 1

    if not args.train_only:
        if not predictions_path.exists():
            print(f"Error: No saved forecasts at {predictions_path}")
            print(f"Run 'imst backtest --model {args.model}' first.")
            return 1
        print("Running backtest...")
        try:
            import polars as pl

            from imst_quant.trading.backtest import run_backtest

            predictions = pl.read_parquet(predictions_path)
            results = run_backtest(
                features_path=features_path,
                predictions=predictions,
                transaction_cost=args.transaction_cost,
            )
            print("\n--- Backtest Results ---")
            print(
                f"  Out of sample: {predictions['date'].min()} to "
                f"{predictions['date'].max()} ({results['days']} days)"
            )
            print(f"  Hit Rate:     {results['hit_rate']:.2%}")
            print(f"  Total PnL:    {results['total_pnl']:.4f}")
            print(f"  Sharpe Ratio: {results['sharpe']:.4f}")
            print(f"  Total Trades: {results['trades']}")
        except Exception as e:
            logger.error("backtest_failed", error=str(e))
            print(f"Warning: Backtest failed: {e}")
            return 1

    print("\nBacktest complete.")
    return 0


def cmd_portfolio(args: argparse.Namespace) -> int:
    """Handle the portfolio subcommand for risk metrics analysis.

    Calculates and displays comprehensive portfolio risk metrics including
    Sharpe ratio, Sortino ratio, max drawdown, VaR, and Calmar ratio.

    Args:
        args: Parsed command-line arguments including features path and filters.

    Returns:
        Exit code (0 for success, 1 for missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.risk_metrics import calculate_all_metrics

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)

    features_path = Path(args.features) if args.features else gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        print("Run 'imst process --build-features' first.")
        return 1

    df = pl.read_parquet(features_path)

    if "return_1d" not in df.columns:
        print("Error: Features file must contain 'return_1d' column")
        return 1

    # Filter by asset if specified
    if args.asset:
        if "asset_id" in df.columns:
            df = df.filter(pl.col("asset_id") == args.asset)
        elif "ticker" in df.columns:
            df = df.filter(pl.col("ticker") == args.asset)

        if df.height == 0:
            print(f"Error: No data found for asset '{args.asset}'")
            return 1

    returns = df["return_1d"].drop_nulls()

    if returns.len() == 0:
        print("Error: No valid return data found")
        return 1

    metrics = calculate_all_metrics(
        returns,
        risk_free_rate=args.risk_free_rate,
        var_confidence=args.var_confidence,
    )

    if args.json:
        print(json_module.dumps(metrics, indent=2))
    else:
        print("\n=== Portfolio Risk Metrics ===\n")
        print(f"Data points:        {returns.len()}")
        if args.asset:
            print(f"Asset:              {args.asset}")
        print()
        print(f"Total Return:       {metrics['total_return']:+.2%}")
        print(f"Annualized Return:  {metrics['annualized_return']:+.2%}")
        print(f"Volatility (Ann.):  {metrics['volatility']:.2%}")
        print()
        print(f"Sharpe Ratio:       {metrics['sharpe']:.4f}")
        print(f"Sortino Ratio:      {metrics['sortino']:.4f}")
        print(f"Calmar Ratio:       {metrics['calmar']:.4f}")
        print()
        print(f"Max Drawdown:       {metrics['max_drawdown']:.2%}")
        print(f"VaR ({args.var_confidence:.0%}):          {metrics['var']:.2%}")
        print()

    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """Handle the status subcommand for pipeline overview.

    Displays data layer statistics (file counts, sizes) and environment
    configuration status.

    Args:
        args: Parsed command-line arguments (currently unused).

    Returns:
        Exit code (0 for success).
    """
    from imst_quant.config.settings import Settings

    settings = Settings()

    print("\n=== IMST-Quant Pipeline Status ===\n")

    data_layers = [
        ("Raw", settings.data.raw_dir),
        ("Bronze", settings.data.bronze_dir),
        ("Silver", settings.data.silver_dir),
        ("Sentiment", settings.data.sentiment_dir),
        ("Influence", settings.data.influence_dir),
        ("Gold", settings.data.gold_dir),
    ]

    for name, path in data_layers:
        path = Path(path)
        if path.exists():
            files = list(path.rglob("*"))
            parquet_files = [f for f in files if f.suffix == ".parquet"]
            json_files = [f for f in files if f.suffix == ".json"]
            total_size = sum(f.stat().st_size for f in files if f.is_file())
            size_mb = total_size / (1024 * 1024)
            print(f"{name:12} {'OK':6} {len(parquet_files):4} parquet, {len(json_files):4} json ({size_mb:.1f} MB)")
        else:
            print(f"{name:12} {'EMPTY':6}")

    # Check environment
    print("\n--- Environment ---")
    if settings.reddit.client_id:
        print("Reddit API:    Configured")
    else:
        print("Reddit API:    Not configured (set REDDIT_CLIENT_ID in .env)")

    print(f"Equity tickers: {', '.join(settings.market.equity_tickers)}")
    print(f"Crypto pairs:   {', '.join(settings.market.crypto_pairs)}")

    print()
    return 0


def cmd_correlation(args: argparse.Namespace) -> int:
    """Handle the correlation subcommand for asset relationship analysis.

    Calculates and displays correlation metrics between assets including
    pairwise correlations and rolling correlation time series.

    Args:
        args: Parsed command-line arguments including feature path and options.

    Returns:
        Exit code (0 for success, 1 for missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.correlation import (
        calculate_asset_correlation,
        calculate_correlation_summary,
        calculate_rolling_correlation,
    )

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)

    features_path = Path(args.features) if args.features else gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    if "return_1d" not in df.columns:
        print("Error: Features file must contain 'return_1d' column")
        return 1

    # Determine asset column
    asset_col = "asset_id" if "asset_id" in df.columns else "ticker"
    if asset_col not in df.columns:
        print("Error: Features file must contain 'asset_id' or 'ticker' column")
        return 1

    if args.asset1 and args.asset2:
        # Pairwise rolling correlation
        rolling_corr = calculate_rolling_correlation(
            df,
            args.asset1,
            args.asset2,
            return_col="return_1d",
            asset_col=asset_col,
            window=args.rolling_window,
        )

        if rolling_corr.height == 0:
            print(f"Error: Could not calculate correlation for {args.asset1} and {args.asset2}")
            return 1

        valid_corr = rolling_corr.filter(pl.col("rolling_correlation").is_finite())
        if valid_corr.height > 0:
            avg_corr = valid_corr["rolling_correlation"].mean()
            min_corr = valid_corr["rolling_correlation"].min()
            max_corr = valid_corr["rolling_correlation"].max()
            latest_corr = valid_corr["rolling_correlation"].to_list()[-1]

            if args.json:
                result = {
                    "asset1": args.asset1,
                    "asset2": args.asset2,
                    "window": args.rolling_window,
                    "avg_correlation": float(avg_corr),
                    "min_correlation": float(min_corr),
                    "max_correlation": float(max_corr),
                    "latest_correlation": latest_corr,
                }
                print(json_module.dumps(result, indent=2))
            else:
                print(f"\n=== Rolling Correlation: {args.asset1} vs {args.asset2} ===\n")
                print(f"Window:        {args.rolling_window} periods")
                print(f"Data points:   {valid_corr.height}")
                print()
                print(f"Average:       {avg_corr:.4f}")
                print(f"Minimum:       {min_corr:.4f}")
                print(f"Maximum:       {max_corr:.4f}")
                print(f"Latest:        {latest_corr:.4f}")
                print()
        else:
            print(
                f"Error: Not enough overlapping finite returns for {args.asset1} and "
                f"{args.asset2} in any {args.rolling_window}-period window"
            )
            return 1
    else:
        # Full correlation summary
        summary = calculate_correlation_summary(
            df, return_col="return_1d", asset_col=asset_col, method=args.method
        )

        if args.json:
            # Convert correlation matrix to dict for JSON
            corr_matrix = summary["correlation_matrix"]
            matrix_dict = {
                "assets": corr_matrix["asset"].to_list(),
                "correlations": {
                    col: [None if v != v else v for v in corr_matrix[col].to_list()]
                    for col in corr_matrix.columns if col != "asset"
                },
            }
            result = {
                "avg_correlation": summary["avg_correlation"],
                "min_correlation": summary["min_correlation"],
                "max_correlation": summary["max_correlation"],
                "highly_correlated_pairs": [
                    {"asset1": p[0], "asset2": p[1], "correlation": p[2]}
                    for p in summary["highly_correlated"]
                ],
                "negatively_correlated_pairs": [
                    {"asset1": p[0], "asset2": p[1], "correlation": p[2]}
                    for p in summary["negatively_correlated"]
                ],
                "total_pairs": summary["total_pairs"],
                "correlation_matrix": matrix_dict,
            }
            print(json_module.dumps(result, indent=2, default=str))
        else:
            print("\n=== Correlation Analysis Summary ===\n")
            print(f"Total asset pairs: {summary['total_pairs']}")
            if summary["avg_correlation"] is None:
                print("No asset pair has enough overlapping observations (need 30).")
                return 0
            print(f"Average correlation: {summary['avg_correlation']:.4f}")
            print()

            if summary["max_correlation"]:
                pair = summary["max_correlation"]["pair"]
                val = summary["max_correlation"]["value"]
                print(f"Highest correlation: {pair[0]} / {pair[1]} = {val:.4f}")

            if summary["min_correlation"]:
                pair = summary["min_correlation"]["pair"]
                val = summary["min_correlation"]["value"]
                print(f"Lowest correlation:  {pair[0]} / {pair[1]} = {val:.4f}")

            if summary["highly_correlated"]:
                print(f"\nHighly correlated pairs (>0.7): {len(summary['highly_correlated'])}")
                for p in summary["highly_correlated"][:5]:
                    print(f"  {p[0]} / {p[1]}: {p[2]:.4f}")

            if summary["negatively_correlated"]:
                print(f"\nNegatively correlated pairs (<-0.3): {len(summary['negatively_correlated'])}")
                for p in summary["negatively_correlated"][:5]:
                    print(f"  {p[0]} / {p[1]}: {p[2]:.4f}")

            print()

    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Handle the validate subcommand for data quality checks.

    Runs comprehensive data quality validation and reports any issues
    found in the specified data file.

    Args:
        args: Parsed command-line arguments including data path and validation type.

    Returns:
        Exit code (0 for success/no issues, 1 for errors found).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.data_quality import generate_quality_report

    data_path = Path(args.data)

    if not data_path.exists():
        print(f"Error: Data file not found at {data_path}")
        return 1

    # Load data based on extension
    if data_path.suffix == ".parquet":
        df = pl.read_parquet(data_path)
    elif data_path.suffix == ".csv":
        df = pl.read_csv(data_path)
    else:
        print(f"Error: Unsupported file format: {data_path.suffix}")
        return 1

    # Run quality checks
    report = generate_quality_report(df)

    if args.json:
        print(json_module.dumps(report, indent=2, default=str))
    else:
        print(f"\n=== Data Quality Report: {data_path.name} ===\n")
        print(f"Rows:          {report['total_rows']:,}")
        print(f"Columns:       {report['total_columns']}")
        print(f"Quality Score: {report['quality_score']:.1%}")
        print()
        print(f"Issues Found:  {report['summary']['total_issues']}")
        print(f"  Errors:      {report['summary']['errors']}")
        print(f"  Warnings:    {report['summary']['warnings']}")
        print(f"  Info:        {report['summary']['info']}")
        print()

        if report["issues"]:
            print("--- Issues ---")
            for issue in report["issues"]:
                severity_icon = {"error": "✗", "warning": "⚠", "info": "ℹ"}
                icon = severity_icon.get(issue["severity"], "•")
                print(f"  {icon} [{issue['severity'].upper()}] {issue['message']}")
            print()

        if report["recommendations"]:
            print("--- Recommendations ---")
            for rec in report["recommendations"]:
                print(f"  • {rec}")
            print()

    # Return 1 if there are errors
    return 1 if report["summary"]["errors"] > 0 else 0


def cmd_report(args: argparse.Namespace) -> int:
    """Handle the report subcommand for generating backtest reports.

    Runs a backtest and exports results in specified formats (JSON, CSV, HTML).

    Args:
        args: Parsed command-line arguments including output path and format.

    Returns:
        Exit code (0 for success, 1 for errors).
    """
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.trading.backtest import (
        backtest_positions,
        daily_returns,
        summarize_positions,
    )
    from imst_quant.trading.report import (
        export_csv,
        export_html,
        export_json,
        generate_report,
    )
    from imst_quant.utils.risk_metrics import calculate_all_metrics

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)

    features_path = Path(args.features) if args.features else gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    print(f"Running backtest on {features_path}...")

    df = pl.read_parquet(features_path)
    missing = [c for c in ("date", "asset_id", "return_1d") if c not in df.columns]
    if missing:
        print(f"Error: Features file is missing columns: {', '.join(missing)}")
        return 1

    if args.predictions:
        if not Path(args.predictions).exists():
            print(f"Error: Predictions file not found at {args.predictions}")
            return 1
        predictions = pl.read_parquet(args.predictions)
        missing = [c for c in ("date", "asset_id", "prob_up") if c not in predictions.columns]
        if missing:
            print(f"Error: Predictions file is missing columns: {', '.join(missing)}")
            return 1
        description = f"Long/short on forecasts from {Path(args.predictions).name}"
    else:
        predictions = df.select("date", "asset_id", pl.lit(1.0).alias("prob_up"))
        description = "Equal-weight buy and hold (no forecasts given)"
    print(f"  {description}")

    positions = backtest_positions(df, predictions, args.transaction_cost)
    if positions.is_empty():
        print("Error: No forecast has a following return to trade")
        return 1
    returns = daily_returns(positions)
    # Every figure describes the strategy's own daily returns, not the assets'.
    backtest_results = {**calculate_all_metrics(returns), **summarize_positions(positions)}

    report = generate_report(
        backtest_results,
        strategy_name=args.strategy,
        description=description,
        parameters={"transaction_cost": args.transaction_cost},
        daily_pnl=returns,
    )

    # Determine output path
    output_base = Path(args.output) if args.output else gold_dir / f"report_{args.strategy}"

    # Export in requested formats
    created_files = []

    if args.format in ["json", "all"]:
        json_path = export_json(report, output_base.with_suffix(".json"))
        created_files.append(json_path)
        print(f"  JSON report: {json_path}")

    if args.format in ["csv", "all"]:
        csv_paths = export_csv(report, output_base)
        created_files.extend(csv_paths)
        for p in csv_paths:
            print(f"  CSV report:  {p}")

    if args.format in ["html", "all"]:
        html_path = export_html(report, output_base.with_suffix(".html"), title=f"Backtest: {args.strategy}")
        created_files.append(html_path)
        print(f"  HTML report: {html_path}")

    print(f"\nGenerated {len(created_files)} report file(s).")
    return 0


def cmd_montecarlo(args: argparse.Namespace) -> int:
    """Handle the montecarlo subcommand for risk simulation.

    Runs Monte Carlo simulations to estimate portfolio risk metrics including
    VaR, Expected Shortfall, and return distributions.

    Args:
        args: Parsed command-line arguments including simulation parameters.

    Returns:
        Exit code (0 for success, 1 for errors).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.monte_carlo import MonteCarloSimulator

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)

    features_path = Path(args.features) if args.features else gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    if "return_1d" not in df.columns:
        print("Error: Features file must contain 'return_1d' column")
        return 1

    returns = df["return_1d"].cast(pl.Float64).drop_nulls()
    returns = returns.filter(returns.is_finite())

    if returns.len() < 30:
        print("Error: Insufficient data for Monte Carlo simulation (need at least 30 observations)")
        return 1

    if not args.json:
        print(f"Running {args.simulations:,} Monte Carlo simulations...")
        print(f"Method: {args.method}, Horizon: {args.horizon} days, Confidence: {args.confidence:.0%}")

    simulator = MonteCarloSimulator(
        returns,
        n_simulations=args.simulations,
        seed=args.seed,
    )

    if args.method == "historical":
        result = simulator.run_historical_simulation(horizon=args.horizon)
    elif args.method == "parametric":
        result = simulator.run_parametric_simulation(horizon=args.horizon)
    else:  # gbm
        result = simulator.run_gbm_simulation(horizon=args.horizon)

    # Re-simulate at the requested horizon; the util only knows historical/parametric
    var_method = "historical" if args.method == "historical" else "parametric"
    var = simulator.var_simulation(
        confidence=args.confidence, horizon=args.horizon, method=var_method
    )
    es = simulator.expected_shortfall_simulation(
        confidence=args.confidence, horizon=args.horizon, method=var_method
    )

    if args.json:
        output = {
            "method": args.method,
            "simulations": args.simulations,
            "horizon": args.horizon,
            "confidence": args.confidence,
            "var": float(var),
            "expected_shortfall": float(es),
            "mean_return": float(result.mean_return),
            "std_return": float(result.std_return),
            "percentiles": {str(k): float(v) for k, v in result.percentiles.items()},
        }
        print(json_module.dumps(output, indent=2))
    else:
        print(f"\n=== Monte Carlo Simulation Results ===\n")
        print(f"Simulations:       {args.simulations:,}")
        print(f"Horizon:           {args.horizon} trading days")
        print(f"Method:            {args.method}")
        print()
        print(f"VaR ({args.confidence:.0%}):        {var:.2%}")
        print(f"Expected Shortfall: {es:.2%}")
        print()
        print(f"Mean Return:       {result.mean_return:.2%}")
        print(f"Std Deviation:     {result.std_return:.2%}")
        print()
        print("Percentiles:")
        for pct, val in sorted(result.percentiles.items()):
            print(f"  {pct}th:           {val:.2%}")
        print()

    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Handle the benchmark subcommand for relative performance analysis.

    Compares strategy returns against a benchmark to calculate alpha, beta,
    tracking error, information ratio, and capture ratios.

    Args:
        args: Parsed command-line arguments including strategy and benchmark paths.

    Returns:
        Exit code (0 for success, 1 for errors).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.benchmark import BenchmarkAnalyzer

    strategy_path = Path(args.strategy)

    if not strategy_path.exists():
        print(f"Error: Strategy file not found at {strategy_path}")
        return 1

    # Load strategy returns
    if strategy_path.suffix == ".parquet":
        strat_df = pl.read_parquet(strategy_path)
    else:
        strat_df = pl.read_csv(strategy_path)

    def _return_col(frame):
        return next((c for c in ("return_1d", "returns", "return") if c in frame.columns), None)

    return_col = _return_col(strat_df)
    if return_col is None:
        print("Error: Strategy file must contain 'return_1d', 'returns' or 'return' column")
        return 1

    strategy_returns = strat_df[return_col].drop_nulls()
    aligned = False

    # Load or generate benchmark returns
    if args.benchmark:
        bench_path = Path(args.benchmark)
        if bench_path.exists():
            if bench_path.suffix == ".parquet":
                bench_df = pl.read_parquet(bench_path)
            else:
                bench_df = pl.read_csv(bench_path)
            bench_return_col = _return_col(bench_df)
            if bench_return_col is None:
                print("Error: Benchmark file must contain 'return_1d', 'returns' or 'return' column")
                return 1
            if "date" in strat_df.columns and "date" in bench_df.columns:
                # Align on dates, not on position, so gaps don't shift the series
                joined = (
                    strat_df.select("date", pl.col(return_col).alias("_strat"))
                    .join(
                        bench_df.select("date", pl.col(bench_return_col).alias("_bench")),
                        on="date",
                    )
                    .sort("date")
                    .drop_nulls()
                )
                if joined.height < 2:
                    print("Error: Strategy and benchmark share fewer than 2 dates")
                    return 1
                strategy_returns = joined["_strat"]
                benchmark_returns = joined["_bench"]
                aligned = True
            else:
                benchmark_returns = bench_df[bench_return_col].drop_nulls()
        else:
            # Try to fetch benchmark data using ticker
            print(f"Fetching benchmark data for {args.benchmark}...", file=sys.stderr)
            try:
                import yfinance as yf
                ticker = yf.Ticker(args.benchmark)
                hist = ticker.history(period="5y")
                benchmark_returns = pl.Series(hist["Close"].pct_change().dropna().values)
            except Exception as e:
                print(f"Error: Could not fetch benchmark data: {e}")
                return 1
    else:
        print(
            "Warning: No benchmark specified, using zero benchmark (absolute returns)",
            file=sys.stderr,
        )
        benchmark_returns = pl.Series([0.0] * strategy_returns.len())

    if not aligned:
        # ponytail: no dates to join on, so assume both series end on the same bar
        min_len = min(strategy_returns.len(), benchmark_returns.len())
        strategy_returns = strategy_returns.tail(min_len)
        benchmark_returns = benchmark_returns.tail(min_len)

    analyzer = BenchmarkAnalyzer(
        strategy_returns,
        benchmark_returns,
        risk_free_rate=args.risk_free_rate,
    )

    import math

    metrics = analyzer.calculate_all_metrics()

    if args.json:
        output = {
            "alpha": float(metrics.alpha),
            "beta": float(metrics.beta),
            "r_squared": float(metrics.r_squared),
            "tracking_error": float(metrics.tracking_error),
            "information_ratio": float(metrics.information_ratio),
            "up_capture": float(metrics.up_capture),
            "down_capture": float(metrics.down_capture),
            "capture_ratio": float(metrics.capture_ratio) if math.isfinite(metrics.capture_ratio) else None,
            "excess_return": float(metrics.excess_return),
            "correlation": float(metrics.correlation),
        }
        for key in ("batting_average", "up_batting_average", "down_batting_average"):
            v = float(getattr(metrics, key))
            output[key] = v if math.isfinite(v) else None
        print(json_module.dumps(output, indent=2))
    else:
        print(f"\n=== Benchmark Comparison ===\n")
        print(f"Data points:       {min_len}")
        print()
        print(f"Alpha (annualized): {metrics.alpha:.2%}")
        print(f"Beta:               {metrics.beta:.2f}")
        print(f"R-squared:          {metrics.r_squared:.2%}")
        print()
        print(f"Tracking Error:     {metrics.tracking_error:.2%}")
        print(f"Information Ratio:  {metrics.information_ratio:.2f}")
        print()
        # capture values are already percentages (100 = matches benchmark)
        print(f"Up Capture:         {metrics.up_capture:.1f}%")
        print(f"Down Capture:       {metrics.down_capture:.1f}%")
        cr = metrics.capture_ratio
        print(f"Capture Ratio:      {cr:.2f}" if math.isfinite(cr) else "Capture Ratio:      n/a (no downside capture)")
        fmt = lambda v: f"{v:.1%}" if math.isfinite(v) else "n/a"  # noqa: E731
        print(
            f"Batting Average:    {fmt(metrics.batting_average)} "
            f"(up mkts {fmt(metrics.up_batting_average)}, down mkts {fmt(metrics.down_batting_average)})"
        )
        print()
        print(f"Excess Return:      {metrics.excess_return:.2%}")
        print(f"Correlation:        {metrics.correlation:.2f}")
        print()

    return 0


def cmd_regime(args: argparse.Namespace) -> int:
    """Handle the regime subcommand for market regime detection.

    Analyzes price/return data to detect market regimes including volatility
    states, trend direction, and combined regime classifications.

    Args:
        args: Parsed command-line arguments including regime type and parameters.

    Returns:
        Exit code (0 for success, 1 for errors).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.regime_detection import (
        detect_combined_regime,
        detect_trend_regime,
        detect_volatility_regime,
        regime_statistics,
        regime_transition_matrix,
    )

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)

    features_path = Path(args.features) if args.features else gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    if "return_1d" not in df.columns:
        print("Error: Features file must contain 'return_1d' column")
        return 1

    # Filter by asset if specified
    asset_col = "asset_id" if "asset_id" in df.columns else "ticker"
    if args.asset and asset_col in df.columns:
        df = df.filter(pl.col(asset_col) == args.asset)
        if df.height == 0:
            print(f"Error: No data found for asset {args.asset}")
            return 1

    # Regime functions take a DataFrame; trend detection needs a price path,
    # so rebuild one from returns when the features file has no close column.
    base = df.filter(pl.col("return_1d").is_not_null() & pl.col("return_1d").is_not_nan())
    if "close" not in base.columns:
        base = base.with_columns((1 + pl.col("return_1d")).cum_prod().alias("close"))
    base = base.select(["return_1d", "close"])

    if not args.json:
        print(f"Detecting {args.type} regime(s)...")
        print(f"Data points: {base.height}")

    fast_window = max(2, args.trend_window // 3)
    if args.type == "volatility":
        regimes = detect_volatility_regime(base, window=args.volatility_window)
        regime_col = "vol_regime"
    elif args.type == "trend":
        regimes = detect_trend_regime(
            base, fast_window=fast_window, slow_window=args.trend_window
        )
        regime_col = "trend_regime"
    else:  # combined
        regimes = detect_volatility_regime(base, window=args.volatility_window)
        regimes = detect_trend_regime(
            regimes, fast_window=fast_window, slow_window=args.trend_window
        )
        regimes = detect_combined_regime(regimes)
        regime_col = "market_regime"

    stats = regime_statistics(regimes, regime_col)
    transitions = {
        row["from_regime"]: {k[3:]: v for k, v in row.items() if k.startswith("to_")}
        for row in regime_transition_matrix(regimes, regime_col).iter_rows(named=True)
    }

    if args.json:
        # Get current regime
        current = regimes[regime_col].to_list()[-1] if regimes.height > 0 else None

        output = {
            "type": args.type,
            "current_regime": str(current) if current else None,
            "statistics": {
                str(k): {
                    "count": int(v["count"]),
                    "percentage": float(v["pct_time"]),
                    "avg_return": float(v["avg_return"]),
                    "sharpe": float(v["sharpe"]),
                }
                for k, v in stats.items()
            },
            "transition_matrix": {
                str(k): {str(k2): float(v2) for k2, v2 in v.items()}
                for k, v in transitions.items()
            },
        }
        print(json_module.dumps(output, indent=2))
    else:
        print(f"\n=== Market Regime Analysis ({args.type}) ===\n")

        # Current regime
        if regimes.height > 0:
            current = regimes[regime_col].to_list()[-1]
            print(f"Current Regime:    {current}")
            print()

        # Regime statistics
        print("Regime Distribution:")
        for regime, data in sorted(stats.items(), key=lambda x: -x[1]["pct_time"]):
            print(
                f"  {regime:15} {data['pct_time']:6.1%} ({data['count']} periods, "
                f"Sharpe {data['sharpe']:.2f})"
            )
        print()

        # Transition probabilities
        print("Transition Probabilities:")
        for from_regime, to_probs in sorted(transitions.items()):
            probs_str = ", ".join(
                f"{to_r}: {p:.1%}" for to_r, p in sorted(to_probs.items())
            )
            print(f"  {from_regime:15} -> {probs_str}")
        print()

    return 0


def cmd_journal(args: argparse.Namespace) -> int:
    """Handle the journal subcommand for trade logging and analysis.

    Provides trade journaling functionality including logging new trades,
    closing positions, viewing statistics, and exporting data.

    Args:
        args: Parsed command-line arguments including action and trade details.

    Returns:
        Exit code (0 for success, 1 for errors).
    """
    import json as json_module

    from imst_quant.config.settings import Settings
    from imst_quant.utils.trade_journal import TradeEntry, TradeJournal

    settings = Settings()
    journal_path = Path(settings.data.gold_dir) / "trade_journal.json"
    journal = TradeJournal(journal_path)

    if args.action == "log":
        if not args.symbol or not args.direction or not args.entry_price or not args.quantity:
            print("Error: --symbol, --direction, --entry-price, and --quantity are required for logging")
            return 1

        entry = TradeEntry(
            symbol=args.symbol.upper(),
            direction=args.direction,
            entry_price=args.entry_price,
            quantity=args.quantity,
            entry_reason=args.reason or "",
            setup_type=args.setup or "",
            stop_loss=args.stop_loss,
            take_profit=args.take_profit,
        )

        # Calculate risk if stop loss provided
        if args.stop_loss:
            if args.direction == "long":
                risk_per_share = args.entry_price - args.stop_loss
            else:
                risk_per_share = args.stop_loss - args.entry_price
            entry.risk_amount = abs(risk_per_share * args.quantity)

        trade_id = journal.log_entry(entry)
        print(f"Trade logged: {trade_id}")
        print(f"  Symbol:    {entry.symbol}")
        print(f"  Direction: {entry.direction}")
        print(f"  Entry:     ${entry.entry_price:.2f}")
        print(f"  Quantity:  {entry.quantity}")
        if entry.stop_loss:
            print(f"  Stop Loss: ${entry.stop_loss:.2f}")
        if entry.risk_amount:
            print(f"  Risk:      ${entry.risk_amount:.2f}")

    elif args.action == "close":
        if not args.trade_id or not args.exit_price:
            print("Error: --trade-id and --exit-price are required for closing")
            return 1

        trade = journal.close_trade(
            args.trade_id,
            exit_price=args.exit_price,
            exit_reason=args.reason or "",
        )

        if trade is None:
            print(f"Error: Trade {args.trade_id} not found")
            return 1

        print(f"Trade closed: {trade.trade_id}")
        print(f"  Symbol:   {trade.symbol}")
        print(f"  Entry:    ${trade.entry_price:.2f}")
        print(f"  Exit:     ${trade.exit_price:.2f}")
        print(f"  P&L:      ${trade.pnl:+.2f} ({trade.pnl_percent:+.2%})")
        if trade.r_multiple is not None:
            print(f"  R-Multiple: {trade.r_multiple:+.2f}R")

    elif args.action == "list":
        open_trades = journal.get_open_trades()
        closed_trades = journal.get_closed_trades()

        if args.json:
            output = {
                "open": [t.to_dict() for t in open_trades],
                "closed": [t.to_dict() for t in closed_trades[-10:]],
            }
            print(json_module.dumps(output, indent=2, default=str))
        else:
            print(f"\n=== Open Positions ({len(open_trades)}) ===\n")
            for t in open_trades:
                print(f"  [{t.trade_id}] {t.symbol} {t.direction.upper()} @ ${t.entry_price:.2f} x {t.quantity}")

            print(f"\n=== Recent Closed ({min(10, len(closed_trades))}) ===\n")
            for t in closed_trades[-10:]:
                pnl_str = f"${t.pnl:+.2f}" if t.pnl else "N/A"
                print(f"  [{t.trade_id}] {t.symbol} {t.direction.upper()} P&L: {pnl_str}")

    elif args.action == "stats":
        stats = journal.get_statistics()

        if args.json:
            output = {
                "total_trades": stats.total_trades,
                "winning_trades": stats.winning_trades,
                "losing_trades": stats.losing_trades,
                "win_rate": stats.win_rate,
                "total_pnl": stats.total_pnl,
                "avg_pnl": stats.avg_pnl,
                "profit_factor": stats.profit_factor,
                "expectancy": stats.expectancy,
                "avg_r_multiple": stats.avg_r_multiple,
                "sqn": stats.sqn,
                "largest_win": stats.largest_win,
                "largest_loss": stats.largest_loss,
            }
            print(json_module.dumps(output, indent=2))
        else:
            print(journal.generate_summary_report())

    elif args.action == "report":
        by_symbol = journal.get_performance_by_symbol()
        by_setup = journal.get_performance_by_setup()

        print("\n=== Performance by Symbol ===\n")
        for symbol, stats in sorted(by_symbol.items()):
            print(f"  {symbol:8} Win Rate: {stats.win_rate:.1%}, P&L: ${stats.total_pnl:+.2f}, Trades: {stats.total_trades}")

        print("\n=== Performance by Setup ===\n")
        for setup, stats in sorted(by_setup.items()):
            print(f"  {setup:15} Win Rate: {stats.win_rate:.1%}, P&L: ${stats.total_pnl:+.2f}, Trades: {stats.total_trades}")

    elif args.action == "export":
        output_path = Path(args.output) if args.output else journal_path.with_suffix(".csv")
        journal.export_to_csv(output_path)
        print(f"Journal exported to: {output_path}")

    return 0


def cmd_seasonality(args: argparse.Namespace) -> int:
    """Handle the seasonality subcommand for temporal pattern analysis.

    Analyzes seasonal patterns in returns including day-of-week effects,
    monthly seasonality, and turn-of-month patterns.

    Args:
        args: Parsed command-line arguments including analysis type.

    Returns:
        Exit code (0 for success, 1 for errors).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.seasonality import (
        analyze_day_of_week_effect,
        analyze_holiday_effect,
        analyze_monthly_seasonality,
        analyze_turn_of_month_effect,
        generate_seasonality_report,
    )

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)

    features_path = Path(args.features) if args.features else gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    if "return_1d" not in df.columns:
        print("Error: Features file must contain 'return_1d' column")
        return 1

    # Filter by asset if specified
    asset_col = "asset_id" if "asset_id" in df.columns else "ticker"
    if args.asset and asset_col in df.columns:
        df = df.filter(pl.col(asset_col) == args.asset)
        if df.height == 0:
            print(f"Error: No data found for asset {args.asset}")
            return 1

    date_col = "date" if "date" in df.columns else "timestamp"

    if args.type == "all":
        if args.json:
            dow = analyze_day_of_week_effect(df, date_col)
            monthly = analyze_monthly_seasonality(df, date_col)
            tom = analyze_turn_of_month_effect(df, date_col)
            holiday = analyze_holiday_effect(df, date_col)

            output = {
                "day_of_week": {
                    "best": str(dow.best_period),
                    "worst": str(dow.worst_period),
                    "spread": dow.spread,
                    "significant": dow.is_significant,
                },
                "monthly": {
                    "best": str(monthly.best_period),
                    "worst": str(monthly.worst_period),
                    "spread": monthly.spread,
                    "significant": monthly.is_significant,
                },
                "turn_of_month": tom,
                "holiday": holiday,
            }
            print(json_module.dumps(output, indent=2))
        else:
            print(generate_seasonality_report(df, date_col))
    elif args.json:
        if args.type in ("dow", "monthly"):
            analyze = (
                analyze_day_of_week_effect if args.type == "dow" else analyze_monthly_seasonality
            )
            result = analyze(df, date_col)
            output = {
                "best": str(result.best_period),
                "worst": str(result.worst_period),
                "spread": result.spread,
                "significant": result.is_significant,
            }
        else:
            analyze = analyze_turn_of_month_effect if args.type == "tom" else analyze_holiday_effect
            output = analyze(df, date_col)
        print(json_module.dumps(output, indent=2))
    else:
        if args.type == "dow":
            result = analyze_day_of_week_effect(df, date_col)
            print(f"\n=== Day of Week Effect ===\n")
            print(f"Best Day:    {result.best_period}")
            print(f"Worst Day:   {result.worst_period}")
            print(f"Spread:      {result.spread:.4%}")
            print(f"Significant: {'Yes' if result.is_significant else 'No'}")
        elif args.type == "monthly":
            result = analyze_monthly_seasonality(df, date_col)
            print(f"\n=== Monthly Seasonality ===\n")
            print(f"Best Month:  {result.best_period}")
            print(f"Worst Month: {result.worst_period}")
            print(f"Spread:      {result.spread:.4%}")
            print(f"Significant: {'Yes' if result.is_significant else 'No'}")
        elif args.type == "tom":
            result = analyze_turn_of_month_effect(df, date_col)
            print(f"\n=== Turn of Month Effect ===\n")
            for key, val in result.items():
                if isinstance(val, float):
                    print(f"{key:20}: {val:.4%}" if abs(val) < 1 else f"{key:20}: {val:.1f}")
                else:
                    print(f"{key:20}: {val}")
        elif args.type == "holiday":
            result = analyze_holiday_effect(df, date_col)
            print(f"\n=== Holiday Effect ===\n")
            for key, val in result.items():
                if isinstance(val, float):
                    print(f"{key:20}: {val:.4%}" if abs(val) < 1 else f"{key:20}: {val:.1f}")
                else:
                    print(f"{key:20}: {val}")

    return 0


def cmd_liquidity(args: argparse.Namespace) -> int:
    """Handle the liquidity subcommand for market liquidity analysis.

    Analyzes market liquidity including Amihud illiquidity, spread estimation,
    volume profiles, and market impact estimation.

    Args:
        args: Parsed command-line arguments including order size for impact.

    Returns:
        Exit code (0 for success, 1 for errors).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.liquidity_analysis import (
        analyze_liquidity,
        calculate_corwin_schultz_spread,
        estimate_market_impact,
    )

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)

    features_path = Path(args.features) if args.features else gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    # Filter by asset if specified
    asset_col = "asset_id" if "asset_id" in df.columns else "ticker"
    if args.asset:
        if asset_col not in df.columns:
            print(f"Error: Cannot filter by asset: no asset_id/ticker column in {features_path}")
            return 1
        df = df.filter(pl.col(asset_col) == args.asset)
        if df.height == 0:
            print(f"Error: No data found for asset {args.asset}")
            return 1

    # Float NaN (e.g. from pandas-written parquet) is not null in polars and poisons every mean
    df = df.with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None))

    metrics = analyze_liquidity(df)
    hl_spread = calculate_corwin_schultz_spread(
        df, group_col=asset_col if asset_col in df.columns else None
    )

    if args.json:
        output = {
            "avg_daily_volume": metrics.avg_daily_volume,
            "avg_dollar_volume": metrics.avg_dollar_volume,
            "volume_volatility": metrics.volume_volatility,
            "amihud_illiquidity": metrics.amihud_illiquidity,
            "avg_spread_estimate": metrics.avg_spread_estimate,
            "high_low_spread_estimate": hl_spread,
            "volume_concentration": metrics.volume_concentration,
            "liquidity_score": metrics.liquidity_score,
            "days_analyzed": metrics.days_analyzed,
        }

        if args.order_size:
            impact = estimate_market_impact(df, args.order_size)
            output["market_impact"] = impact

        print(json_module.dumps(output, indent=2))
    else:
        print(f"\n=== Liquidity Analysis ===\n")
        if args.asset:
            print(f"Asset:              {args.asset}")
        print(f"Days Analyzed:      {metrics.days_analyzed}")
        print()
        print(f"Avg Daily Volume:   {metrics.avg_daily_volume:,.0f}")
        print(f"Avg Dollar Volume:  ${metrics.avg_dollar_volume:,.0f}")
        print(f"Volume Volatility:  {metrics.volume_volatility:.2%}")
        print()
        print(f"Amihud Illiquidity: {metrics.amihud_illiquidity:.2e}")
        print(f"Est. Spread:        {metrics.avg_spread_estimate:.4%}")
        if hl_spread is not None:
            print(f"High-Low Spread:    {hl_spread:.4%} (Corwin-Schultz)")
        print(f"Vol. Concentration: {metrics.volume_concentration:.1%}")
        print()
        print(f"Liquidity Score:    {metrics.liquidity_score:.1f}/100")

        if args.order_size:
            impact = estimate_market_impact(df, args.order_size)
            print()
            print(f"--- Market Impact (Order: {args.order_size:,.0f} shares) ---")
            print(f"Participation Rate: {impact['participation_rate']:.2%}")
            print(f"Expected Slippage:  {impact['expected_slippage_pct']:.4%} ({impact['expected_slippage_bps']:.1f} bps)")

        print()

    return 0


def cmd_pairs(args: argparse.Namespace) -> int:
    """Handle pairs trading cointegration analysis.

    Tests for cointegration between asset pairs and generates trading signals.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success).
    """
    import json as json_module
    import pandas as pd
    from imst_quant.utils.cointegration import (
        test_cointegration,
        find_cointegrated_pairs,
        generate_pairs_signal,
    )

    features_path = args.features or "gold/features.parquet"

    try:
        df = pd.read_parquet(features_path)
    except FileNotFoundError:
        print(f"Error: Features file not found: {features_path}")
        return 1

    if args.scan:
        # Scan all pairs for cointegration
        if not args.json:
            print("Scanning for cointegrated pairs...")

        # Extract returns columns
        return_cols = [c for c in df.columns if "return" in c.lower()]
        if not return_cols:
            return_cols = df.select_dtypes(include=[float]).columns.tolist()[:10]

        prices = df[return_cols].cumsum() + 100  # Convert returns to prices

        pairs = find_cointegrated_pairs(
            prices,
            significance=args.significance,
            min_half_life=args.min_half_life,
            max_half_life=args.max_half_life,
        )

        if args.json:
            print(json_module.dumps(pairs, indent=2))
        else:
            print(f"\n=== Cointegrated Pairs Found: {len(pairs)} ===\n")
            for pair in pairs[:20]:  # Show top 20
                print(f"{pair['asset_y']:12} / {pair['asset_x']:12}  "
                      f"p={pair['p_value']:.4f}  "
                      f"β={pair['hedge_ratio']:.3f}  "
                      f"HL={pair['half_life']:.1f}d")

    elif args.asset1 and args.asset2:
        # Test specific pair
        if args.asset1 not in df.columns or args.asset2 not in df.columns:
            print(f"Error: Assets not found in data")
            return 1

        y = df[args.asset1]
        x = df[args.asset2]

        result = test_cointegration(y, x, args.significance)

        if args.json:
            output = {
                "asset_y": args.asset1,
                "asset_x": args.asset2,
                "is_cointegrated": result.is_cointegrated,
                "adf_statistic": result.adf_statistic,
                "p_value": result.p_value,
                "hedge_ratio": result.hedge_ratio,
                "half_life": result.half_life,
                "spread_mean": result.spread_mean,
                "spread_std": result.spread_std,
            }
            print(json_module.dumps(output, indent=2))
        else:
            print(f"\n=== Cointegration Test: {args.asset1} / {args.asset2} ===\n")
            print(f"Cointegrated:   {'Yes' if result.is_cointegrated else 'No'}")
            print(f"ADF Statistic:  {result.adf_statistic:.4f}")
            print(f"P-Value:        {result.p_value:.4f}")
            print(f"Hedge Ratio:    {result.hedge_ratio:.4f}")
            print(f"Half-Life:      {result.half_life:.1f} periods")
            print(f"Spread Mean:    {result.spread_mean:.4f}")
            print(f"Spread Std:     {result.spread_std:.4f}")

            if result.is_cointegrated:
                signal = generate_pairs_signal(y, x, result.hedge_ratio)
                print(f"\n--- Current Signal ---")
                print(f"Z-Score:        {signal.zscore:.2f}")
                positions = {-1: "Short Pair", 0: "Neutral", 1: "Long Pair"}
                print(f"Position:       {positions[signal.position]}")

    else:
        print("Error: Specify --scan or both --asset1 and --asset2")
        return 1

    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    """Handle portfolio optimization.

    Optimizes portfolio weights using various methods.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success).
    """
    import json as json_module
    import pandas as pd
    from imst_quant.utils.portfolio_optimization import (
        mean_variance_optimize,
        risk_parity_optimize,
        hierarchical_risk_parity,
        OptimizationObjective,
    )

    features_path = args.features or "gold/features.parquet"

    try:
        df = pd.read_parquet(features_path)
    except FileNotFoundError:
        print(f"Error: Features file not found: {features_path}")
        return 1

    asset_col = next((c for c in ("asset_id", "ticker", "asset") if c in df.columns), None)
    return_col = next((c for c in ("return_1d", "returns", "return") if c in df.columns), None)
    if asset_col and return_col and "date" in df.columns:
        # Long panel (one row per date/asset): pivot to a date x asset matrix
        returns = (
            df.drop_duplicates(subset=["date", asset_col], keep="last")
            .pivot(index="date", columns=asset_col, values=return_col)
            .sort_index()
            .dropna()
        )
        returns.columns = [str(c) for c in returns.columns]
    else:
        # Wide file: every numeric column is one asset's returns
        returns = df.select_dtypes(include="number").dropna()

    if returns.shape[1] < 2:
        print("Error: Need at least 2 assets with overlapping returns")
        return 1
    if len(returns) < 20:
        print(f"Error: Need at least 20 overlapping periods, got {len(returns)}")
        return 1

    if args.target_return is not None and args.target_volatility is not None:
        print("Error: Use only one of --target-return and --target-volatility")
        return 1

    # Select optimization method
    if args.method in ("sharpe", "variance"):
        if args.target_return is not None:
            objective = OptimizationObjective.TARGET_RETURN
        elif args.target_volatility is not None:
            objective = OptimizationObjective.TARGET_RISK
        elif args.method == "sharpe":
            objective = OptimizationObjective.MAX_SHARPE
        else:
            objective = OptimizationObjective.MIN_VARIANCE
        result = mean_variance_optimize(
            returns,
            objective,
            target_return=args.target_return,
            target_volatility=args.target_volatility,
            allow_short=args.allow_short,
        )
    elif args.method == "risk-parity":
        result = risk_parity_optimize(returns)
    elif args.method == "hrp":
        result = hierarchical_risk_parity(returns)
    else:
        print(f"Error: Unknown method: {args.method}")
        return 1

    if args.json:
        output = {
            "method": args.method,
            "weights": result.weights,
            "expected_return": result.expected_return,
            "volatility": result.volatility,
            "sharpe_ratio": result.sharpe_ratio,
            "diversification_ratio": result.diversification_ratio,
            "effective_n": result.effective_n,
        }
        print(json_module.dumps(output, indent=2))
    else:
        print(f"\n=== Portfolio Optimization ({args.method}) ===\n")
        print(f"Expected Return:      {result.expected_return:.2%}")
        print(f"Volatility:           {result.volatility:.2%}")
        print(f"Sharpe Ratio:         {result.sharpe_ratio:.3f}")
        print(f"Diversification:      {result.diversification_ratio:.2f}")
        print(f"Effective N:          {result.effective_n:.1f}")
        print()
        print("--- Optimal Weights ---")
        for asset, weight in sorted(result.weights.items(), key=lambda x: -x[1]):
            if abs(weight) > 0.001:
                print(f"  {asset:20} {weight:7.2%}")

    return 0


def cmd_orderflow(args: argparse.Namespace) -> int:
    """Handle order flow analysis.

    Analyzes trade flow for informed trading indicators.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success).
    """
    import json as json_module
    import pandas as pd
    from imst_quant.utils.order_flow import analyze_order_flow

    try:
        df = pd.read_parquet(args.data)
    except FileNotFoundError:
        try:
            df = pd.read_csv(args.data)
        except FileNotFoundError:
            print(f"Error: Data file not found: {args.data}")
            return 1

    # Find price and volume columns
    price_col = None
    volume_col = None
    for col in df.columns:
        col_lower = col.lower()
        if price_col is None and "price" in col_lower:
            price_col = col
        if volume_col is None and "volume" in col_lower:
            volume_col = col

    if price_col is None or volume_col is None:
        print("Error: Could not find price and volume columns")
        return 1

    # Tick-rule classification depends on trade order.
    time_col = next((c for c in ("timestamp", "time", "datetime", "date") if c in df.columns), None)
    if time_col:
        df = df.sort_values(time_col, kind="stable")

    prices = df[price_col]
    volumes = df[volume_col]

    metrics = analyze_order_flow(
        prices,
        volumes,
        window=args.window,
        vpin_bucket_size=args.vpin_bucket_size,
    )

    if args.json:
        output = {
            "volume_imbalance": metrics.volume_imbalance,
            "ofi": metrics.ofi,
            "vpin": metrics.vpin,
            "trade_flow_toxicity": metrics.trade_flow_toxicity,
            "buy_volume_pct": metrics.buy_volume_pct,
            "sell_volume_pct": metrics.sell_volume_pct,
            "large_trade_ratio": metrics.large_trade_ratio,
            "aggressor_imbalance": metrics.aggressor_imbalance,
        }
        print(json_module.dumps(output, indent=2))
    else:
        print(f"\n=== Order Flow Analysis ===\n")
        print(f"Volume Imbalance:    {metrics.volume_imbalance:+.3f}")
        print(f"Order Flow Imbal:    {metrics.ofi:+.3f}")
        print(f"VPIN:                {metrics.vpin:.3f}")
        print(f"Trade Flow Toxicity: {metrics.trade_flow_toxicity:.2f}")
        print()
        print(f"Buy Volume %:        {metrics.buy_volume_pct:.1%}")
        print(f"Sell Volume %:       {metrics.sell_volume_pct:.1%}")
        print(f"Large Trade Ratio:   {metrics.large_trade_ratio:.1%}")
        print(f"Aggressor Imbalance: {metrics.aggressor_imbalance:+.3f}")
        print()

        # Interpretation
        if metrics.vpin > 0.4:
            print("⚠️  High VPIN: Elevated informed trading probability")
        if abs(metrics.volume_imbalance) > 0.5:
            side = "buying" if metrics.volume_imbalance > 0 else "selling"
            print(f"⚠️  Strong {side} pressure detected")

    return 0


def cmd_factors(args: argparse.Namespace) -> int:
    """Handle the factors subcommand for factor exposure analysis.

    Analyzes portfolio factor exposures using regression-based methods,
    including Fama-French style factor models.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.factor_analysis import (
        decompose_risk,
        estimate_factor_exposures,
        factor_attribution,
        generate_synthetic_factors,
        rolling_factor_exposures,
    )

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)

    features_path = Path(args.features) if args.features else gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    if "return_1d" not in df.columns:
        print("Error: Features file must contain 'return_1d' column")
        return 1

    asset_col = "asset_id" if "asset_id" in df.columns else "ticker"
    is_panel = (
        "date" in df.columns
        and asset_col in df.columns
        and df[asset_col].n_unique() > 1
    )

    if is_panel:
        if not args.asset:
            print(
                f"Error: Features file has {df[asset_col].n_unique()} assets; "
                "pick one with --asset"
            )
            return 1
        # Market factor = equal-weight cross-sectional return, so the asset is
        # not regressed on its own returns (which forces beta=1, R^2=100%).
        market = df.group_by("date").agg(pl.col("return_1d").mean().alias("_mkt"))
        df = (
            df.filter(pl.col(asset_col) == args.asset)
            .join(market, on="date")
            .sort("date")
            .drop_nulls(["return_1d", "_mkt"])
        )
        if df.height == 0:
            print(f"Error: No data found for asset {args.asset}")
            return 1
        returns = df["return_1d"]
        market_returns = df["_mkt"]
    else:
        if args.asset and asset_col in df.columns:
            df = df.filter(pl.col(asset_col) == args.asset)
            if df.height == 0:
                print(f"Error: No data found for asset {args.asset}")
                return 1
        returns = df["return_1d"].drop_nulls()
        # ponytail: single series has no market proxy; MKT is the series itself
        market_returns = returns

    # SMB/HML/MOM are synthetic until real factor data is wired in.
    # Log to stderr so --json output stays parseable.
    print("Generating synthetic factor returns for analysis...", file=sys.stderr)
    factor_returns = generate_synthetic_factors(market_returns, seed=42)

    if args.type == "exposures":
        exposures = estimate_factor_exposures(returns, factor_returns)

        if args.json:
            output = {
                "betas": exposures.betas,
                "alpha": exposures.alpha,
                "r_squared": exposures.r_squared,
                "adj_r_squared": exposures.adj_r_squared,
                "residual_vol": exposures.residual_vol,
                "t_stats": exposures.t_stats,
                "p_values": exposures.p_values,
                "factor_contributions": exposures.factor_contributions,
            }
            print(json_module.dumps(output, indent=2))
        else:
            print(f"\n=== Factor Exposures ===\n")
            print(f"Alpha (ann.):       {exposures.alpha:+.2%}")
            print(f"R-squared:          {exposures.r_squared:.2%}")
            print(f"Adj. R-squared:     {exposures.adj_r_squared:.2%}")
            print(f"Idiosyncratic Vol:  {exposures.residual_vol:.2%}")
            print()
            print("--- Factor Betas ---")
            for factor, beta in exposures.betas.items():
                t_stat = exposures.t_stats.get(factor, 0)
                p_val = exposures.p_values.get(factor, 1)
                sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.1 else ""
                print(f"  {factor:8} {beta:+.3f}  (t={t_stat:.2f}) {sig}")
            print()

    elif args.type == "decomposition":
        decomp = decompose_risk(returns, factor_returns)

        if args.json:
            output = {
                "total_risk": decomp.total_risk,
                "systematic_risk": decomp.systematic_risk,
                "idiosyncratic_risk": decomp.idiosyncratic_risk,
                "factor_risks": decomp.factor_risks,
                "diversification_benefit": decomp.diversification_benefit,
            }
            print(json_module.dumps(output, indent=2))
        else:
            print(f"\n=== Risk Decomposition ===\n")
            print(f"Total Risk:         {decomp.total_risk:.2%}")
            print(f"Systematic Risk:    {decomp.systematic_risk:.2%}")
            print(f"Idiosyncratic Risk: {decomp.idiosyncratic_risk:.2%}")
            print()
            print("--- Factor Risk Contributions ---")
            for factor, risk in decomp.factor_risks.items():
                pct = risk / decomp.total_risk * 100 if decomp.total_risk > 0 else 0
                print(f"  {factor:8} {risk:.2%}  ({pct:.1f}% of total)")
            print()

    elif args.type == "attribution":
        attrib = factor_attribution(returns, factor_returns)

        if args.json:
            print(json_module.dumps(attrib, indent=2))
        else:
            print(f"\n=== Return Attribution ===\n")
            print(f"Total Return (ann.): {attrib['total']:.2%}")
            print()
            print("--- Sources ---")
            print(f"  Alpha:            {attrib['alpha']:+.2%}")
            for key in ["MKT", "SMB", "HML", "MOM"]:
                if key in attrib:
                    print(f"  {key:16} {attrib[key]:+.2%}")
            print(f"  Residual:         {attrib['residual']:+.2%}")
            print()

    elif args.type == "rolling":
        rolling = rolling_factor_exposures(returns, factor_returns, window=args.window)

        # Show last few values
        if args.json:
            output = rolling.tail(20).to_dicts()
            print(json_module.dumps(output, indent=2))
        else:
            print(f"\n=== Rolling Factor Exposures (last 10) ===\n")
            print(f"Window: {args.window} periods\n")
            tail = rolling.tail(10)
            for i, row in enumerate(tail.iter_rows(named=True)):
                betas_str = ", ".join(
                    f"{k}={v:.2f}" for k, v in row.items()
                    if k not in ["alpha", "r_squared"] and v is not None
                )
                print(f"  [{i+1}] alpha={row['alpha']:.2%}  {betas_str}")
            print()

    return 0


def cmd_execution(args: argparse.Namespace) -> int:
    """Handle the execution subcommand for trade execution analysis.

    Analyzes execution quality including slippage and market impact.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success).
    """
    import json as json_module

    from imst_quant.utils.execution_analytics import (
        estimate_expected_slippage,
        generate_execution_report,
    )

    if args.estimate:
        # Estimate slippage for hypothetical order
        if not args.order_size or not args.avg_volume:
            print("Error: --order-size and --avg-volume required for estimation")
            return 1

        estimate = estimate_expected_slippage(
            order_size=args.order_size,
            avg_daily_volume=args.avg_volume,
            avg_spread_bps=args.spread_bps,
            volatility=args.volatility,
        )

        if args.json:
            print(json_module.dumps(estimate, indent=2))
        else:
            print(f"\n=== Execution Cost Estimate ===\n")
            print(f"Order Size:         {args.order_size:,.0f} shares")
            print(f"Avg Daily Volume:   {args.avg_volume:,.0f}")
            print(f"Participation Rate: {estimate['participation_rate']:.2%}")
            print()
            print("--- Cost Breakdown ---")
            print(f"  Spread Cost:      {estimate['spread_cost_bps']:.1f} bps")
            print(f"  Market Impact:    {estimate['market_impact_bps']:.1f} bps")
            print(f"  Timing Cost:      {estimate['timing_cost_bps']:.1f} bps")
            print(f"  -------------------")
            print(f"  Total Expected:   {estimate['total_expected_cost_bps']:.1f} bps")
            print()
            print(f"Recommendation: {estimate['recommendation']}")
            print()

    elif args.trades:
        # Analyze trade log
        import pandas as pd
        from imst_quant.utils.execution_analytics import (
            ExecutedTrade,
            OrderSide,
            OrderType,
            analyze_execution_quality,
        )

        try:
            if args.trades.endswith(".json"):
                trades_data = pd.read_json(args.trades)
            else:
                trades_data = pd.read_csv(args.trades)
        except FileNotFoundError:
            print(f"Error: Trade file not found: {args.trades}")
            return 1

        # Blank cells would become NaN commission / "nan" venue and poison the aggregates
        if "commission" in trades_data:
            trades_data["commission"] = trades_data["commission"].fillna(0.0)
        if "venue" in trades_data:
            trades_data["venue"] = trades_data["venue"].fillna("unknown")
        # An order that never filled has a blank fill price or quantity
        for col in ("fill_price", "quantity_filled"):
            if col in trades_data:
                trades_data[col] = trades_data[col].fillna(0.0)
        if "side" in trades_data:
            sides = trades_data["side"].astype(str).str.strip().str.lower()
            unknown = sorted(set(sides) - {"buy", "sell"})
            if unknown:
                # Guessing a side flips the sign of that trade's slippage
                print(f"Error: side must be buy or sell, got {', '.join(unknown)}")
                return 1
            trades_data["side"] = sides
        else:
            print("Error: Trade file needs a side column")
            return 1

        # Convert to ExecutedTrade objects
        trades = []
        for _, row in trades_data.iterrows():
            trade = ExecutedTrade(
                trade_id=str(row.get("trade_id", "")),
                symbol=str(row.get("symbol", "")),
                side=OrderSide.BUY if row["side"] == "buy" else OrderSide.SELL,
                order_type=OrderType.MARKET,
                decision_price=float(row.get("decision_price", row.get("order_price", 0))),
                order_price=float(row.get("order_price", 0)),
                fill_price=float(row.get("fill_price", 0)),
                quantity_ordered=float(row.get("quantity_ordered", row.get("quantity", 0))),
                quantity_filled=float(row.get("quantity_filled", row.get("quantity", 0))),
                commission=float(row.get("commission", 0)),
                venue=str(row.get("venue", "unknown")),
            )
            trades.append(trade)

        if not trades:
            print("Error: No trades found in file")
            return 1

        metrics = analyze_execution_quality(trades)

        if args.json:
            output = {
                "total_trades": metrics.total_trades,
                "fill_rate": metrics.fill_rate,
                "avg_slippage_bps": metrics.avg_slippage_bps,
                "total_slippage_cost": metrics.total_slippage_cost,
                "implementation_shortfall": metrics.implementation_shortfall,
                "commission_cost": metrics.commission_cost,
                "slippage_by_venue": metrics.slippage_by_venue,
                "slippage_by_size_bucket": metrics.slippage_by_size_bucket,
            }
            print(json_module.dumps(output, indent=2))
        else:
            print(generate_execution_report(trades, "Trade Log Analysis"))

    else:
        print("Error: Specify --trades <file> or --estimate with order parameters")
        return 1

    return 0


def cmd_streaks(args: argparse.Namespace) -> int:
    """Handle the streaks subcommand for win/loss streak analysis.

    Analyzes consecutive winning and losing periods in returns.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success).
    """
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.streak_analysis import (
        analyze_streaks,
        calculate_gambler_ruin_prob,
        generate_streak_report,
    )

    settings = Settings()
    gold_dir = Path(settings.data.gold_dir)

    features_path = Path(args.features) if args.features else gold_dir / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    if "return_1d" not in df.columns:
        print("Error: Features file must contain 'return_1d' column")
        return 1

    # Filter by asset if specified
    asset_col = "asset_id" if "asset_id" in df.columns else "ticker"
    if args.asset and asset_col in df.columns:
        df = df.filter(pl.col(asset_col) == args.asset)
        if df.height == 0:
            print(f"Error: No data found for asset {args.asset}")
            return 1
    elif asset_col in df.columns and df[asset_col].n_unique() > 1:
        # Interleaved assets would splice unrelated return series into fake streaks
        print("Error: multiple assets in features file; specify --asset")
        return 1

    if "date" in df.columns:
        df = df.sort("date")
    # NaN > threshold is False, so an unfiltered NaN would be scored as a loss
    returns = df["return_1d"].cast(pl.Float64).drop_nulls()
    returns = returns.filter(returns.is_finite())
    if returns.len() == 0:
        print("Error: 'return_1d' has no finite values")
        return 1

    stats = analyze_streaks(returns, threshold=args.threshold)

    if args.json:
        output = {
            "total_periods": stats.total_periods,
            "win_rate": stats.win_rate,
            "max_win_streak": stats.max_win_streak,
            "max_loss_streak": stats.max_loss_streak,
            "avg_win_streak": stats.avg_win_streak,
            "avg_loss_streak": stats.avg_loss_streak,
            "current_streak": stats.current_streak,
            "expected_max_streak": stats.expected_max_streak,
            "runs_test_p": stats.streak_runs_test_p,
            "max_favorable_excursion": stats.max_favorable_excursion,
            "max_adverse_excursion": stats.max_adverse_excursion,
        }

        if args.ruin_analysis:
            # Calculate average win/loss for ruin analysis
            wins = returns.filter(returns > args.threshold)
            losses = returns.filter(returns <= args.threshold)
            avg_win = float(wins.mean()) if wins.len() > 0 else 0.01
            avg_loss = abs(float(losses.mean())) if losses.len() > 0 else 0.01

            ruin = calculate_gambler_ruin_prob(
                win_rate=stats.win_rate,
                avg_win=avg_win,
                avg_loss=avg_loss,
                bankroll_units=args.bankroll,
            )
            output["ruin_analysis"] = ruin

        print(json_module.dumps(output, indent=2))
    else:
        print(generate_streak_report(stats))

        if args.ruin_analysis:
            wins = returns.filter(returns > args.threshold)
            losses = returns.filter(returns <= args.threshold)
            avg_win = float(wins.mean()) if wins.len() > 0 else 0.01
            avg_loss = abs(float(losses.mean())) if losses.len() > 0 else 0.01

            ruin = calculate_gambler_ruin_prob(
                win_rate=stats.win_rate,
                avg_win=avg_win,
                avg_loss=avg_loss,
                bankroll_units=args.bankroll,
            )

            print("--- Gambler's Ruin Analysis ---")
            print(f"Risk/Reward Ratio:  {ruin['risk_reward']:.2f}")
            print(f"Edge per Trade:     {ruin['edge']:+.4f}")
            print(f"Kelly Fraction:     {ruin['kelly_fraction']:.1%}")
            print(f"Ruin Probability:   {ruin['ruin_probability']:.1%}")
            print(f"Survival Prob:      {ruin['survival_probability']:.1%}")
            print()

    return 0


def cmd_volatility(args: argparse.Namespace) -> int:
    """Handle the volatility subcommand for volatility forecasting.

    Analyzes volatility using EWMA, GARCH, or historical methods with
    optional forecasting and cone analysis.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.volatility_forecast import (
        compare_volatility_methods,
        ewma_volatility,
        garch_volatility,
        historical_volatility,
        volatility_cone,
        volatility_forecast,
    )

    settings = Settings()
    features_path = args.features or str(Path(settings.data.gold_dir) / "features.parquet")

    if not Path(features_path).exists():
        print(f"Error: Features file not found: {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    # Filter by asset if specified
    if args.asset and "asset" in df.columns:
        df = df.filter(pl.col("asset") == args.asset)
    elif "asset" in df.columns and df["asset"].n_unique() > 1:
        print("Error: multiple assets in features file; specify --asset")
        return 1

    if "returns" not in df.columns:
        print("Error: 'returns' column not found in features file")
        return 1

    returns = df["returns"].drop_nulls().drop_nans().to_pandas()

    output = {}

    if args.method == "compare":
        comparison = compare_volatility_methods(returns)
        current = comparison.iloc[-1].to_dict()
        output["volatility_comparison"] = {
            k: (float(v) if v == v else None) for k, v in current.items()
        }
    else:
        if args.method == "ewma":
            vol = ewma_volatility(returns, span=args.span)
        elif args.method == "garch":
            vol = garch_volatility(returns)
        else:
            vol = historical_volatility(returns, window=args.span)

        last = float(vol.iloc[-1])
        output["current_volatility"] = last if last == last else None
        output["method"] = args.method

    if args.forecast:
        forecast = volatility_forecast(returns, method=args.method if args.method != "compare" else "ewma", span=args.span)
        output["forecast"] = {
            "current": forecast.current,
            "forecast_1d": forecast.forecast_1d,
            "forecast_5d": forecast.forecast_5d,
            "forecast_21d": forecast.forecast_21d,
            "half_life": forecast.half_life,
        }

    if args.cone:
        cone = volatility_cone(returns)
        output["volatility_cone"] = {
            "windows": cone.windows,
            "current": cone.current,
            "min": cone.min_vol,
            "max": cone.max_vol,
            "median": cone.median_vol,
        }

    if getattr(args, "range_estimators", False):
        from imst_quant.utils.volatility_forecast import (
            garman_klass_volatility,
            parkinson_volatility,
            rogers_satchell_volatility,
            yang_zhang_volatility,
        )

        missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
        if missing:
            print(f"Error: --range-estimators needs columns: {', '.join(missing)}")
            return 1
        ohlc = df.select(["open", "high", "low", "close"]).drop_nulls().to_pandas()
        o, h, lo, c = (ohlc[k] for k in ("open", "high", "low", "close"))
        if len(ohlc) <= args.span or args.span < 2:
            print(f"Error: need more than {args.span} OHLC rows (and --span >= 2) for range estimators")
            return 1
        estimators = {
            "parkinson": parkinson_volatility(h, lo, window=args.span),
            "garman_klass": garman_klass_volatility(o, h, lo, c, window=args.span),
            "rogers_satchell": rogers_satchell_volatility(o, h, lo, c, window=args.span),
            "yang_zhang": yang_zhang_volatility(o, h, lo, c, window=args.span),
        }
        output["range_estimators"] = {
            k: (float(v.iloc[-1]) if v.iloc[-1] == v.iloc[-1] else None) for k, v in estimators.items()
        }

    if args.json:
        print(json_module.dumps(output, indent=2))
    else:
        print("=== Volatility Analysis ===")
        print(f"Method: {args.method}")
        if output.get("current_volatility") is not None:
            print(f"Current Volatility: {output['current_volatility']:.2%}")
        elif "current_volatility" in output:
            print("Current Volatility: n/a (not enough data)")
        if "volatility_comparison" in output:
            print("\nVolatility Comparison (current):")
            for method, vol in output["volatility_comparison"].items():
                print(f"  {method}: {vol:.2%}" if vol is not None else f"  {method}: n/a")
        if "forecast" in output:
            f = output["forecast"]
            print(f"\nVolatility Forecast:")
            print(f"  1-day:  {f['forecast_1d']:.2%}")
            print(f"  5-day:  {f['forecast_5d']:.2%}")
            print(f"  21-day: {f['forecast_21d']:.2%}")
            if f.get("half_life"):
                print(f"  Half-life: {f['half_life']:.1f} days")
        if "volatility_cone" in output:
            print("\nVolatility Cone:")
            c = output["volatility_cone"]
            for i, w in enumerate(c["windows"]):
                print(f"  {w:3d}d: Current={c['current'][i]:.2%} | Range=[{c['min'][i]:.2%}, {c['max'][i]:.2%}] | Median={c['median'][i]:.2%}")
        if "range_estimators" in output:
            print(f"\nRange Estimators ({args.span}-bar, annualized):")
            for name, vol in output["range_estimators"].items():
                print(f"  {name}: {vol:.2%}" if vol is not None else f"  {name}: n/a")

    return 0


def cmd_distribution(args: argparse.Namespace) -> int:
    """Handle the distribution subcommand for returns distribution analysis.

    Analyzes return distribution statistics, normality, and tail risk.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.returns_distribution import (
        analyze_distribution,
        analyze_tails,
        distribution_summary,
        test_normality,
    )

    settings = Settings()
    features_path = args.features or str(Path(settings.data.gold_dir) / "features.parquet")

    if not Path(features_path).exists():
        print(f"Error: Features file not found: {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    asset_col = next((c for c in ("asset", "asset_id", "ticker") if c in df.columns), None)
    if args.asset and asset_col:
        df = df.filter(pl.col(asset_col) == args.asset)

    if "returns" not in df.columns:
        print("Error: 'returns' column not found in features file")
        return 1

    returns = df["returns"].cast(pl.Float64).drop_nulls()
    returns = returns.filter(returns.is_finite()).to_pandas()
    if len(returns) < 3:
        print(f"Error: Need at least 3 finite returns, got {len(returns)}")
        return 1

    output = {}

    # Basic distribution analysis
    stats = analyze_distribution(returns)
    output["distribution"] = {
        "mean": stats.mean,
        "std": stats.std,
        "skewness": stats.skewness,
        "kurtosis": stats.kurtosis,
        "min": stats.min_return,
        "max": stats.max_return,
        "n_observations": stats.n_observations,
    }

    if args.normality:
        normality = test_normality(returns)
        output["normality_tests"] = {
            "jarque_bera": {"statistic": normality.jarque_bera[0], "pvalue": normality.jarque_bera[1]},
            "kolmogorov_smirnov": {"statistic": normality.kolmogorov_smirnov[0], "pvalue": normality.kolmogorov_smirnov[1]},
            "is_normal_5pct": bool(normality.is_normal_5pct),
            "is_normal_1pct": bool(normality.is_normal_1pct),
        }
        if normality.shapiro_wilk:
            output["normality_tests"]["shapiro_wilk"] = {"statistic": normality.shapiro_wilk[0], "pvalue": normality.shapiro_wilk[1]}

    if args.tails:
        tails = analyze_tails(returns)
        output["tail_analysis"] = {
            "var_95": tails.var_95,
            "var_99": tails.var_99,
            "expected_shortfall_95": tails.expected_shortfall_95,
            "expected_shortfall_99": tails.expected_shortfall_99,
            "left_tail_ratio": tails.left_tail_ratio,
            "right_tail_ratio": tails.right_tail_ratio,
            "gain_loss_ratio": tails.gain_loss_ratio,
        }

    if args.json:
        print(json_module.dumps(output, indent=2))
    else:
        print("=== Returns Distribution Analysis ===")
        d = output["distribution"]
        print(f"Observations: {d['n_observations']}")
        print(f"Mean Return:  {d['mean']:.6f}")
        print(f"Std Dev:      {d['std']:.6f}")
        print(f"Skewness:     {d['skewness']:.4f}")
        print(f"Kurtosis:     {d['kurtosis']:.4f} (excess)")
        print(f"Range:        [{d['min']:.4f}, {d['max']:.4f}]")

        if "normality_tests" in output:
            print("\n--- Normality Tests ---")
            n = output["normality_tests"]
            print(f"Jarque-Bera:      stat={n['jarque_bera']['statistic']:.2f}, p={n['jarque_bera']['pvalue']:.4f}")
            print(f"K-S Test:         stat={n['kolmogorov_smirnov']['statistic']:.4f}, p={n['kolmogorov_smirnov']['pvalue']:.4f}")
            print(f"Normal at 5%:     {'Yes' if n['is_normal_5pct'] else 'No'}")

        if "tail_analysis" in output:
            print("\n--- Tail Risk Analysis ---")
            t = output["tail_analysis"]
            print(f"VaR 95%:          {t['var_95']:.4f}")
            print(f"VaR 99%:          {t['var_99']:.4f}")
            print(f"ES 95% (CVaR):    {t['expected_shortfall_95']:.4f}")
            print(f"ES 99% (CVaR):    {t['expected_shortfall_99']:.4f}")
            print(f"Gain/Loss Ratio:  {t['gain_loss_ratio']:.2f}")

    return 0


def cmd_signal(args: argparse.Namespace) -> int:
    """Handle the signal subcommand for signal backtesting.

    Backtests trading signals with performance metrics and optional
    decay analysis.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.signal_backtest import (
        backtest_signal,
        bootstrap_signal,
        signal_decay_analysis,
        signal_statistics,
        turnover_analysis,
    )

    settings = Settings()
    features_path = args.features or str(Path(settings.data.gold_dir) / "features.parquet")

    if not Path(features_path).exists():
        print(f"Error: Features file not found: {features_path}")
        return 1

    df = pl.read_parquet(features_path)

    if args.signal_col not in df.columns:
        print(f"Error: Signal column '{args.signal_col}' not found")
        return 1

    if args.returns_col not in df.columns:
        print(f"Error: Returns column '{args.returns_col}' not found")
        return 1

    # Drop incomplete rows jointly: dropping per column re-indexes each series,
    # so a null in one would pair every later signal with the wrong return.
    pairs = (
        df.select(
            pl.col(args.signal_col).cast(pl.Float64).alias("signal"),
            pl.col(args.returns_col).cast(pl.Float64).alias("returns"),
        )
        .drop_nulls()
        .filter(pl.col("signal").is_finite() & pl.col("returns").is_finite())
        .to_pandas()
    )
    if len(pairs) < 2:
        print(f"Error: Need at least 2 rows with both signal and return, got {len(pairs)}")
        return 1
    signal = pairs["signal"]
    returns = pairs["returns"]

    output = {}

    # Main backtest
    result = backtest_signal(signal, returns, transaction_cost=args.transaction_cost)
    output["backtest"] = {
        "total_return": result.total_return,
        "annualized_return": result.annualized_return,
        "volatility": result.volatility,
        "sharpe_ratio": result.sharpe_ratio,
        "max_drawdown": result.max_drawdown,
        "hit_rate": result.hit_rate,
        "profit_factor": result.profit_factor,
        "n_trades": result.n_trades,
        "avg_holding_period": result.avg_holding_period,
    }

    # Signal statistics
    stats = signal_statistics(signal)
    output["signal_stats"] = stats

    # Turnover analysis
    turnover = turnover_analysis(signal)
    output["turnover"] = turnover

    if args.decay:
        decay = signal_decay_analysis(signal, returns, max_lag=args.max_lag)
        output["decay_analysis"] = decay.to_dict(orient="records")

    if args.bootstrap > 0:
        bootstrap = bootstrap_signal(signal, returns, n_simulations=args.bootstrap)
        output["bootstrap"] = bootstrap

    if args.json:
        print(json_module.dumps(output, indent=2, default=float))
    else:
        print("=== Signal Backtest Results ===")
        b = output["backtest"]
        print(f"Total Return:       {b['total_return']:.2%}")
        print(f"Annualized Return:  {b['annualized_return']:.2%}")
        print(f"Volatility:         {b['volatility']:.2%}")
        print(f"Sharpe Ratio:       {b['sharpe_ratio']:.2f}")
        print(f"Max Drawdown:       {b['max_drawdown']:.2%}")
        print(f"Hit Rate:           {b['hit_rate']:.2%}")
        print(f"Profit Factor:      {b['profit_factor']:.2f}")
        print(f"Number of Trades:   {b['n_trades']}")
        print(f"Avg Holding Period: {b['avg_holding_period']:.1f} days")

        print("\n--- Signal Statistics ---")
        s = output["signal_stats"]
        print(f"Long %:  {s['pct_long']:.1%}")
        print(f"Short %: {s['pct_short']:.1%}")
        print(f"Flat %:  {s['pct_flat']:.1%}")

        if "decay_analysis" in output:
            print("\n--- Signal Decay (IC by lag) ---")
            for row in output["decay_analysis"][:10]:
                ic = row.get("information_coefficient", 0) or 0
                print(f"  Lag {row['lag']:2d}: IC={ic:.4f}")

        if "bootstrap" in output:
            print("\n--- Bootstrap Confidence Intervals ---")
            bs = output["bootstrap"]
            print(f"Sharpe 95% CI: [{bs['sharpe_ci_lower']:.2f}, {bs['sharpe_ci_upper']:.2f}]")
            print(f"Hit Rate 95% CI: [{bs['hit_rate_ci_lower']:.2%}, {bs['hit_rate_ci_upper']:.2%}]")

    return 0


def cmd_health(args: argparse.Namespace) -> int:
    """Check data pipeline health status.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.health_check import (
        check_data_freshness,
        check_pipeline_health,
        validate_data_coverage,
    )
    import json as json_module

    settings = Settings()
    data_dir = Path(settings.data.raw_dir).parent  # Get data/ directory

    if args.layer:
        # Check specific layer freshness
        freshness = check_data_freshness(
            data_dir,
            layer=args.layer,
            max_age_hours=args.max_age_hours
        )

        if args.json:
            print(json_module.dumps(freshness, indent=2))
        else:
            print(f"=== {args.layer.upper()} Layer Freshness ===")
            if freshness["fresh"]:
                print("✓ Data is fresh")
            else:
                print(f"✗ Data is stale: {freshness.get('reason', 'unknown')}")

            if freshness.get("latest_file"):
                print(f"Latest file: {freshness['latest_file']}")
                print(f"Age: {freshness['age_hours']:.1f} hours")
    else:
        # Check full pipeline health
        health = check_pipeline_health(data_dir, lookback_days=args.lookback_days)
        tickers = (
            [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
            if args.tickers
            else settings.market.equity_tickers
        )
        coverage = validate_data_coverage(data_dir, tickers)
        health["coverage"] = coverage
        if not coverage["valid"]:
            health["status"] = "warning"
            health["alerts"].append(coverage["reason"])
            health["recommendations"].append(
                "Run: imst ingest --market, then imst process --raw-to-bronze"
            )

        if args.json:
            print(json_module.dumps(health, indent=2))
        else:
            status_icon = "✓" if health["status"] == "healthy" else "⚠"
            print(f"=== Pipeline Health: {status_icon} {health['status'].upper()} ===")
            print(f"Checked at: {health['checked_at']}")
            print(f"\nData Layers (last {args.lookback_days} days):")

            for layer, info in health["layers"].items():
                if info["exists"]:
                    recent = "✓" if info["has_recent_data"] else "✗"
                    print(f"  {recent} {layer:12s}: {info['file_count']} files ({info['total_size_mb']} MB)")
                else:
                    print(f"  ✗ {layer:12s}: NOT FOUND")

            print("\nPrice Coverage (latest bar):")
            for ticker in tickers:
                print(f"  {ticker:12s}: {coverage['latest_date'].get(ticker) or 'NO DATA'}")

            if health["alerts"]:
                print("\n⚠ Alerts:")
                for alert in health["alerts"]:
                    print(f"  - {alert}")

            if health["recommendations"]:
                print("\n💡 Recommendations:")
                for rec in health["recommendations"]:
                    print(f"  - {rec}")

    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    """Show quick portfolio metrics summary.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    import pandas as pd
    import json as json_module

    settings = Settings()

    if args.features:
        features_path = Path(args.features)
    else:
        features_path = Path(settings.data.gold_dir) / "features.parquet"

    if not features_path.exists():
        print(f"Error: Features file not found: {features_path}")
        return 1

    df = pd.read_parquet(features_path)

    # Calculate summary metrics
    dates = df["date"] if "date" in df.columns else df.index
    summary = {
        "total_records": len(df),
        "date_range": {
            "start": str(dates.min()) if len(df) else "N/A",
            "end": str(dates.max()) if len(df) else "N/A",
        },
    }

    # Add returns statistics if available
    if "returns" in df.columns:
        returns = df["returns"].dropna()
        summary["returns_stats"] = {
            "mean_daily": float(returns.mean()),
            "std_daily": float(returns.std()),
            "sharpe_approx": float(returns.mean() / returns.std() * (252 ** 0.5)) if returns.std() > 0 else 0,
            "min": float(returns.min()),
            "max": float(returns.max()),
        }

    # Add ticker-level stats if available
    if "ticker" in df.columns:
        ticker_counts = df["ticker"].value_counts().head(args.top_n)
        summary["top_tickers"] = ticker_counts.to_dict()

    if args.json:
        print(json_module.dumps(summary, indent=2, default=str))
    else:
        print("=== Portfolio Summary ===")
        print(f"Total Records: {summary['total_records']:,}")
        print(f"Date Range: {summary['date_range']['start']} to {summary['date_range']['end']}")

        if "returns_stats" in summary:
            rs = summary["returns_stats"]
            print("\n--- Returns Statistics ---")
            print(f"Mean Daily Return: {rs['mean_daily']:.4%}")
            print(f"Daily Volatility:  {rs['std_daily']:.4%}")
            print(f"Sharpe Ratio:      {rs['sharpe_approx']:.2f}")
            print(f"Min Return:        {rs['min']:.4%}")
            print(f"Max Return:        {rs['max']:.4%}")

        if "top_tickers" in summary:
            print(f"\n--- Top {args.top_n} Tickers by Record Count ---")
            for ticker, count in summary["top_tickers"].items():
                print(f"  {ticker:6s}: {count:,} records")

    return 0


def cmd_exposure(args: argparse.Namespace) -> int:
    """Analyze portfolio concentration and exposure across dimensions.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.exposure_analysis import (
        ExposureAnalyzer,
        format_exposure_report,
    )
    import polars as pl
    import json as json_module

    settings = Settings()

    if args.portfolio:
        portfolio_path = Path(args.portfolio)
    else:
        # Default: try to load from gold directory
        portfolio_path = Path(settings.data.gold_dir) / "portfolio.parquet"

    if not portfolio_path.exists():
        print(f"Error: Portfolio file not found: {portfolio_path}")
        print("Expected columns: [symbol, weight, sector, asset_type, geography (optional)]")
        return 1

    try:
        portfolio_df = pl.read_parquet(portfolio_path)
    except Exception as e:
        print(f"Error reading portfolio file: {e}")
        return 1

    try:
        analyzer = ExposureAnalyzer(portfolio_df)
        metrics = analyzer.analyze(include_geography=args.geography)

        # Get concentration risks
        risks = analyzer.identify_concentration_risks(
            sector_threshold=args.sector_threshold,
            single_threshold=args.position_threshold,
        )

        # Get diversification score
        div_score = analyzer.get_diversification_score()

        if args.json:
            output = {
                "sector_exposure": metrics.by_sector,
                "asset_type_exposure": metrics.by_asset_type,
                "geography_exposure": metrics.by_geography,
                "herfindahl_index": metrics.herfindahl_index,
                "max_single_exposure": metrics.max_single_exposure,
                "top5_concentration": metrics.concentration_ratio_top5,
                "diversification_score": div_score,
                "concentration_risks": risks,
            }
            print(json_module.dumps(output, indent=2, default=str))
        else:
            # Print formatted report
            print(format_exposure_report(metrics))
            print()
            print(f"Diversification Score: {div_score:.1f}/100")

            if risks:
                print("\n⚠️  Concentration Risks Identified:")
                for risk in risks:
                    print(f"  - {risk}")
            else:
                print("\n✓ No concentration risks detected")

    except Exception as e:
        print(f"Error analyzing exposure: {e}")
        return 1

    return 0


def cmd_risk_metrics(args: argparse.Namespace) -> int:
    """Calculate comprehensive portfolio risk metrics.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.risk_metrics import calculate_all_metrics
    import math
    import polars as pl
    import json as json_module

    settings = Settings()

    if args.returns:
        returns_path = Path(args.returns)
    else:
        returns_path = Path(settings.data.gold_dir) / "returns.parquet"

    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns] or specify with --return-col")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    df = df.filter(pl.col(args.return_col).is_finite())
    if df.height < 2:
        print(f"Error: Need at least 2 finite values in '{args.return_col}'")
        return 1

    try:
        metrics = calculate_all_metrics(
            df,
            risk_free_rate=args.risk_free_rate,
            periods_per_year=args.periods,
            var_confidence=args.var_confidence,
            return_col=args.return_col,
        )

        if args.json:
            # inf (no losses) is not valid JSON; emit null instead.
            print(json_module.dumps(
                {k: (v if math.isfinite(v) else None) for k, v in metrics.items()}, indent=2))
        else:
            print("\n=== Portfolio Risk Metrics ===\n")
            print(f"Total Return:        {metrics['total_return']:>10.2%}")
            print(f"Annualized Return:   {metrics['annualized_return']:>10.2%}")
            print(f"Annualized Vol:      {metrics['volatility']:>10.2%}")
            print()
            print(f"Sharpe Ratio:        {metrics['sharpe']:>10.3f}")
            print(f"Sharpe (Lo autocorr):{metrics['lo_sharpe']:>10.3f}")
            print(f"Sortino Ratio:       {metrics['sortino']:>10.3f}")
            print(f"Calmar Ratio:        {metrics['calmar']:>10.3f}")
            print(f"Burke Ratio:         {metrics['burke']:>10.3f}")
            print(f"Martin Ratio (UPI):  {metrics['martin']:>10.3f}")
            print(f"Pain Ratio:          {metrics['pain']:>10.3f}")
            print(f"Sterling (3 worst):  {metrics['sterling']:>10.3f}")
            print()
            print(f"Omega Ratio:         {metrics['omega']:>10.3f}")
            print(f"Gain to Pain:        {metrics['gain_to_pain']:>10.3f}")
            print(f"Upside Potential:    {metrics['upside_potential']:>10.3f}")
            print(f"Tail Ratio (95/5):   {metrics['tail_ratio']:>10.3f}")
            print(f"Rachev Ratio (5%):   {metrics['rachev']:>10.3f}")
            print(f"Profit Factor:       {metrics['profit_factor']:>10.3f}")
            print(f"Common Sense Ratio:  {metrics['common_sense']:>10.3f}")
            print()
            print(f"Max Drawdown:        {metrics['max_drawdown']:>10.2%}")
            print(f"Ulcer Index:         {metrics['ulcer_index']:>10.2%}")
            print(f"Longest Underwater:  {int(metrics['max_dd_duration']):>10d} bars")
            print(f"VaR ({args.var_confidence:.0%}):        {metrics['var']:>10.2%}")
            print()

            # Risk assessment
            sharpe_rating = "Excellent" if metrics['sharpe'] > 2 else "Good" if metrics['sharpe'] > 1 else "Fair" if metrics['sharpe'] > 0 else "Poor"
            print(f"Risk Rating:         {sharpe_rating} (based on Sharpe ratio)")

    except Exception as e:
        print(f"Error calculating risk metrics: {e}")
        return 1

    return 0


def cmd_sectors(args: argparse.Namespace) -> int:
    """Report sector-level sentiment, rotation signals and dispersion.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.sector_sentiment import sector_sentiment_summary

    if args.threshold < 0:
        print(f"Error: --threshold must be non-negative, got {args.threshold}")
        return 1

    sentiment_path = (
        Path(args.sentiment)
        if args.sentiment
        else Path(Settings().data.sentiment_dir) / "sentiment_aggregates.parquet"
    )
    if not sentiment_path.exists():
        print(f"Error: Sentiment file not found: {sentiment_path}")
        return 1
    try:
        df = pl.read_parquet(sentiment_path)
    except Exception as e:
        print(f"Error reading sentiment file: {e}")
        return 1

    if args.asset_col:
        asset_col = args.asset_col
    elif "asset_id" in df.columns:
        asset_col = "asset_id"
    else:
        asset_col = "ticker"
    for column in (asset_col, args.sentiment_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in sentiment file")
            print(f"Available columns: {df.columns}")
            return 1

    df = df.filter(pl.col(args.sentiment_col).is_finite())
    if args.date_col in df.columns:
        df = df.sort(args.date_col).group_by(asset_col, maintain_order=True).last()
    df = df.select(
        pl.col(asset_col).cast(pl.Utf8).str.to_uppercase().alias("ticker"),
        pl.col(args.sentiment_col).cast(pl.Float64).alias("sentiment"),
    )

    summary = sector_sentiment_summary(df, rotation_threshold=args.threshold)
    if not summary["sector_metrics"]:
        print("Error: No assets with finite sentiment map to a known sector")
        return 1

    if args.json:
        print(json_module.dumps(summary, indent=2))
        return 0

    cov = summary["coverage"]
    rot = summary["rotation_signal"]
    print(
        f"\nSector sentiment  {cov['mapped_tickers']}/{cov['total_tickers']} assets "
        f"mapped, {cov['sectors_covered']} sectors"
    )
    print("=" * 66)
    print(f"{'Sector':<24}{'Avg':>8}{'N':>5}{'Bull':>8}{'Bear':>8}  Best/Worst")
    print("-" * 66)
    for s in sorted(summary["sector_metrics"], key=lambda s: -s["avg_sentiment"]):
        print(
            f"{s['sector']:<24}{s['avg_sentiment']:>+8.3f}{s['num_assets']:>5}"
            f"{s['bullish_pct']:>7.0f}%{s['bearish_pct']:>7.0f}%  "
            f"{s['strongest_ticker']}/{s['weakest_ticker']}"
        )
    print("-" * 66)
    print(f"Overweight:  {', '.join(rot['overweight_sectors']) or '-'}")
    print(f"Underweight: {', '.join(rot['underweight_sectors']) or '-'}")
    print(f"Rotation strength: {rot['rotation_strength']:.2f}  "
          f"Dispersion: {summary['dispersion']['dispersion']:.3f}")
    print(summary["dispersion"]["interpretation"])
    return 0


def _equity_stats(x, periods: int) -> dict:
    """Total return, annualized vol, Sharpe and max drawdown of a return series."""
    import numpy as np

    eq = np.cumprod(1 + x)
    dd = 1 - eq / np.maximum.accumulate(np.maximum(eq, 1.0))
    std = float(np.std(x, ddof=1))
    return {
        "total_return": float(eq[-1] - 1),
        "volatility_annualized": std * float(np.sqrt(periods)),
        "sharpe": float(np.mean(x) / std * np.sqrt(periods)) if std > 0 else 0.0,
        "max_drawdown": float(dd.max()),
    }


def cmd_circuitbreaker(args: argparse.Namespace) -> int:
    """Compare a strategy with and without a tiered drawdown circuit breaker.

    The breaker watches the raw strategy's drawdown; the position scale it
    recommends after period t-1 is applied to the return of period t, so the
    managed series never uses information from the bar it trades.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.drawdown_circuit_breaker import simulate_circuit_breaker

    try:
        levels = [float(x) for x in args.thresholds.split(",")]
    except ValueError:
        levels = []
    if len(levels) != 4 or not 0 < levels[0] <= levels[1] <= levels[2] <= levels[3] <= 1:
        print(
            f"Error: --thresholds must be 4 increasing values in (0, 1], got {args.thresholds!r}"
        )
        return 1
    if args.cooldown < 0:
        print(f"Error: --cooldown must be non-negative, got {args.cooldown}")
        return 1

    returns_path = (
        Path(args.returns)
        if args.returns
        else Path(Settings().data.gold_dir) / "returns.parquet"
    )
    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        return 1
    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1
    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    r = df[args.return_col].drop_nulls().drop_nans().to_numpy().astype(float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        print(f"Error: Need at least 2 finite values in '{args.return_col}'")
        return 1

    equity = np.cumprod(1 + r)
    drawdown = 1 - equity / np.maximum.accumulate(np.maximum(equity, 1.0))
    states = simulate_circuit_breaker(
        drawdown.tolist(),
        warning_threshold=levels[0],
        reduce_threshold=levels[1],
        hedge_threshold=levels[2],
        halt_threshold=levels[3],
        cooldown_periods=args.cooldown,
    )
    scale = np.r_[1.0, [s.position_scale for s in states[:-1]]]
    managed = r * scale

    actions = [s.current_action.value for s in states]
    output = {
        "observations": len(r),
        "thresholds": dict(zip(("warning", "reduce", "hedge", "halt"), levels)),
        "cooldown": args.cooldown,
        "raw": _equity_stats(r, args.periods),
        "managed": _equity_stats(managed, args.periods),
        "time_in_action": {
            a: actions.count(a) / len(actions)
            for a in ("normal", "warning", "reduce", "hedge", "halt")
        },
        "halts": sum(1 for prev, cur in zip(["normal", *actions], actions)
                     if cur == "halt" and prev != "halt"),
        "average_exposure": float(scale.mean()),
        "current_action": actions[-1],
        "current_position_scale": states[-1].position_scale,
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    raw, man = output["raw"], output["managed"]
    print(f"\nDrawdown circuit breaker  obs={len(r)}  cooldown={args.cooldown}")
    print("=" * 46)
    print(f"{'':<16}{'Raw':>14}{'Managed':>14}")
    print(f"{'Total return':<16}{raw['total_return']:>14.2%}{man['total_return']:>14.2%}")
    print(f"{'Ann. vol':<16}{raw['volatility_annualized']:>14.2%}"
          f"{man['volatility_annualized']:>14.2%}")
    print(f"{'Sharpe':<16}{raw['sharpe']:>14.2f}{man['sharpe']:>14.2f}")
    print(f"{'Max drawdown':<16}{raw['max_drawdown']:>14.2%}{man['max_drawdown']:>14.2%}")
    print("-" * 46)
    print("Time in action: " + "  ".join(
        f"{a} {p:.0%}" for a, p in output["time_in_action"].items() if p
    ))
    print(f"Halts: {output['halts']}  Avg exposure: {output['average_exposure']:.0%}")
    print(f"Now: {output['current_action'].upper()} "
          f"(position scale {output['current_position_scale']:.0%})")
    return 0


def cmd_ddscale(args: argparse.Namespace) -> int:
    """Compare a strategy with and without drawdown-based position scaling.

    The scale factor is computed from the raw strategy's drawdown after
    period t-1 and applied to the return of period t (no look-ahead).

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.drawdown_position_scaling import ScalingConfig, get_scaling_state

    if not 0 < args.max_drawdown <= 1:
        print(f"Error: --max-drawdown must be in (0, 1], got {args.max_drawdown}")
        return 1
    if not 0 <= args.floor <= 1:
        print(f"Error: --floor must be in [0, 1], got {args.floor}")
        return 1
    if not 0 < args.kill_switch <= 1:
        print(f"Error: --kill-switch must be in (0, 1], got {args.kill_switch}")
        return 1

    returns_path = (
        Path(args.returns)
        if args.returns
        else Path(Settings().data.gold_dir) / "returns.parquet"
    )
    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        return 1
    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1
    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    r = df[args.return_col].drop_nulls().drop_nans().to_numpy().astype(float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        print(f"Error: Need at least 2 finite values in '{args.return_col}'")
        return 1

    equity = np.cumprod(1 + r)
    hwm = np.maximum.accumulate(np.maximum(equity, 1.0))
    methods = ["linear", "convex", "concave", "step"] if args.method == "all" else [args.method]

    results = {}
    for method in methods:
        config = ScalingConfig(
            method=method, max_drawdown=args.max_drawdown,
            floor=args.floor, kill_switch=args.kill_switch,
        )
        states = [get_scaling_state(e, h, config) for e, h in zip(equity, hwm)]
        scale = np.r_[1.0, [st.scale_factor for st in states[:-1]]]
        results[method] = {
            **_equity_stats(r * scale, args.periods),
            "average_exposure": float(scale.mean()),
            "time_halted": float(np.mean([st.is_halted for st in states])),
            "current_scale": states[-1].scale_factor,
        }

    output = {
        "observations": len(r),
        "max_drawdown_param": args.max_drawdown,
        "floor": args.floor,
        "kill_switch": args.kill_switch,
        "current_drawdown": float(1 - equity[-1] / hwm[-1]),
        "raw": _equity_stats(r, args.periods),
        "scaled": results,
        "best_sharpe_method": max(results, key=lambda m: results[m]["sharpe"]),
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    width = 16 + 12 * (len(methods) + 1)
    print(f"\nDrawdown position scaling  obs={len(r)}  "
          f"max_dd={args.max_drawdown:.0%}  floor={args.floor:.0%}  "
          f"kill={args.kill_switch:.0%}")
    print("=" * width)
    print(f"{'':<16}{'Raw':>12}" + "".join(f"{m.title():>12}" for m in methods))
    rows = [
        ("Total return", "total_return", "{:>12.2%}"),
        ("Ann. vol", "volatility_annualized", "{:>12.2%}"),
        ("Sharpe", "sharpe", "{:>12.2f}"),
        ("Max drawdown", "max_drawdown", "{:>12.2%}"),
    ]
    for label, key, fmt in rows:
        print(f"{label:<16}" + fmt.format(output["raw"][key])
              + "".join(fmt.format(results[m][key]) for m in methods))
    print(f"{'Avg exposure':<16}{1:>12.0%}"
          + "".join(f"{results[m]['average_exposure']:>12.0%}" for m in methods))
    print("-" * width)
    print(f"Current drawdown {output['current_drawdown']:.2%}  ->  scale: " + "  ".join(
        f"{m} {results[m]['current_scale']:.0%}" for m in methods
    ))
    print(f"Best Sharpe: {output['best_sharpe_method']}")
    return 0


def cmd_options(args: argparse.Namespace) -> int:
    """Price a European option with Black-Scholes and report its Greeks.

    With ``--market-price`` the volatility is solved for (implied vol) and
    the Greeks are evaluated at that implied vol.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or no IV solution).
    """
    import json as json_module

    from imst_quant.utils.options_strategies import (
        BlackScholesModel,
        ImpliedVolatilityCalculator,
        OptionType,
    )

    if args.spot <= 0 or args.strike <= 0:
        print("Error: --spot and --strike must be positive")
        return 1
    if args.days < 0:
        print(f"Error: --days must be non-negative, got {args.days}")
        return 1
    t = args.days / 365

    if args.market_price is not None:
        if args.type == "both":
            print("Error: --market-price needs --type call or --type put")
            return 1
        if args.market_price <= 0 or t == 0:
            print("Error: implied vol needs a positive --market-price and --days > 0")
            return 1
        if args.div:
            print("Error: implied vol solver does not support --div")
            return 1
        vol = ImpliedVolatilityCalculator.calculate_iv(
            args.market_price, args.spot, args.strike, t, args.rate,
            option_type=OptionType(args.type),
        )
        if vol is None:
            print("Error: implied vol did not converge (price outside no-arbitrage bounds?)")
            return 1
    elif args.vol is None or args.vol <= 0:
        print("Error: --vol must be positive (or pass --market-price)")
        return 1
    else:
        vol = args.vol

    kinds = ["call", "put"] if args.type == "both" else [args.type]
    legs = {}
    for kind in kinds:
        ot = OptionType(kind)
        price = BlackScholesModel.price(args.spot, args.strike, t, vol, args.rate, args.div, ot)
        greeks = BlackScholesModel.greeks(args.spot, args.strike, t, vol, args.rate, args.div, ot)
        intrinsic = max(args.spot - args.strike, 0) if kind == "call" else max(args.strike - args.spot, 0)
        legs[kind] = {
            "price": float(price),
            "intrinsic": float(intrinsic),
            "time_value": float(price - intrinsic),
            **{k: float(v) for k, v in greeks.items()},
        }

    output = {
        "spot": args.spot,
        "strike": args.strike,
        "days": args.days,
        "volatility": float(vol),
        "implied": args.market_price is not None,
        "rate": args.rate,
        "dividend_yield": args.div,
        "options": legs,
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    vol_label = "implied vol" if output["implied"] else "vol"
    print(f"\nBlack-Scholes  S={args.spot:g}  K={args.strike:g}  {args.days:g}d  "
          f"{vol_label}={vol:.2%}  r={args.rate:.2%}  q={args.div:.2%}")
    print("=" * (14 + 14 * len(kinds)))
    print(f"{'':<14}" + "".join(f"{k.title():>14}" for k in kinds))
    for key, fmt in [("price", "{:>14.4f}"), ("intrinsic", "{:>14.4f}"),
                     ("time_value", "{:>14.4f}"), ("delta", "{:>14.4f}"),
                     ("gamma", "{:>14.5f}"), ("vega", "{:>14.4f}"),
                     ("theta", "{:>14.4f}"), ("rho", "{:>14.4f}")]:
        print(f"{key.replace('_', ' ').title():<14}" + "".join(fmt.format(legs[k][key]) for k in kinds))
    print("-" * (14 + 14 * len(kinds)))
    print("vega/rho per 1 point, theta per calendar day")
    return 0


def cmd_var_backtest(args: argparse.Namespace) -> int:
    """Backtest a VaR model using Kupiec and Christoffersen tests.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.var_backtesting import (
        rolling_historical_var,
        var_backtest_summary,
    )
    import polars as pl
    import json as json_module

    settings = Settings()

    if args.returns:
        returns_path = Path(args.returns)
    else:
        returns_path = Path(settings.data.gold_dir) / "returns.parquet"

    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns] or specify with --return-col")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    returns = df[args.return_col].to_numpy()

    try:
        if args.var_col:
            if args.var_col not in df.columns:
                print(f"Error: Column '{args.var_col}' not found in returns file")
                print(f"Available columns: {df.columns}")
                return 1
            var_forecasts = df[args.var_col].to_numpy()
        else:
            var_forecasts = rolling_historical_var(
                returns, window=args.window, confidence_level=args.var_confidence
            )

        summary = var_backtest_summary(
            returns, var_forecasts, confidence_level=args.var_confidence
        )

        if args.json:
            print(json_module.dumps(summary, indent=2, default=float))
        else:
            print("\n=== VaR Backtest Summary ===\n")
            print(f"Observations:        {summary['num_observations']:>10}")
            print(f"Violations:          {summary['num_violations']:>10}")
            print(f"Violation Rate:      {summary['violation_rate']:>10.2%}")
            print(f"Expected Rate:       {summary['expected_rate']:>10.2%}")
            print()
            kupiec = summary["kupiec_pof"]
            print(f"Kupiec POF LR-stat:  {kupiec['lr_statistic']:>10.3f}  (p={kupiec['p_value']:.3f})")
            indep = summary["christoffersen_independence"]
            print(f"Independence LR-stat:{indep['lr_statistic']:>10.3f}  (p={indep['p_value']:.3f})")
            print()
            verdict = "ADEQUATE" if summary["model_adequate"] else "INADEQUATE"
            print(f"Model Verdict:       {verdict}")

    except Exception as e:
        print(f"Error running VaR backtest: {e}")
        return 1

    return 0


def cmd_deflated_sharpe(args: argparse.Namespace) -> int:
    """Compute the Deflated Sharpe Ratio for a return series.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.deflated_sharpe import deflated_sharpe_ratio_from_returns
    import polars as pl
    import json as json_module

    settings = Settings()

    if args.returns:
        returns_path = Path(args.returns)
    else:
        returns_path = Path(settings.data.gold_dir) / "returns.parquet"

    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns] or specify with --return-col")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    returns = df[args.return_col].to_numpy()

    try:
        result = deflated_sharpe_ratio_from_returns(
            returns, n_trials=args.n_trials, periods_per_year=args.periods
        )

        if args.json:
            print(json_module.dumps(result, indent=2, default=float))
        else:
            print("\n=== Deflated Sharpe Ratio ===\n")
            print(f"Observations:          {result['n_observations']:>10}")
            print(f"Trials:                 {result['n_trials']:>10}")
            print(f"Sharpe Ratio:          {result['sharpe_ratio']:>10.4f}")
            print(f"Expected Max Sharpe:   {result['expected_max_sharpe']:>10.4f}")
            print(f"Sharpe StdErr:         {result['sharpe_stderr']:>10.4f}")
            print(f"Deflated Sharpe Ratio: {result['deflated_sharpe_ratio']:>10.4f}")
            mintrl = result["min_track_record_length"]
            mintrl_str = "never" if mintrl == float("inf") else f"{mintrl:.0f}"
            print(f"Min Track Record:      {mintrl_str:>10}  observations for DSR >= 0.95")
            print()
            verdict = "SKILL LIKELY GENUINE" if result["deflated_sharpe_ratio"] > 0.95 else "INSUFFICIENT EVIDENCE OF SKILL"
            print(f"Verdict: {verdict}")

    except Exception as e:
        print(f"Error computing Deflated Sharpe Ratio: {e}")
        return 1

    return 0


def cmd_alpha(args: argparse.Namespace) -> int:
    """Report benchmark-relative alpha metrics for a strategy.

    Reads a strategy return series and a benchmark return series and prints
    Jensen's alpha, information ratio, Treynor ratio, appraisal ratio, M2,
    upside/downside capture and a skill-vs-luck assessment.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.alpha_metrics import AlphaMetrics
    import polars as pl
    import json as json_module

    settings = Settings()

    if args.returns:
        returns_path = Path(args.returns)
    else:
        returns_path = Path(settings.data.gold_dir) / "returns.parquet"

    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns, benchmark_returns]")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    if args.benchmark:
        benchmark_path = Path(args.benchmark)
        if not benchmark_path.exists():
            print(f"Error: Benchmark file not found: {benchmark_path}")
            return 1
        try:
            benchmark_df = pl.read_parquet(benchmark_path)
        except Exception as e:
            print(f"Error reading benchmark file: {e}")
            return 1
    else:
        benchmark_df = df

    if args.benchmark_col not in benchmark_df.columns:
        print(f"Error: Column '{args.benchmark_col}' not found in benchmark data")
        print(f"Available columns: {benchmark_df.columns}")
        return 1

    strategy = df[args.return_col].to_pandas()
    benchmark = benchmark_df[args.benchmark_col].to_pandas()

    if len(strategy) != len(benchmark):
        print(
            f"Error: Strategy has {len(strategy)} observations but benchmark has "
            f"{len(benchmark)}; the two series must be aligned"
        )
        return 1

    # Drop a period from both series if either side is null/NaN/inf (pairwise, keeps alignment)
    import numpy as np

    finite = np.isfinite(strategy.to_numpy(dtype=float)) & np.isfinite(benchmark.to_numpy(dtype=float))
    strategy = strategy[finite].reset_index(drop=True)
    benchmark = benchmark[finite].reset_index(drop=True)

    if len(strategy) < 2:
        print("Error: Need at least 2 observations to compute alpha metrics")
        return 1

    metrics = AlphaMetrics(strategy, benchmark, risk_free_rate=args.risk_free_rate)

    try:
        capture = metrics.calculate_capture_ratios()
        skill = metrics.calculate_skill_vs_luck(
            n_simulations=args.simulations, seed=args.seed
        )
        result = {
            "observations": len(strategy),
            "jensens_alpha": metrics.calculate_jensens_alpha(),
            "beta": metrics._calculate_beta(),
            "information_ratio": metrics.calculate_information_ratio(),
            "treynor_ratio": metrics.calculate_treynor_ratio(),
            "appraisal_ratio": metrics.calculate_appraisal_ratio(),
            "m2_alpha_pct": metrics.calculate_m2_alpha(),
            "upside_capture": capture["upside_capture"],
            "downside_capture": capture["downside_capture"],
            "capture_ratio": capture["capture_ratio"],
            "observed_sharpe": skill["observed_sharpe"],
            "probabilistic_sharpe_ratio": skill["probabilistic_sharpe_ratio"],
            "skill_probability": skill["skill_probability"],
        }
    except Exception as e:
        print(f"Error computing alpha metrics: {e}")
        return 1

    if args.json:
        print(json_module.dumps(result, indent=2, default=float))
    else:
        print("\n=== Alpha Metrics ===\n")
        print(f"Observations:          {result['observations']:>10}")
        print(f"Jensen's Alpha (ann):  {result['jensens_alpha']:>10.4f}")
        print(f"Beta:                  {result['beta']:>10.4f}")
        print(f"Information Ratio:     {result['information_ratio']:>10.4f}")
        print(f"Treynor Ratio:         {result['treynor_ratio']:>10.4f}")
        print(f"Appraisal Ratio:       {result['appraisal_ratio']:>10.4f}")
        print(f"M2 Alpha (%):          {result['m2_alpha_pct']:>10.4f}")
        print()
        print(f"Upside Capture (%):    {result['upside_capture']:>10.2f}")
        print(f"Downside Capture (%):  {result['downside_capture']:>10.2f}")
        print(f"Capture Ratio:         {result['capture_ratio']:>10.4f}")
        print()
        print(f"Observed Sharpe (ann): {result['observed_sharpe']:>10.4f}")
        print(f"Prob. Sharpe Ratio:    {result['probabilistic_sharpe_ratio']:>10.4f}")
        print(f"Skill Probability:     {result['skill_probability']:>10.4f}")

    return 0


def cmd_hurst(args: argparse.Namespace) -> int:
    """Estimate the Hurst exponent and variance ratios for a return series.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.hurst_exponent import analyze_hurst
    import polars as pl
    import json as json_module

    settings = Settings()

    if args.returns:
        returns_path = Path(args.returns)
    else:
        returns_path = Path(settings.data.gold_dir) / "returns.parquet"

    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns] or specify with --return-col")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    returns = df[args.return_col].to_numpy()

    try:
        lags = tuple(int(x) for x in args.lags.split(","))
    except ValueError:
        print(f"Error: Invalid --lags value '{args.lags}', expected e.g. 2,5,10")
        return 1

    try:
        result = analyze_hurst(returns, variance_ratio_lags=lags)

        if args.json:
            print(json_module.dumps(result, indent=2, default=float))
        else:
            print("\n=== Hurst Exponent Analysis ===\n")
            print(f"Observations:        {result['n_observations']:>10}")
            print(f"Hurst (R/S):         {result['hurst_rs']:>10.4f}  (fit R2 {result['hurst_rs_r_squared']:.3f})")
            print(f"Hurst (R/S, A-L):    {result['hurst_rs_corrected']:>10.4f}  (small-sample bias removed)")
            print(f"Hurst (agg var):     {result['hurst_aggvar']:>10.4f}")
            print(f"Regime:              {result['regime']:>15}")
            print("\nVariance ratio tests:")
            for vr in result["variance_ratios"]:
                print(
                    f"  lag {vr['lag']:>3}: VR {vr['variance_ratio']:.4f}  "
                    f"z {vr['z_score']:+.2f}  p {vr['p_value']:.4f}  -> {vr['interpretation']}"
                )
            print()

    except Exception as e:
        print(f"Error computing Hurst analysis: {e}")
        return 1

    return 0


def cmd_meanreversion(args: argparse.Namespace) -> int:
    """Test a price or spread series for mean-reverting behaviour.

    Unlike `hurst`, which characterises a *return* series, this operates on
    price levels: it is the check you run on a pair spread before trading it.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.utils.mean_reversion import rolling_hurst, test_mean_reversion
    import polars as pl
    import json as json_module

    prices_path = Path(args.prices)

    if not prices_path.exists():
        print(f"Error: Prices file not found: {prices_path}")
        return 1

    try:
        df = pl.read_parquet(prices_path)
    except Exception as e:
        print(f"Error reading prices file: {e}")
        return 1

    if args.price_col not in df.columns:
        print(f"Error: Column '{args.price_col}' not found in prices file")
        print(f"Available columns: {df.columns}")
        return 1

    # Spreads can be negative, so only non-finite values are dropped
    prices = df[args.price_col].cast(pl.Float64).drop_nulls()
    prices = prices.filter(prices.is_finite())

    if len(prices) < 30:
        print(f"Error: Need at least 30 observations, got {len(prices)}")
        return 1

    if args.rolling_window is not None and args.rolling_window < 2:
        print(f"Error: --rolling-window must be at least 2, got {args.rolling_window}")
        return 1

    try:
        result = test_mean_reversion(prices)

        payload = {
            "observations": len(prices),
            "half_life": result.half_life,
            "hurst_exponent": result.hurst_exponent,
            "adf_statistic": result.adf_statistic,
            "adf_pvalue": result.adf_pvalue,
            "variance_ratio": result.variance_ratio,
            "is_mean_reverting": result.is_mean_reverting,
            "confidence": result.confidence,
        }

        if args.rolling_window is not None:
            if args.rolling_window > len(prices):
                print(
                    f"Error: --rolling-window {args.rolling_window} exceeds "
                    f"the {len(prices)} available observations"
                )
                return 1
            rolling = rolling_hurst(prices, window=args.rolling_window)
            hurst_series = rolling["hurst"]
            payload["rolling_hurst"] = {
                "window": args.rolling_window,
                "latest": float(hurst_series[-1]),
                "mean": float(hurst_series.mean()),
                "min": float(hurst_series.min()),
                "max": float(hurst_series.max()),
                "pct_mean_reverting": float((hurst_series < 0.5).mean()),
            }

        if args.json:
            print(json_module.dumps(payload, indent=2, default=float))
        else:
            half_life = payload["half_life"]
            half_life_text = "inf" if half_life == float("inf") else f"{half_life:.2f}"

            print("\n=== Mean Reversion Analysis ===\n")
            print(f"Observations:        {payload['observations']:>10}")
            print(f"Half-life (periods): {half_life_text:>10}")
            print(f"Hurst exponent:      {payload['hurst_exponent']:>10.4f}  (<0.5 mean-reverting)")
            print(f"ADF statistic:       {payload['adf_statistic']:>10.4f}")
            print(f"ADF p-value:         {payload['adf_pvalue']:>10.4f}  (<0.10 rejects unit root)")
            print(f"Variance ratio:      {payload['variance_ratio']:>10.4f}  (<1 mean-reverting)")
            print()
            verdict = "YES" if payload["is_mean_reverting"] else "NO"
            print(f"Mean reverting:      {verdict:>10}  (confidence: {payload['confidence']})")

            if "rolling_hurst" in payload:
                roll = payload["rolling_hurst"]
                print(f"\nRolling Hurst (window {roll['window']}):")
                print(f"  latest {roll['latest']:.4f}   mean {roll['mean']:.4f}   "
                      f"range [{roll['min']:.4f}, {roll['max']:.4f}]")
                print(f"  mean-reverting in {roll['pct_mean_reverting']:.1%} of windows")
            print()

    except Exception as e:
        print(f"Error computing mean reversion analysis: {e}")
        return 1

    return 0


def cmd_turbulence(args: argparse.Namespace) -> int:
    """Compute the turbulence index and absorption ratio for multi-asset returns.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.utils.turbulence_index import (
        absorption_ratio,
        rolling_absorption_ratio,
        turbulence_index,
        turbulence_regimes,
    )
    import polars as pl
    import json as json_module

    returns_path = Path(args.returns)
    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    numeric_cols = [
        c for c, dt in zip(df.columns, df.dtypes) if dt.is_numeric()
    ]
    if len(numeric_cols) < 2:
        print(f"Error: Need at least 2 numeric asset columns, found {numeric_cols}")
        return 1

    matrix = df.select(numeric_cols).to_numpy()

    try:
        turb = turbulence_index(matrix, lookback=args.lookback)
        regimes = turbulence_regimes(turb["turbulence"], quantile=args.quantile)
        absorption = absorption_ratio(matrix)
        rolling = (
            rolling_absorption_ratio(matrix, window=args.ar_window)
            if args.ar_window
            else None
        )

        if args.json:
            payload = {
                "assets": numeric_cols,
                "turbulence": {k: v for k, v in turb.items() if k != "turbulence"},
                "regimes": {k: v for k, v in regimes.items() if k != "is_turbulent"},
                "absorption": {
                    k: v for k, v in absorption.items() if k != "eigenvalue_share"
                },
            }
            if rolling:
                payload["rolling_absorption"] = {
                    k: v for k, v in rolling.items() if k != "absorption_ratios"
                }
            print(json_module.dumps(payload, indent=2, default=float))
        else:
            print("\n=== Market Turbulence ===\n")
            print(f"Assets:                {len(numeric_cols):>10}")
            print(f"Mean turbulence:       {turb['mean_turbulence']:>10.3f}")
            print(f"Max turbulence:        {turb['max_turbulence']:>10.3f}")
            print(f"Current turbulence:    {turb['current_turbulence']:>10.3f}")
            print(f"Turbulent periods:     {regimes['n_turbulent']:>10} ({regimes['pct_turbulent']:.1%})")
            print(f"Currently turbulent:   {'YES' if regimes['currently_turbulent'] else 'no':>10}")
            print(f"Absorption ratio:      {absorption['absorption_ratio']:>10.3f}  (top {absorption['n_components']} of {absorption['n_assets']} components)")
            if rolling:
                print(f"Rolling AR ({rolling['window']}):      {rolling['current_ratio']:>10.3f}  trend: {rolling['trend']}")
            print()

    except Exception as e:
        print(f"Error computing turbulence: {e}")
        return 1

    return 0


def cmd_changepoint(args: argparse.Namespace) -> int:
    """Detect mean-shift and volatility change points in a return series.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.change_point import analyze_change_points
    import numpy as np
    import polars as pl
    import json as json_module

    settings = Settings()

    if args.returns:
        returns_path = Path(args.returns)
    else:
        returns_path = Path(settings.data.gold_dir) / "returns.parquet"

    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns] or specify with --return-col")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    raw = df[args.return_col].cast(pl.Float64).to_numpy()
    # Drop NaN/inf, then map detector indices back to rows of the input file.
    keep = np.flatnonzero(np.isfinite(raw))
    row_of = np.append(keep, len(raw)).tolist()

    try:
        result = analyze_change_points(
            raw[keep],
            cusum_threshold=args.threshold,
            cusum_drift=args.drift,
            min_segment=args.min_segment,
        )
        for alarm in result["mean_shift"]["alarms"]:
            alarm["index"] = row_of[alarm["index"]]
        variance = result["variance"]
        variance["break_indices"] = [row_of[i] for i in variance["break_indices"]]
        for seg in variance["segments"]:
            seg["start"], seg["end"] = row_of[seg["start"]], row_of[seg["end"]]
        result["n_dropped"] = len(raw) - len(keep)

        if args.json:
            print(json_module.dumps(result, indent=2, default=float))
        else:
            mean_shift = result["mean_shift"]
            variance = result["variance"]
            print("\n=== Change-Point Analysis ===\n")
            print(f"Observations:        {result['n_observations']:>10}")
            if result["n_dropped"]:
                print(f"Dropped non-finite:  {result['n_dropped']:>10}")
            print(f"Stability:           {result['stability']:>10}")
            print(f"\nMean-shift alarms (CUSUM, threshold {mean_shift['threshold']:.1f}):")
            if mean_shift["alarms"]:
                for alarm in mean_shift["alarms"]:
                    print(f"  index {alarm['index']:>6}  direction {alarm['direction']}")
            else:
                print("  none")
            print(f"\nVariance breaks (ICSS): {variance['n_breaks']}")
            for seg in variance["segments"]:
                print(
                    f"  [{seg['start']:>6}, {seg['end']:>6})  "
                    f"vol {seg['volatility']:.5f}"
                )
            print()

    except Exception as e:
        print(f"Error computing change points: {e}")
        return 1

    return 0


def cmd_quality_check(args: argparse.Namespace) -> int:
    """Validate data quality and completeness.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.data_quality import generate_quality_report
    import polars as pl
    import json as json_module
    from datetime import datetime

    settings = Settings()

    # Determine directory based on layer
    layer_dirs = {
        "bronze": settings.data.bronze_dir,
        "silver": settings.data.silver_dir,
        "gold": settings.data.gold_dir,
    }

    data_dir = Path(layer_dirs[args.layer])

    if not data_dir.exists():
        print(f"Error: {args.layer} directory not found: {data_dir}")
        return 1

    # Layers are partitioned as <source>/date=YYYY-MM-DD/*.parquet
    files = sorted(data_dir.rglob("*.parquet"))
    if args.date:
        wanted = (args.date, args.date.replace("-", ""))
        files = [
            f for f in files if any(w in str(f.relative_to(data_dir)) for w in wanted)
        ]

    if not files:
        suffix = f" for {args.date}" if args.date else ""
        print(f"No parquet files found under {data_dir}{suffix}")
        return 1

    # Check a source's partitions together: gaps and duplicates span its files
    datasets: dict = {}
    for f in files:
        rel = f.relative_to(data_dir)
        parts = ["date=*" if part.startswith("date=") else part for part in rel.parts]
        datasets.setdefault("/".join(parts), []).append(f)

    if not args.json:
        print(f"\n=== Data Quality Check: {args.layer.upper()} Layer ===\n")
        print(f"Checking {len(files)} file(s)...\n")

    issues_found = []

    for name, members in datasets.items():
        try:
            df = pl.concat(
                [pl.read_parquet(f, hive_partitioning=False) for f in members],
                how="diagonal_relaxed",
            )
            report = generate_quality_report(df)
            issues = [i["message"] for i in report["issues"]]
            is_valid = report["summary"]["errors"] == 0

            if not is_valid:
                issues_found.append({
                    "file": name,
                    "issues": issues,
                })

            if args.json:
                continue

            # Print results
            status = "✓" if is_valid else "✗"
            print(f"{status} {name}")

            for issue in issues:
                print(f"  ⚠️  {issue}")

        except Exception as e:
            print(f"✗ {name}: Error reading file - {e}")
            issues_found.append({
                "file": name,
                "issues": [f"Read error: {e}"],
            })

    if args.json:
        output = {
            "layer": args.layer,
            "files_checked": len(files),
            "issues_count": len(issues_found),
            "issues": issues_found,
        }
        print(json_module.dumps(output, indent=2))
    else:
        print()
        if issues_found:
            print(f"❌ Found {len(issues_found)} file(s) with issues")
            if args.fix:
                print("\n⚠️  Auto-fix not yet implemented. Please fix issues manually.")
        else:
            print("✅ All files passed quality checks")

    return 1 if issues_found else 0


def cmd_clean(args: argparse.Namespace) -> int:
    """Clean and preprocess data using advanced utilities.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success, 1 for error)
    """
    import polars as pl
    import json as json_module
    from imst_quant.utils.data_cleaning import (
        remove_outliers,
        fill_missing_data,
        validate_price_data,
        remove_duplicates,
        detect_gaps,
    )

    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return 1

    try:
        df = pl.read_parquet(input_path)
        print(f"Loaded {len(df):,} rows from {input_path}")

        results = {
            "input_file": str(input_path),
            "initial_rows": len(df),
            "operations": [],
        }

        # Remove outliers
        if args.remove_outliers:
            if not args.outlier_column:
                print("Error: --outlier-column required when --remove-outliers is set")
                return 1

            if args.outlier_column not in df.columns:
                print(f"Error: Column '{args.outlier_column}' not found in data")
                return 1

            initial_rows = len(df)
            df = remove_outliers(
                df,
                args.outlier_column,
                method=args.outlier_method,
                threshold=args.outlier_threshold
            )
            removed = initial_rows - len(df)
            print(f"Removed {removed:,} outliers from '{args.outlier_column}' using {args.outlier_method} method")
            results["operations"].append({
                "type": "remove_outliers",
                "column": args.outlier_column,
                "method": args.outlier_method,
                "rows_removed": removed
            })

        # Fill missing values
        if args.fill_missing:
            if not args.fill_column:
                print("Error: --fill-column required when --fill-missing is set")
                return 1

            if args.fill_column not in df.columns:
                print(f"Error: Column '{args.fill_column}' not found in data")
                return 1

            null_count_before = df[args.fill_column].null_count()
            df = fill_missing_data(df, args.fill_column, method=args.fill_method)
            null_count_after = df[args.fill_column].null_count()
            filled = null_count_before - null_count_after
            print(f"Filled {filled:,} missing values in '{args.fill_column}' using {args.fill_method} method")
            results["operations"].append({
                "type": "fill_missing",
                "column": args.fill_column,
                "method": args.fill_method,
                "values_filled": filled
            })

        # Validate price data
        if args.validate_prices:
            initial_rows = len(df)
            df, issues = validate_price_data(df)
            removed = initial_rows - len(df)
            print(f"Price validation removed {removed:,} invalid rows")
            if issues:
                for issue_type, count in issues.items():
                    if count > 0:
                        print(f"  - {issue_type}: {count:,}")
            results["operations"].append({
                "type": "validate_prices",
                "rows_removed": removed,
                "issues": issues
            })

        # Remove duplicates
        if args.remove_duplicates:
            df, duplicates_removed = remove_duplicates(
                df,
                subset=args.duplicate_subset if args.duplicate_subset else None,
                keep="first"
            )
            print(f"Removed {duplicates_removed:,} duplicate rows")
            results["operations"].append({
                "type": "remove_duplicates",
                "rows_removed": duplicates_removed,
                "subset": args.duplicate_subset
            })

        # Detect gaps
        if args.detect_gaps:
            if args.timestamp_col not in df.columns:
                print(f"Error: Timestamp column '{args.timestamp_col}' not found in data")
                return 1

            gaps = detect_gaps(df, args.timestamp_col, args.expected_frequency)
            if not gaps.is_empty():
                print(f"Detected {len(gaps):,} gaps in time series:")
                for row in gaps.iter_rows(named=True):
                    print(f"  Gap from {row['gap_start']} to {row['gap_end']} (duration: {row['gap_duration']})")
                results["operations"].append({
                    "type": "detect_gaps",
                    "gaps_found": len(gaps),
                    "gaps": gaps.to_dicts()
                })
            else:
                print("No gaps detected in time series")
                results["operations"].append({
                    "type": "detect_gaps",
                    "gaps_found": 0
                })

        # Save cleaned data
        output_path = Path(args.output) if args.output else input_path.with_stem(input_path.stem + "_cleaned")
        df.write_parquet(output_path)
        print(f"\nCleaned data saved to: {output_path}")
        print(f"Final rows: {len(df):,}")

        results["output_file"] = str(output_path)
        results["final_rows"] = len(df)
        results["rows_removed_total"] = results["initial_rows"] - results["final_rows"]

        if args.json:
            print("\n" + json_module.dumps(results, indent=2, default=str))

        return 0

    except Exception as e:
        print(f"Error processing data: {e}")
        import traceback
        traceback.print_exc()
        return 1


def cmd_signal_performance(args: argparse.Namespace) -> int:
    """Analyze trading signal performance metrics.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.utils.signal_performance import analyze_signal_performance
    import polars as pl
    import json as json_module

    data_path = Path(args.data)

    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        print("Expected columns: [signal, returns] or specify with --signal-col and --returns-col")
        return 1

    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    if args.signal_col not in df.columns or args.returns_col not in df.columns:
        print(f"Error: Required columns not found")
        print(f"Expected: [{args.signal_col}, {args.returns_col}]")
        print(f"Available: {df.columns}")
        return 1

    try:
        metrics = analyze_signal_performance(
            df,
            signal_col=args.signal_col,
            returns_col=args.returns_col,
        )

        if args.json:
            print(json_module.dumps(metrics, indent=2))
        else:
            print("\n=== Signal Performance Analysis ===\n")
            print(f"Total Trades:        {metrics['total_trades']:>10,}")
            print()
            print(f"Win Rate:            {metrics['win_rate']:>10.2%}")
            print(f"Average Win:         {metrics['avg_win']:>10.4f}")
            print(f"Average Loss:        {metrics['avg_loss']:>10.4f}")
            print(f"Win/Loss Ratio:      {metrics['win_loss_ratio']:>10.3f}")
            print()
            print(f"Profit Factor:       {metrics['profit_factor']:>10.3f}")
            print(f"Total PnL:           {metrics['total_pnl']:>10.4f}")
            print(f"Average Trade PnL:   {metrics['avg_trade_pnl']:>10.4f}")
            print()
            print(f"Max Win Streak:      {metrics['max_win_streak']:>10,}")
            print(f"Max Loss Streak:     {metrics['max_loss_streak']:>10,}")
            print()
            print(f"Quality Score:       {metrics['quality_score']:>10.1f}/100")
            print()

            # Performance assessment
            if metrics['quality_score'] >= 70:
                rating = "Excellent"
            elif metrics['quality_score'] >= 50:
                rating = "Good"
            elif metrics['quality_score'] >= 30:
                rating = "Fair"
            else:
                rating = "Poor"

            print(f"Overall Rating:      {rating}")

    except Exception as e:
        print(f"Error analyzing signal performance: {e}")
        return 1

    return 0


def cmd_drawdown(args: argparse.Namespace) -> int:
    """Analyze drawdown depth, duration and drawdown-at-risk for a return series.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    from imst_quant.config.settings import Settings
    from imst_quant.utils.conditional_drawdown import analyze_drawdown_risk
    from imst_quant.utils.drawdown_analysis import (
        analyze_underwater,
        drawdown_duration_analysis,
        drawdown_statistics,
        worst_drawdowns,
    )
    import polars as pl
    import json as json_module

    settings = Settings()

    if args.returns:
        returns_path = Path(args.returns)
    else:
        returns_path = Path(settings.data.gold_dir) / "returns.parquet"

    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns] or specify with --return-col")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    if not 0.0 < args.alpha < 1.0:
        print(f"Error: --alpha must be strictly between 0 and 1, got {args.alpha}")
        return 1

    if args.worst < 0:
        print(f"Error: --worst must not be negative, got {args.worst}")
        return 1

    # Float NaN/inf is not null in polars; drop whole rows so worst_drawdowns stays date-aligned
    df = df.filter(pl.col(args.return_col).is_finite())
    returns = df[args.return_col]
    if returns.is_empty():
        print(f"Error: Column '{args.return_col}' has no finite values")
        return 1

    date_col = args.date_col if args.date_col in df.columns else None

    try:
        stats = drawdown_statistics(returns)
        durations = drawdown_duration_analysis(returns)
        underwater = analyze_underwater(returns)
        risk = analyze_drawdown_risk(returns.to_numpy(), alphas=(args.alpha,))
        worst = worst_drawdowns(df, return_col=args.return_col, n=args.worst, date_col=date_col)

        periods = [
            {
                "rank": rank,
                "max_drawdown": p.max_drawdown,
                "start_idx": p.start_idx,
                "trough_idx": p.trough_idx,
                "start_date": str(p.start_date) if p.start_date is not None else None,
                "trough_date": str(p.trough_date) if p.trough_date is not None else None,
                "duration_to_trough": p.duration_to_trough,
                "recovery_duration": p.recovery_duration,
                "is_recovered": p.is_recovered,
            }
            for rank, p in enumerate(worst, start=1)
        ]

        if args.json:
            print(
                json_module.dumps(
                    {
                        "statistics": stats,
                        "durations": durations,
                        "underwater": underwater,
                        "drawdown_at_risk": risk,
                        "worst_drawdowns": periods,
                    },
                    indent=2,
                    default=float,
                )
            )
        else:
            print("\n=== Drawdown Analysis ===\n")
            print(f"Observations:        {risk['n_observations']:>10,}")
            print(f"Max Drawdown:        {stats['max_drawdown']:>10.2%}")
            print(f"Current Drawdown:    {risk['current_drawdown']:>10.2%}")
            print(f"Average Drawdown:    {stats['avg_drawdown']:>10.2%}")
            print(f"Ulcer Index:         {stats['ulcer_index']:>10.4f}")
            print(f"Pain Index:          {stats['pain_index']:>10.4f}")
            print(f"Calmar Ratio:        {stats['calmar_ratio']:>10.3f}")
            print(f"Recovery Factor:     {stats['recovery_factor']:>10.3f}")
            print()
            print(f"Time Underwater:     {underwater['underwater_ratio']:>10.2%}")
            print(f"Longest Underwater:  {underwater['longest_underwater']:>10,} periods")
            print(f"Avg DD Duration:     {durations['avg_drawdown_duration']:>10.1f} periods")
            print(f"Max DD Duration:     {durations['max_drawdown_duration']:>10,} periods")
            print(f"Avg Recovery Time:   {durations['avg_recovery_time']:>10.1f} periods")
            print(f"Drawdowns Recovered: {durations['pct_recovered']:>10.1%}")
            print()
            level = risk["levels"][0]
            print(f"DaR  ({level['alpha']:.0%}):          {level['dar']:>10.2%}")
            print(f"CDaR ({level['alpha']:.0%}):          {level['cdar']:>10.2%}")
            print(f"CDaR Ratio:          {risk['cdar_ratio']:>10.3f}")

            if periods:
                print(f"\nWorst {len(periods)} drawdowns:")
                for p in periods:
                    label = p["trough_date"] or f"idx {p['trough_idx']}"
                    state = "recovered" if p["is_recovered"] else "ongoing"
                    recovery = (
                        f"{p['recovery_duration']:>4} to recover"
                        if p["recovery_duration"] is not None
                        else "  -- to recover"
                    )
                    print(
                        f"  {p['rank']}. {p['max_drawdown']:>7.2%} at {label}  "
                        f"{p['duration_to_trough']:>4} to trough  {recovery}  ({state})"
                    )
            print()

    except Exception as e:
        print(f"Error analyzing drawdowns: {e}")
        return 1

    return 0


def cmd_kelly(args: argparse.Namespace) -> int:
    """Recommend a Kelly position size from a per-period PnL series.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.kelly_criterion import calculate_kelly_metrics, continuous_kelly

    settings = Settings()

    if args.returns:
        returns_path = Path(args.returns)
    else:
        returns_path = Path(settings.data.gold_dir) / "returns.parquet"

    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns] or specify with --return-col")
        return 1

    if not 0.0 < args.fraction <= 1.0:
        print(f"Error: --fraction must be in (0, 1], got {args.fraction}")
        return 1

    if args.capital is not None and args.capital <= 0:
        print(f"Error: --capital must be positive, got {args.capital}")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    df = df.filter(pl.col(args.return_col).is_finite())
    if df.is_empty():
        print(f"Error: Column '{args.return_col}' has no finite values")
        return 1

    try:
        fractions = sorted({0.25, 0.50, 1.0, round(args.fraction, 4)})
        metrics = calculate_kelly_metrics(
            df, pnl_col=args.return_col, fractions=fractions
        )
        recommended = metrics[f"kelly_{round(args.fraction, 4)}"]

        payload = {
            "n_periods": df.height,
            "fraction": args.fraction,
            "recommended_size": recommended,
            **metrics,
            "continuous_kelly": continuous_kelly(df[args.return_col]),
        }
        if args.capital is not None:
            payload["recommended_notional"] = recommended * args.capital

        if args.json:
            print(json_module.dumps(payload, indent=2, default=float))
        else:
            print("\n=== Kelly Position Sizing ===\n")
            print(f"Periods:             {payload['n_periods']:>10,}")
            print(f"Win Rate:            {metrics['win_rate']:>10.2%}")
            print(f"Win/Loss Ratio:      {metrics['win_loss_ratio']:>10.3f}")
            print(f"Full Kelly:          {metrics['full_kelly']:>10.2%}")
            print(f"Optimal F:           {metrics['optimal_f']:>10.2%}")
            print(f"Continuous (mu/s2):  {payload['continuous_kelly']:>10.2f}x  (growth-optimal leverage)")
            print()
            for frac in fractions:
                marker = " <- recommended" if frac == round(args.fraction, 4) else ""
                print(f"Kelly x {frac:<5.2f}       {metrics[f'kelly_{frac}']:>10.2%}{marker}")
            if args.capital is not None:
                print()
                print(f"Capital:             {args.capital:>10,.2f}")
                print(f"Position Size:       {payload['recommended_notional']:>10,.2f}")
            if metrics["full_kelly"] == 0.0:
                print("\nNo positive edge in this series: Kelly recommends no position.")
            print()

    except Exception as e:
        print(f"Error calculating Kelly metrics: {e}")
        return 1

    return 0


def cmd_stress(args: argparse.Namespace) -> int:
    """Stress test portfolio weights against historical crisis scenarios.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.scenario_analysis import (
        historical_scenario_lookup,
        list_historical_scenarios,
        run_scenario_analysis,
    )

    available = list_historical_scenarios()

    if args.list_scenarios:
        print("\n=== Available Historical Scenarios ===\n")
        for name in available:
            scenario = historical_scenario_lookup(name)
            covered = ", ".join(sorted(scenario.shocks))
            print(f"  {name}")
            print(f"    shocks: {covered}")
        print()
        return 0

    settings = Settings()

    if args.portfolio:
        portfolio_path = Path(args.portfolio)
    else:
        portfolio_path = Path(settings.data.gold_dir) / "portfolio.parquet"

    if not portfolio_path.exists():
        print(f"Error: Portfolio file not found: {portfolio_path}")
        print("Expected columns: [symbol, weight]")
        return 1

    if args.capital is not None and args.capital <= 0:
        print(f"Error: --capital must be positive, got {args.capital}")
        return 1

    requested = args.scenario or available
    unknown = [name for name in requested if name not in available]
    if unknown:
        print(f"Error: Unknown scenario(s): {', '.join(unknown)}")
        print(f"Available: {', '.join(available)}")
        return 1

    try:
        portfolio_df = pl.read_parquet(portfolio_path)
    except Exception as e:
        print(f"Error reading portfolio file: {e}")
        return 1

    for column in (args.symbol_col, args.weight_col):
        if column not in portfolio_df.columns:
            print(f"Error: Column '{column}' not found in portfolio file")
            print(f"Available columns: {portfolio_df.columns}")
            return 1

    weights = {
        str(row[args.symbol_col]): float(row[args.weight_col])
        for row in portfolio_df.iter_rows(named=True)
        if row[args.symbol_col] is not None and row[args.weight_col] is not None
    }

    if not weights:
        print("Error: Portfolio has no rows with both a symbol and a weight")
        return 1

    try:
        scenarios = [historical_scenario_lookup(name) for name in requested]
        report = run_scenario_analysis(weights, scenarios)

        # Assets absent from a scenario are shocked by 0, so a portfolio the
        # scenario says nothing about looks deceptively unharmed. Report how
        # much of the book each scenario actually covers.
        total_weight = sum(abs(w) for w in weights.values())
        coverage = {
            scenario.name: (
                sum(abs(weights[a]) for a in weights if a in scenario.shocks) / total_weight
                if total_weight > 0
                else 0.0
            )
            for scenario in scenarios
        }

        payload = {
            "n_positions": len(weights),
            "total_weight": total_weight,
            "expected_loss": report.expected_loss,
            "worst_case": report.worst_case.scenario_name,
            "scenarios": [
                {
                    "name": result.scenario_name,
                    "portfolio_impact": result.portfolio_impact,
                    "weight_covered": coverage[result.scenario_name],
                    "worst_asset": result.worst_asset,
                    "best_asset": result.best_asset,
                    "max_loss": result.max_loss,
                    "asset_contributions": result.asset_contributions,
                }
                for result in report.results
            ],
        }
        if args.capital is not None:
            payload["capital"] = args.capital
            for entry in payload["scenarios"]:
                entry["pnl"] = entry["portfolio_impact"] * args.capital

        if args.json:
            print(json_module.dumps(payload, indent=2, default=float))
        else:
            print("\n=== Portfolio Stress Test ===\n")
            print(f"Positions:           {payload['n_positions']:>10,}")
            print(f"Total Weight:        {total_weight:>10.2%}")
            print()
            header = f"{'Scenario':<24}{'Impact':>10}{'Covered':>10}{'Worst':>10}"
            if args.capital is not None:
                header += f"{'PnL':>14}"
            print(header)
            print("-" * len(header))
            for entry in sorted(payload["scenarios"], key=lambda e: e["portfolio_impact"]):
                line = (
                    f"{entry['name']:<24}"
                    f"{entry['portfolio_impact']:>10.2%}"
                    f"{entry['weight_covered']:>10.0%}"
                    f"{entry['worst_asset']:>10}"
                )
                if args.capital is not None:
                    line += f"{entry['pnl']:>14,.2f}"
                print(line)
            print()
            print(f"Worst Case:          {report.worst_case.scenario_name}")
            print(f"Average Impact:      {report.expected_loss:>10.2%}")

            uncovered = [name for name, pct in coverage.items() if pct < 0.5]
            if uncovered:
                print()
                print("Note: under half of the book is shocked by these scenarios,")
                print("so their impact is understated:")
                for name in uncovered:
                    print(f"  - {name} ({coverage[name]:.0%} covered)")
            print()

    except Exception as e:
        print(f"Error running stress test: {e}")
        return 1

    return 0


def cmd_tail_risk(args: argparse.Namespace) -> int:
    """Report tail risk metrics for a per-period return series.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.tail_risk import calculate_all_tail_metrics

    settings = Settings()

    if args.returns:
        returns_path = Path(args.returns)
    else:
        returns_path = Path(settings.data.gold_dir) / "returns.parquet"

    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns] or specify with --return-col")
        return 1

    if not 0.5 <= args.confidence < 1.0:
        print(f"Error: --confidence must be in [0.5, 1.0), got {args.confidence}")
        return 1

    if args.capital is not None and args.capital <= 0:
        print(f"Error: --capital must be positive, got {args.capital}")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    returns = df[args.return_col].filter(df[args.return_col].is_finite())
    if returns.is_empty():
        print(f"Error: Column '{args.return_col}' has no finite values")
        return 1

    try:
        metrics = calculate_all_tail_metrics(
            returns, confidence_level=args.confidence
        )

        payload = {
            "n_periods": returns.len(),
            "confidence": args.confidence,
            **metrics,
        }
        if args.capital is not None:
            payload["cvar_notional"] = metrics["cvar"] * args.capital
            payload["evt_var_notional"] = metrics["evt_var"] * args.capital

        if args.json:
            print(json_module.dumps(payload, indent=2, default=float))
        else:
            pct = f"{args.confidence:.0%}"
            print("\n=== Tail Risk ===\n")
            print(f"Periods:             {payload['n_periods']:>10,}")
            print(f"{pct} CVaR:           {metrics['cvar']:>10.2%}")
            print(f"{pct} EVT VaR:        {metrics['evt_var']:>10.2%}")
            print(f"Tail Ratio:          {metrics['tail_ratio']:>10.3f}")
            print(f"Omega Ratio:         {metrics['omega_ratio']:>10.3f}")
            hill = metrics["hill_tail_index"]
            if hill is not None:
                print(f"Hill Tail Index:     {hill:>10.2f}")
            if args.capital is not None:
                print()
                print(f"Capital:             {args.capital:>10,.2f}")
                print(f"CVaR Loss:           {payload['cvar_notional']:>10,.2f}")
                print(f"EVT VaR Loss:        {payload['evt_var_notional']:>10,.2f}")
            print()
            if metrics["tail_ratio"] and metrics["tail_ratio"] < 1.0:
                print("Left tail is fatter than the right: losses cluster harder than gains.")
            if hill is not None and hill <= 2:
                print("Hill tail index <= 2: loss variance may be infinite; volatility-based")
                print("VaR and Sharpe understate the tail. Trust CVaR/EVT numbers instead.")
            elif hill is not None and hill <= 4:
                print("Hill tail index <= 4: power-law loss tail; kurtosis estimates are unstable.")
            if returns.len() < 10 * 21:
                print("Fewer than 10 blocks of 21 periods: EVT VaR falls back to the")
                print("empirical quantile and understates rare losses.")
            print()

    except Exception as e:
        print(f"Error calculating tail risk metrics: {e}")
        return 1

    return 0


def cmd_concentration(args: argparse.Namespace) -> int:
    """Measure how concentrated a portfolio's exposure is.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success, 2 if --max-hhi is breached)
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.concentration_metrics import calculate_all_concentration

    settings = Settings()

    if args.portfolio:
        portfolio_path = Path(args.portfolio)
    else:
        portfolio_path = Path(settings.data.gold_dir) / "portfolio.parquet"

    if not portfolio_path.exists():
        print(f"Error: Portfolio file not found: {portfolio_path}")
        print("Expected columns: [symbol, weight]")
        return 1

    if args.top_n < 1:
        print(f"Error: --top-n must be at least 1, got {args.top_n}")
        return 1

    if args.max_hhi is not None and not 0.0 < args.max_hhi <= 1.0:
        print(f"Error: --max-hhi must be in (0, 1], got {args.max_hhi}")
        return 1

    try:
        portfolio_df = pl.read_parquet(portfolio_path)
    except Exception as e:
        print(f"Error reading portfolio file: {e}")
        return 1

    for column in (args.symbol_col, args.weight_col):
        if column not in portfolio_df.columns:
            print(f"Error: Column '{column}' not found in portfolio file")
            print(f"Available columns: {portfolio_df.columns}")
            return 1

    rows = [
        (str(row[args.symbol_col]), float(row[args.weight_col]))
        for row in portfolio_df.iter_rows(named=True)
        if row[args.symbol_col] is not None and row[args.weight_col] is not None
    ]
    rows = [(symbol, weight) for symbol, weight in rows if weight != 0.0]

    if not rows:
        print("Error: Portfolio has no rows with both a symbol and a non-zero weight")
        return 1

    # Concentration is a property of gross exposure, and the underlying metrics
    # normalize by the signed sum: a book with shorts would otherwise report an
    # HHI above 1 or a negative effective N. Measure absolute weights.
    has_shorts = any(weight < 0 for _, weight in rows)
    gross = pl.Series("weight", [abs(weight) for _, weight in rows])

    try:
        metrics = calculate_all_concentration(gross, top_n=args.top_n)

        largest = sorted(rows, key=lambda row: abs(row[1]), reverse=True)[: args.top_n]
        gross_total = float(gross.sum())

        payload = {
            "n_positions": len(rows),
            "gross_exposure": gross_total,
            "has_shorts": has_shorts,
            "top_positions": [
                {"symbol": symbol, "weight": weight, "share": abs(weight) / gross_total}
                for symbol, weight in largest
            ],
            **metrics,
        }
        if args.max_hhi is not None:
            payload["max_hhi"] = args.max_hhi
            payload["breached"] = metrics["hhi"] > args.max_hhi

        if args.json:
            print(json_module.dumps(payload, indent=2, default=float))
        else:
            top_key = f"top_{args.top_n}_concentration"
            print("\n=== Portfolio Concentration ===\n")
            print(f"Positions:           {payload['n_positions']:>10,}")
            print(f"Gross Exposure:      {gross_total:>10.2%}")
            print(f"HHI:                 {metrics['hhi']:>10.4f}")
            print(f"Effective N:         {metrics['effective_n']:>10.2f}")
            print(f"Top {args.top_n} Share:         {metrics[top_key]:>10.2%}")
            print(f"Gini:                {metrics['gini']:>10.4f}")
            print(f"Normalized Entropy:  {metrics['normalized_entropy']:>10.4f}")
            print()
            print(f"Largest {len(largest)} positions:")
            for entry in payload["top_positions"]:
                print(f"  {entry['symbol']:<12} {entry['weight']:>9.2%} "
                      f"({entry['share']:.1%} of gross)")
            if has_shorts:
                print()
                print("Book contains shorts: metrics are computed on absolute weights,")
                print("so they measure gross exposure concentration, not net.")
            if args.max_hhi is not None and payload["breached"]:
                print()
                print(f"HHI {metrics['hhi']:.4f} exceeds the --max-hhi limit of {args.max_hhi:.4f}")
            print()

        if args.max_hhi is not None and payload["breached"]:
            return 2

    except Exception as e:
        print(f"Error calculating concentration metrics: {e}")
        return 1

    return 0


def cmd_indicators(args: argparse.Namespace) -> int:
    """Compute technical indicators from an OHLCV price file.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils import technical_indicators as ti

    settings = Settings()

    if args.prices:
        prices_path = Path(args.prices)
    else:
        prices_path = Path(settings.data.silver_dir) / "prices.parquet"

    if not prices_path.exists():
        print(f"Error: Prices file not found: {prices_path}")
        print("Expected columns: [date, close] plus optional [high, low, volume]")
        return 1

    for name, value in (
        ("--rsi-period", args.rsi_period),
        ("--atr-period", args.atr_period),
        ("--bb-window", args.bb_window),
    ):
        if value < 2:
            print(f"Error: {name} must be at least 2, got {value}")
            return 1

    try:
        df = pl.read_parquet(prices_path)
    except Exception as e:
        print(f"Error reading prices file: {e}")
        return 1

    if args.close_col not in df.columns:
        print(f"Error: Column '{args.close_col}' not found in prices file")
        print(f"Available columns: {df.columns}")
        return 1

    if args.symbol is not None:
        if args.symbol_col not in df.columns:
            print(f"Error: Column '{args.symbol_col}' not found in prices file")
            print(f"Available columns: {df.columns}")
            return 1
        df = df.filter(pl.col(args.symbol_col) == args.symbol)
        if df.is_empty():
            print(f"Error: No rows for symbol '{args.symbol}'")
            return 1
    elif args.symbol_col in df.columns and df[args.symbol_col].n_unique() > 1:
        # Rolling indicators would silently span the boundary between symbols
        # and produce values for bars that never followed one another.
        print(f"Error: File holds {df[args.symbol_col].n_unique()} symbols; pass --symbol to pick one")
        return 1

    # Indicators need a chronological series, and rolling windows need enough
    # history to leave the warm-up period.
    longest_window = max(args.rsi_period, args.atr_period, args.bb_window, 26)
    if df.height <= longest_window:
        print(f"Error: Need more than {longest_window} bars, got {df.height}")
        return 1

    has_ohlc = "high" in df.columns and "low" in df.columns
    has_volume = "volume" in df.columns

    try:
        result = ti.rsi(df, price_col=args.close_col, period=args.rsi_period)
        result = ti.macd(result, price_col=args.close_col)
        result = ti.bollinger_bands(
            result, price_col=args.close_col, window=args.bb_window
        )
        computed = ["rsi", "macd", "bollinger_bands"]

        if has_ohlc:
            result = ti.atr(result, close_col=args.close_col, window=args.atr_period)
            result = ti.adx(result, close_col=args.close_col, window=args.atr_period)
            result = ti.stochastic_oscillator(result, close_col=args.close_col)
            computed += ["atr", "adx", "stochastic_oscillator"]
        if has_volume:
            result = ti.obv(result, close_col=args.close_col)
            computed.append("obv")
        if has_ohlc and has_volume:
            result = ti.vwap(result, close_col=args.close_col)
            computed.append("vwap")

        skipped = []
        if not has_ohlc:
            skipped.append("ATR/ADX/Stochastic/VWAP (need high and low columns)")
        if not has_volume:
            skipped.append("OBV/VWAP (need a volume column)")

        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result.write_parquet(output_path)

        latest = result.tail(1).to_dicts()[0]
        indicator_cols = [c for c in result.columns if c not in df.columns]
        payload = {
            "bars": result.height,
            "indicators": computed,
            "skipped": skipped,
            "latest": {c: latest[c] for c in indicator_cols},
        }
        if args.symbol:
            payload["symbol"] = args.symbol
        if args.output:
            payload["output"] = str(output_path)

        if args.json:
            print(json_module.dumps(payload, indent=2, default=float))
        else:
            title = f" ({args.symbol})" if args.symbol else ""
            print(f"\n=== Technical Indicators{title} ===\n")
            print(f"Bars:                {payload['bars']:>10,}")
            print(f"Last Close:          {latest[args.close_col]:>10,.4f}")
            print()
            for column in indicator_cols:
                value = latest[column]
                if value is None:
                    print(f"{column:<20} {'n/a':>10}")
                else:
                    print(f"{column:<20} {value:>10,.4f}")
            rsi_value = latest.get("rsi")
            if rsi_value is not None:
                if rsi_value >= 70:
                    print("\nRSI is in overbought territory.")
                elif rsi_value <= 30:
                    print("\nRSI is in oversold territory.")
            if skipped:
                print("\nSkipped:")
                for note in skipped:
                    print(f"  - {note}")
            if args.output:
                print(f"\nWrote indicator frame to {output_path}")
            print()

    except Exception as e:
        print(f"Error computing indicators: {e}")
        return 1

    return 0


def cmd_turnover(args: argparse.Namespace) -> int:
    """Analyze portfolio turnover from a history of weight snapshots.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.portfolio_turnover import turnover_summary

    settings = Settings()

    if args.history:
        history_path = Path(args.history)
    else:
        history_path = Path(settings.data.gold_dir) / "weight_history.parquet"

    if not history_path.exists():
        print(f"Error: Weight history file not found: {history_path}")
        print("Expected columns: [date, symbol, weight]")
        return 1

    if args.budget is not None and args.budget <= 0:
        print(f"Error: --budget must be positive, got {args.budget}")
        return 1

    if not 0 <= args.months_elapsed <= 12:
        print(f"Error: --months-elapsed must be in [0, 12], got {args.months_elapsed}")
        return 1

    try:
        df = pl.read_parquet(history_path)
    except Exception as e:
        print(f"Error reading weight history file: {e}")
        return 1

    for column in (args.date_col, args.symbol_col, args.weight_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in weight history file")
            print(f"Available columns: {df.columns}")
            return 1

    df = df.drop_nulls([args.date_col, args.symbol_col, args.weight_col])
    if df.is_empty():
        print("Error: Weight history has no rows with a date, symbol, and weight")
        return 1

    # turnover_summary reads the list positionally, so the snapshots have to be
    # in date order or the first difference measures a move backwards in time.
    snapshots = []
    dates = []
    for (snapshot_date,), group in df.sort(args.date_col).group_by(
        args.date_col, maintain_order=True
    ):
        dates.append(snapshot_date)
        snapshots.append(
            {
                str(row[args.symbol_col]): float(row[args.weight_col])
                for row in group.iter_rows(named=True)
            }
        )

    if len(snapshots) < 2:
        print(f"Error: Need at least 2 dated snapshots, got {len(snapshots)}")
        return 1

    try:
        summary = turnover_summary(
            snapshots,
            annual_budget_pct=args.budget,
            months_elapsed=args.months_elapsed,
        )

        payload = {
            "snapshots": len(snapshots),
            "first_date": str(dates[0]),
            "last_date": str(dates[-1]),
            "avg_period_turnover": summary.avg_monthly_turnover,
            "annualized_turnover": summary.annualized_turnover,
            "estimated_annual_cost_bps": summary.estimated_annual_cost_bps,
            "trend": summary.turnover_trend,
            "high_turnover_assets": [
                {"symbol": symbol, "turnover": value}
                for symbol, value in summary.high_turnover_assets
            ],
            "budget_remaining_pct": summary.budget_remaining,
            "recommendation": summary.recommendation,
        }

        if args.json:
            print(json_module.dumps(payload, indent=2, default=float))
        else:
            print("\n=== Portfolio Turnover ===\n")
            print(f"Snapshots:           {payload['snapshots']:>10,}")
            print(f"Period:              {payload['first_date']} to {payload['last_date']}")
            print(f"Avg Turnover:        {summary.avg_monthly_turnover:>10.2%}")
            print(f"Annualized:          {summary.annualized_turnover:>10.2%}")
            print(f"Est. Cost Drag:      {summary.estimated_annual_cost_bps:>10.1f} bps")
            print(f"Trend:               {summary.turnover_trend:>10}")
            if summary.budget_remaining is not None:
                print(f"Budget Remaining:    {summary.budget_remaining:>10.1f} %")
            print()
            print("Highest turnover assets:")
            for entry in payload["high_turnover_assets"]:
                print(f"  {entry['symbol']:<12} {entry['turnover']:>9.2%}")
            print()
            print(summary.recommendation)
            print()
            print("Annualization assumes monthly snapshots; read it as a rate per")
            print("12 snapshots if this history is sampled at another frequency.")
            print()

    except Exception as e:
        print(f"Error analyzing turnover: {e}")
        return 1

    return 0


def cmd_attribution(args: argparse.Namespace) -> int:
    """Decompose active return into allocation, selection, and interaction.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.attribution import PerformanceAttributor

    if args.top < 1:
        print(f"Error: --top must be at least 1, got {args.top}")
        return 1

    frames = {}
    for label, raw_path in (("portfolio", args.portfolio), ("benchmark", args.benchmark)):
        path = Path(raw_path)
        if not path.exists():
            print(f"Error: {label} file not found: {path}")
            print(f"Expected columns: [{args.sector_col}, {args.weight_col}, {args.return_col}]")
            return 1
        try:
            frame = pl.read_parquet(path)
        except Exception as e:
            print(f"Error reading {label} file: {e}")
            return 1

        for column in (args.sector_col, args.weight_col, args.return_col):
            if column not in frame.columns:
                print(f"Error: Column '{column}' not found in {label} file")
                print(f"Available columns: {frame.columns}")
                return 1

        frame = frame.drop_nulls([args.sector_col, args.weight_col, args.return_col])
        if frame.is_empty():
            print(f"Error: {label} file has no complete rows")
            return 1
        frames[label] = frame

    try:
        result = PerformanceAttributor(
            frames["portfolio"],
            frames["benchmark"],
            return_col=args.return_col,
            weight_col=args.weight_col,
        ).brinson_attribution(sector_col=args.sector_col)
    except Exception as e:
        print(f"Error running attribution: {e}")
        return 1

    # Worst-first: the sectors that cost the most active return are the ones
    # worth reading, and a long tail of near-zero sectors buries them.
    ranked = sorted(
        result.sector_details.items(), key=lambda item: item[1]["total"]
    )[: args.top]

    payload = {
        "allocation_effect": result.allocation_effect,
        "selection_effect": result.selection_effect,
        "interaction_effect": result.interaction_effect,
        "total_active_return": result.total_active_return,
        "sectors": [{"sector": name, **effects} for name, effects in ranked],
    }

    if args.json:
        print(json_module.dumps(payload, indent=2, default=float))
        return 0

    print("\n=== Brinson Attribution ===\n")
    print(f"Allocation:          {result.allocation_effect:>10.2%}")
    print(f"Selection:           {result.selection_effect:>10.2%}")
    print(f"Interaction:         {result.interaction_effect:>10.2%}")
    print(f"Total Active Return: {result.total_active_return:>10.2%}")
    print()
    print(f"Worst {len(ranked)} sector(s) by total effect:")
    print(f"  {'Sector':<16}{'Wgt P':>8}{'Wgt B':>8}{'Alloc':>9}{'Select':>9}{'Inter':>9}{'Total':>9}")
    for name, effects in ranked:
        print(
            f"  {str(name):<16}"
            f"{effects['portfolio_weight']:>8.1%}"
            f"{effects['benchmark_weight']:>8.1%}"
            f"{effects['allocation']:>9.2%}"
            f"{effects['selection']:>9.2%}"
            f"{effects['interaction']:>9.2%}"
            f"{effects['total']:>9.2%}"
        )
    print()
    print("Sectors held by only one side carry no selection or interaction;")
    print("their whole effect is reported as allocation.")
    print()

    return 0


def cmd_shrinkage(args: argparse.Namespace) -> int:
    """Shrink the asset covariance matrix and report the portfolio impact.

    A sample covariance estimated from a short history is noisy and often
    near-singular, which makes minimum-variance optimizers produce extreme,
    heavily levered weights. This command reports the shrinkage intensity and
    conditioning for each estimator, then contrasts the minimum-variance
    weights implied by the sample and shrunk matrices so the practical effect
    is visible.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for missing or unusable data).
    """
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.covariance_shrinkage import (
        identity_shrinkage,
        ledoit_wolf_shrinkage,
        oas_shrinkage,
    )

    if args.intensity is not None and not 0.0 <= args.intensity <= 1.0:
        print(f"Error: --intensity must be in [0, 1], got {args.intensity}")
        return 1
    if args.intensity is not None and args.method != "identity":
        print("Error: --intensity only applies to --method identity")
        return 1
    if args.min_obs < 2:
        print(f"Error: --min-obs must be at least 2, got {args.min_obs}")
        return 1

    settings = Settings()
    features_path = (
        Path(args.features)
        if args.features
        else Path(settings.data.gold_dir) / "features.parquet"
    )

    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    try:
        df = pl.read_parquet(features_path)
    except Exception as e:
        print(f"Error reading features file: {e}")
        return 1

    if args.asset_col:
        asset_col = args.asset_col
    elif "asset_id" in df.columns:
        asset_col = "asset_id"
    else:
        asset_col = "ticker"

    for column in (asset_col, args.return_col, args.date_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in features file")
            print(f"Available columns: {df.columns}")
            return 1

    panel = df.select(
        [args.date_col, asset_col, args.return_col]
    ).drop_nulls().filter(pl.col(args.return_col).is_finite())

    # Assets with a short history would otherwise pull the whole panel down to
    # their overlap once the wide matrix drops incomplete rows.
    counts = panel.group_by(asset_col).len()
    keep = counts.filter(pl.col("len") >= args.min_obs)[asset_col].to_list()
    dropped = sorted(set(counts[asset_col].to_list()) - set(keep))
    if len(keep) < 2:
        print(
            f"Error: Need at least 2 assets with >= {args.min_obs} observations, "
            f"found {len(keep)}"
        )
        return 1

    wide = (
        panel.filter(pl.col(asset_col).is_in(keep))
        .pivot(on=asset_col, index=args.date_col, values=args.return_col,
               aggregate_function="mean")
        .sort(args.date_col)
        .drop_nulls()
    )
    symbols = [c for c in wide.columns if c != args.date_col]
    matrix = wide.select(symbols).to_numpy().astype(np.float64)

    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        print(
            "Error: Overlapping history is too short for a covariance estimate "
            f"({matrix.shape[0]} dates x {matrix.shape[1]} assets)"
        )
        return 1

    t_obs, n_assets = matrix.shape
    trading_days = 252

    def annualized_vol(weights, cov) -> Optional[float]:
        if weights is None:
            return None
        variance = float(weights @ cov @ weights)
        if variance < 0:
            return None
        return float(np.sqrt(variance * trading_days))

    estimators = {
        "ledoit_wolf": ledoit_wolf_shrinkage,
        "oas": oas_shrinkage,
        "identity": (
            (lambda r: identity_shrinkage(r, shrinkage_intensity=args.intensity))
            if args.intensity is not None
            else identity_shrinkage
        ),
    }
    if args.method != "compare":
        key = args.method.replace("-", "_")
        estimators = {key: estimators[key]}

    try:
        results = {name: fn(matrix) for name, fn in estimators.items()}
    except ValueError as e:
        print(f"Error estimating covariance: {e}")
        return 1

    sample_cov = next(iter(results.values())).sample_covariance
    sample_weights = _minimum_variance_weights(sample_cov, long_only=args.long_only)

    payload = {
        "features_path": str(features_path),
        "n_assets": n_assets,
        "n_observations": t_obs,
        "observations_per_parameter": t_obs / (n_assets * (n_assets + 1) / 2),
        "dropped_assets": dropped,
        "long_only": bool(args.long_only),
        "sample": {
            "condition_number": float(np.linalg.cond(sample_cov)),
            **_weight_profile(sample_weights, annualized_vol(sample_weights, sample_cov)),
        },
        "methods": {},
    }

    for name, result in results.items():
        weights = _minimum_variance_weights(result.covariance, long_only=args.long_only)
        entry = {
            "shrinkage_intensity": float(result.shrinkage_intensity),
            "condition_number": result.condition_number_after,
            "condition_number_reduction": (
                result.condition_number_before / result.condition_number_after
                if result.condition_number_after > 0
                else None
            ),
            **_weight_profile(weights, annualized_vol(weights, result.covariance)),
        }
        if weights is not None:
            ranked = sorted(
                zip(symbols, (float(w) for w in weights)),
                key=lambda pair: abs(pair[1]),
                reverse=True,
            )
            entry["top_weights"] = [
                {"symbol": symbol, "weight": weight}
                for symbol, weight in ranked[: max(args.top, 0)]
            ]
        payload["methods"][name] = entry

    if args.json:
        print(json_module.dumps(payload, indent=2, default=float))
        return 0

    print("\n=== Covariance Shrinkage ===\n")
    print(f"Assets:              {n_assets:>10}")
    print(f"Overlapping dates:   {t_obs:>10}")
    print(f"Obs per parameter:   {payload['observations_per_parameter']:>10.2f}")
    if dropped:
        print(f"Dropped (< {args.min_obs} obs):  {', '.join(str(a) for a in dropped[:8])}")
    print()

    print(f"  {'Estimator':<14}{'Intensity':>11}{'Cond':>12}{'Gross':>9}{'Max w':>9}{'Shorts':>8}{'Vol':>9}")
    sample_row = payload["sample"]

    def fmt_row(label: str, intensity: str, cond: float, row: dict) -> str:
        if not row["solvable"]:
            return f"  {label:<14}{intensity:>11}{cond:>12.1f}{'singular':>35}"
        return (
            f"  {label:<14}{intensity:>11}{cond:>12.1f}"
            f"{row['gross_leverage']:>9.2f}"
            f"{row['max_weight']:>9.1%}"
            f"{row['short_count']:>8}"
            f"{row['portfolio_volatility']:>9.1%}"
        )

    print(fmt_row("sample", "-", sample_row["condition_number"], sample_row))
    for name, entry in payload["methods"].items():
        print(fmt_row(name, f"{entry['shrinkage_intensity']:.4f}",
                      entry["condition_number"], entry))
    print()

    for name, entry in payload["methods"].items():
        if not entry.get("top_weights"):
            continue
        print(f"Minimum-variance weights ({name}):")
        for item in entry["top_weights"]:
            print(f"  {str(item['symbol']):<16}{item['weight']:>9.2%}")
        print()

    if t_obs < n_assets:
        print("Fewer dates than assets: the sample covariance is singular, so its")
        print("minimum-variance weights are meaningless. Use a shrunk estimate.")
        print()
    else:
        print("A lower condition number and lower gross leverage mean the weights")
        print("are less sensitive to estimation noise in the covariance matrix.")
        print()

    return 0


def cmd_fracdiff(args: argparse.Namespace) -> int:
    """Fractionally difference each asset's log-price level.

    The level is the cumulative sum of ``--return-col``. Without ``--d`` the
    command scans d = 0, 0.05, ..., 1 for the smallest order whose ADF p-value
    is below ``--alpha`` (the p-value is the coarse approximation in
    ``utils.cointegration.adf_test``). Reports d, ADF p-value and the
    correlation between the differenced and original level (memory kept).

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import numpy as np
    import pandas as pd
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.cointegration import adf_test
    from imst_quant.utils.fractional_diff import frac_diff_ffd

    if args.d is not None and not 0 <= args.d <= 2:
        print(f"Error: --d must be between 0 and 2, got {args.d}")
        return 1
    if args.threshold <= 0:
        print(f"Error: --threshold must be positive, got {args.threshold}")
        return 1
    if not 0 < args.alpha < 1:
        print(f"Error: --alpha must be in (0, 1), got {args.alpha}")
        return 1

    settings = Settings()
    features_path = (
        Path(args.features)
        if args.features
        else Path(settings.data.gold_dir) / "features.parquet"
    )
    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    try:
        df = pl.read_parquet(features_path)
    except Exception as e:
        print(f"Error reading features file: {e}")
        return 1

    if args.asset_col:
        asset_col = args.asset_col
    elif "asset_id" in df.columns:
        asset_col = "asset_id"
    else:
        asset_col = "ticker"

    for column in (asset_col, args.return_col, args.date_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in features file")
            print(f"Available columns: {df.columns}")
            return 1

    def evaluate(level, d):
        result = frac_diff_ffd(level, d, args.threshold)
        values = result["values"]
        aligned = level[result["start_index"]:]
        _, pvalue, _ = adf_test(pd.Series(values))
        if values.size < 3 or np.std(values) == 0 or np.std(aligned) == 0:
            corr = None
        else:
            corr = float(np.corrcoef(values, aligned)[0, 1])
        return {
            "d": float(d),
            "adf_pvalue": pvalue,
            "correlation_with_original": corr,
            "window_width": result["width"],
        }

    grid = [args.d] if args.d is not None else [round(0.05 * i, 2) for i in range(21)]
    panel = (
        df.select([args.date_col, asset_col, args.return_col])
        .drop_nulls()
        .filter(pl.col(args.return_col).is_finite())
    )
    assets = {}
    skipped = []
    for (asset,), group in panel.sort(args.date_col).group_by(
        asset_col, maintain_order=True
    ):
        level = np.cumsum(group[args.return_col].to_numpy().astype(float))
        found = None
        try:
            for d in grid:
                entry = evaluate(level, d)
                found = entry
                if entry["adf_pvalue"] < args.alpha:
                    break
        except ValueError:
            # Level shorter than the FFD window at this d; nothing to report.
            found = None
        if found is None or len(level) < 30:
            skipped.append(str(asset))
            continue
        found["observations"] = len(level)
        found["stationary"] = bool(found["adf_pvalue"] < args.alpha)
        assets[str(asset)] = found

    if not assets:
        print("Error: No asset has enough observations for fractional differencing")
        return 1

    output = {
        "mode": "fixed" if args.d is not None else "min_d_search",
        "threshold": args.threshold,
        "alpha": args.alpha,
        "assets": assets,
        "skipped_assets": sorted(skipped),
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    print(f"\nFractional differentiation  mode={output['mode']}  alpha={args.alpha}")
    print("=" * 62)
    print(f"{'Asset':<14}{'d':>7}{'ADF p':>9}{'Corr':>9}{'Window':>9}{'Stat?':>8}")
    print("-" * 62)
    for name, info in assets.items():
        corr = info["correlation_with_original"]
        corr_s = f"{corr:>9.3f}" if corr is not None else f"{'n/a':>9}"
        print(
            f"{name:<14}{info['d']:>7.2f}{info['adf_pvalue']:>9.3f}{corr_s}"
            f"{info['window_width']:>9d}{'yes' if info['stationary'] else 'no':>8}"
        )
    return 0


def cmd_riskparity(args: argparse.Namespace) -> int:
    """Report risk parity weights, risk shares and portfolio volatility.

    Returns are pivoted to a date x asset panel (dates where every asset has a
    return), trimmed to the last ``--lookback`` rows, and fed to
    ``RiskParityOptimizer``.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.risk_parity import RiskParityOptimizer

    if args.lookback < 20:
        print(f"Error: --lookback must be at least 20, got {args.lookback}")
        return 1

    settings = Settings()
    features_path = (
        Path(args.features)
        if args.features
        else Path(settings.data.gold_dir) / "features.parquet"
    )
    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    try:
        df = pl.read_parquet(features_path)
    except Exception as e:
        print(f"Error reading features file: {e}")
        return 1

    if args.asset_col:
        asset_col = args.asset_col
    elif "asset_id" in df.columns:
        asset_col = "asset_id"
    else:
        asset_col = "ticker"

    for column in (asset_col, args.return_col, args.date_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in features file")
            print(f"Available columns: {df.columns}")
            return 1

    wide = (
        df.select([args.date_col, asset_col, args.return_col])
        .drop_nulls()
        .filter(pl.col(args.return_col).is_finite())
        .unique(subset=[args.date_col, asset_col], keep="last")
        .pivot(on=asset_col, index=args.date_col, values=args.return_col)
        .sort(args.date_col)
        .drop_nulls()
    )
    returns = wide.drop(args.date_col).to_pandas().tail(args.lookback)
    returns.columns = [str(c) for c in returns.columns]

    if returns.shape[1] < 2:
        print("Error: Need at least 2 assets with overlapping returns")
        return 1
    if len(returns) < 20:
        print(f"Error: Need at least 20 overlapping dates, got {len(returns)}")
        return 1

    optimizer = RiskParityOptimizer(returns, method=args.method)
    if args.method == "adaptive":
        weights = optimizer.optimize(lookback_period=args.lookback)
    else:
        weights = optimizer.optimize()

    cov = optimizer.cov_matrix.to_numpy()
    w = weights.to_numpy()
    port_var = float(w @ cov @ w)
    if port_var <= 0:
        print("Error: Portfolio variance is zero; returns carry no risk")
        return 1
    shares = w * (cov @ w) / port_var
    port_vol = float(np.sqrt(port_var))

    output = {
        "method": args.method,
        "lookback": args.lookback,
        "observations": len(returns),
        "portfolio_vol_daily": port_vol,
        "portfolio_vol_annualized": port_vol * float(np.sqrt(252)),
        "diversification_ratio": float(
            optimizer.calculate_diversification_ratio(weights)
        ),
        "assets": {
            name: {
                "weight": float(weights[name]),
                "risk_share": float(shares[i]),
                "volatility_annualized": float(np.sqrt(cov[i, i] * 252)),
            }
            for i, name in enumerate(returns.columns)
        },
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    print(f"\nRisk parity  method={args.method}  obs={len(returns)}")
    print("=" * 52)
    print(f"{'Asset':<14}{'Weight':>10}{'Risk share':>13}{'Ann.vol':>12}")
    print("-" * 52)
    for name, info in output["assets"].items():
        print(
            f"{name:<14}{info['weight']:>10.2%}{info['risk_share']:>13.2%}"
            f"{info['volatility_annualized']:>12.2%}"
        )
    print("-" * 52)
    print(
        f"Portfolio vol (ann.): {output['portfolio_vol_annualized']:.2%}  "
        f"Diversification ratio: {output['diversification_ratio']:.2f}"
    )
    return 0


def cmd_behavior(args: argparse.Namespace) -> int:
    """Flag emotional trading habits in the journal and price their cost.

    Closed trades with a PnL are checked for three habits: entering within
    ``--window-hours`` of a losing exit (revenge), sizing up more than 20% right
    after a loss, and positions more than two standard deviations above the
    average notional. Each flagged group is compared with the clean trades.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import pandas as pd

    from imst_quant.config.settings import Settings
    from imst_quant.utils.trade_clustering import (
        analyze_win_loss_clustering,
        detect_emotional_trading_signals,
    )
    from imst_quant.utils.trade_journal import TradeJournal

    if args.window_hours <= 0:
        print(f"Error: --window-hours must be positive, got {args.window_hours}")
        return 1

    journal_path = (
        Path(args.journal)
        if args.journal
        else Path(Settings().data.gold_dir) / "trade_journal.json"
    )
    if not journal_path.exists():
        print(f"Error: Trade journal not found at {journal_path}")
        return 1
    journal = TradeJournal()
    try:
        journal.load(journal_path)
    except Exception as e:
        print(f"Error reading trade journal: {e}")
        return 1

    trades = pd.DataFrame(
        [
            {
                "trade_id": t.trade_id,
                "symbol": t.symbol,
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "pnl": t.pnl,
                "notional": abs(t.quantity * t.entry_price),
            }
            for t in journal.trades
            if t.status == "closed" and t.pnl is not None and t.exit_time is not None
        ]
    )
    if len(trades) < 2:
        print(f"Error: Need at least 2 closed trades with PnL, got {len(trades)}")
        return 1
    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"] = pd.to_datetime(trades["exit_time"], utc=True)

    flagged = detect_emotional_trading_signals(
        trades, pnl_col="pnl", time_col="entry_time", size_col="notional"
    ).reset_index(drop=True)

    # Revenge: entered shortly after *any* earlier trade closed at a loss.
    loss_exits = (
        flagged.loc[flagged["pnl"] < 0, ["exit_time"]]
        .rename(columns={"exit_time": "last_loss_exit"})
        .sort_values("last_loss_exit")
    )
    flagged = pd.merge_asof(
        flagged,
        loss_exits,
        left_on="entry_time",
        right_on="last_loss_exit",
        direction="backward",
        allow_exact_matches=True,
    )
    flagged["revenge"] = (
        flagged["entry_time"] - flagged["last_loss_exit"]
    ) <= pd.Timedelta(hours=args.window_hours)

    flags = {
        "revenge": flagged["revenge"],
        "size_up_after_loss": flagged["size_increase_after_loss"],
        "oversized": flagged["unusually_large"],
    }
    clean = ~(flags["revenge"] | flags["size_up_after_loss"] | flags["oversized"])

    def _group(mask) -> dict:
        pnl = flagged.loc[mask, "pnl"]
        return {
            "trades": int(mask.sum()),
            "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
            "avg_pnl": float(pnl.mean()) if len(pnl) else None,
            "total_pnl": float(pnl.sum()),
        }

    output = {
        "closed_trades": len(flagged),
        "window_hours": args.window_hours,
        "groups": {name: _group(mask) for name, mask in flags.items()},
        "clean": _group(clean),
        "streaks": analyze_win_loss_clustering(flagged, pnl_col="pnl"),
        "revenge_trade_ids": flagged.loc[flags["revenge"], "trade_id"].tolist(),
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    def _fmt(value, spec: str) -> str:
        return "-" if value is None else format(value, spec)

    print(f"\nTrading behavior  {len(flagged)} closed trades")
    print("=" * 60)
    print(f"{'Group':<22}{'Trades':>8}{'Win rate':>10}{'Avg PnL':>10}{'Total':>10}")
    print("-" * 60)
    for name, g in [*output["groups"].items(), ("clean", output["clean"])]:
        print(
            f"{name:<22}{g['trades']:>8}{_fmt(g['win_rate'], '.0%'):>10}"
            f"{_fmt(g['avg_pnl'], ',.2f'):>10}{g['total_pnl']:>10,.2f}"
        )
    print("-" * 60)
    streaks = output["streaks"]
    print(
        f"Longest win/loss streak: {streaks['max_win_streak']}/"
        f"{streaks['max_loss_streak']}"
    )
    return 0


def cmd_corrregime(args: argparse.Namespace) -> int:
    """Report the current correlation regime and recent correlation shifts.

    Returns are pivoted to a date x asset panel (dates where every asset has a
    finite return). The last ``--window`` rows are classified against the
    thresholds and compared with the preceding ``--baseline`` rows; the last
    two windows are compared pair by pair to flag correlation breaks.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.correlation_regime import (
        correlation_stability,
        detect_correlation_regime,
    )

    if args.window < 10:
        print(f"Error: --window must be at least 10, got {args.window}")
        return 1
    if args.baseline <= args.window:
        print(
            f"Error: --baseline ({args.baseline}) must exceed --window ({args.window})"
        )
        return 1
    if not 0 <= args.decorrelated < args.elevated < args.crisis <= 1:
        print(
            "Error: thresholds must satisfy 0 <= --decorrelated < --elevated "
            "< --crisis <= 1"
        )
        return 1
    if args.change_threshold <= 0:
        print(
            f"Error: --change-threshold must be positive, got {args.change_threshold}"
        )
        return 1

    features_path = (
        Path(args.features)
        if args.features
        else Path(Settings().data.gold_dir) / "features.parquet"
    )
    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1
    try:
        df = pl.read_parquet(features_path)
    except Exception as e:
        print(f"Error reading features file: {e}")
        return 1

    if args.asset_col:
        asset_col = args.asset_col
    elif "asset_id" in df.columns:
        asset_col = "asset_id"
    else:
        asset_col = "ticker"
    for column in (asset_col, args.return_col, args.date_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in features file")
            print(f"Available columns: {df.columns}")
            return 1

    wide = (
        df.select([args.date_col, asset_col, args.return_col])
        .drop_nulls()
        .filter(pl.col(args.return_col).is_finite())
        .unique(subset=[args.date_col, asset_col], keep="last")
        .pivot(on=asset_col, index=args.date_col, values=args.return_col)
        .sort(args.date_col)
        .drop_nulls()
    )
    returns = wide.drop(args.date_col).tail(args.baseline)
    returns.columns = [str(c) for c in returns.columns]

    if returns.width < 2:
        print("Error: Need at least 2 assets with overlapping returns")
        return 1
    if returns.height < args.window:
        print(
            f"Error: Need at least {args.window} overlapping dates, "
            f"got {returns.height}"
        )
        return 1

    regime = detect_correlation_regime(
        returns,
        window=args.window,
        baseline_window=args.baseline,
        crisis_threshold=args.crisis,
        elevated_threshold=args.elevated,
        decorrelated_threshold=args.decorrelated,
    )
    stability = correlation_stability(
        returns, window=args.window, change_threshold=args.change_threshold
    )
    has_prior_window = returns.height >= 2 * args.window

    output = {
        "regime": regime.regime.value,
        "assets": returns.width,
        "observations": returns.height,
        "window": args.window,
        "mean_abs_correlation": regime.mean_correlation,
        "median_abs_correlation": regime.median_correlation,
        "max_abs_correlation": regime.max_correlation,
        "min_abs_correlation": regime.min_correlation,
        "correlation_dispersion": regime.correlation_dispersion,
        "pc1_variance_share": regime.eigenvalue_concentration,
        "divergence_from_baseline": regime.divergence_from_baseline,
        "stability": {
            "compared": has_prior_window,
            "is_stable": stability.is_stable,
            "frobenius_distance": stability.frobenius_distance,
            "max_pairwise_change": stability.max_pairwise_change,
            "unstable_pairs": [
                {"pair": [a, b], "change": change}
                for a, b, change in stability.unstable_pairs
            ],
        },
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    print(
        f"\nCorrelation regime: {output['regime'].upper()}  "
        f"({returns.width} assets, last {args.window} of {returns.height} days)"
    )
    print("=" * 56)
    print(f"Mean |corr|:              {regime.mean_correlation:.3f}")
    print(
        f"Median / min / max:       {regime.median_correlation:.3f} / "
        f"{regime.min_correlation:.3f} / {regime.max_correlation:.3f}"
    )
    print(f"PC1 variance share:       {regime.eigenvalue_concentration:.1%}")
    print(f"Divergence vs baseline:   {regime.divergence_from_baseline:.3f}")
    if not has_prior_window:
        print(f"Stability: need {2 * args.window} days to compare windows")
    elif stability.is_stable:
        print(
            f"Stable: no pair moved >= {args.change_threshold:.2f} "
            f"(max change {stability.max_pairwise_change:.3f})"
        )
    else:
        print(f"Unstable pairs (|change| >= {args.change_threshold:.2f}):")
        for a, b, change in stability.unstable_pairs[:10]:
            print(f"  {a} / {b}: {change:.3f}")
    return 0


def cmd_riskbudget(args: argparse.Namespace) -> int:
    """Report which assets drive a given portfolio's volatility and tail loss.

    Unlike ``riskparity`` (which solves for weights), this takes the weights
    you hold and splits portfolio volatility and historical CVaR into
    per-asset shares that each sum to 100%.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.risk_decomposition import (
        calculate_component_risk,
        calculate_diversification_ratio,
        calculate_marginal_risk,
        tail_risk_decomposition,
    )

    if args.lookback < 20:
        print(f"Error: --lookback must be at least 20, got {args.lookback}")
        return 1
    if not 0.5 <= args.confidence < 1:
        print(f"Error: --confidence must be in [0.5, 1), got {args.confidence}")
        return 1

    requested = None
    if args.weights:
        requested = {}
        for pair in args.weights.split(","):
            name, sep, value = pair.partition("=")
            name = name.strip()
            try:
                weight = float(value)
            except ValueError:
                weight = float("nan")
            if not sep or not name or not np.isfinite(weight):
                print(f"Error: Invalid --weights entry {pair!r}, expected asset=weight")
                return 1
            if name in requested:
                print(f"Error: Duplicate asset {name!r} in --weights")
                return 1
            requested[name] = weight
        if abs(sum(requested.values())) < 1e-12:
            print("Error: --weights must not sum to zero")
            return 1

    settings = Settings()
    features_path = (
        Path(args.features)
        if args.features
        else Path(settings.data.gold_dir) / "features.parquet"
    )
    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    try:
        df = pl.read_parquet(features_path)
    except Exception as e:
        print(f"Error reading features file: {e}")
        return 1

    if args.asset_col:
        asset_col = args.asset_col
    elif "asset_id" in df.columns:
        asset_col = "asset_id"
    else:
        asset_col = "ticker"

    for column in (asset_col, args.return_col, args.date_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in features file")
            print(f"Available columns: {df.columns}")
            return 1

    df = df.with_columns(pl.col(asset_col).cast(pl.Utf8))
    if requested is not None:
        unknown = sorted(set(requested) - set(df[asset_col].unique().to_list()))
        if unknown:
            print(f"Error: Assets not found in features file: {unknown}")
            return 1
        df = df.filter(pl.col(asset_col).is_in(list(requested)))

    wide = (
        df.select([args.date_col, asset_col, args.return_col])
        .drop_nulls()
        .filter(pl.col(args.return_col).is_finite())
        .unique(subset=[args.date_col, asset_col], keep="last")
        .pivot(on=asset_col, index=args.date_col, values=args.return_col)
        .sort(args.date_col)
        .drop_nulls()
    )
    returns = wide.drop(args.date_col).to_pandas().tail(args.lookback)
    returns.columns = [str(c) for c in returns.columns]

    if returns.shape[1] < 2:
        print("Error: Need at least 2 assets with overlapping returns")
        return 1
    if len(returns) < 20:
        print(f"Error: Need at least 20 overlapping dates, got {len(returns)}")
        return 1

    names = list(returns.columns)
    if requested is None:
        w = np.full(len(names), 1.0 / len(names))
    else:
        # Normalise so shares are comparable however the weights were scaled.
        total = sum(requested.values())
        w = np.array([requested[n] / total for n in names])

    cov = returns.cov().to_numpy()
    port_var = float(w @ cov @ w)
    if port_var <= 0:
        print("Error: Portfolio variance is zero; returns carry no risk")
        return 1
    marginal = calculate_marginal_risk(w, cov)
    _, vol_share = calculate_component_risk(w, cov)
    vols = np.sqrt(np.diag(cov))
    tail = tail_risk_decomposition(returns, w, confidence_level=args.confidence)
    cvar = float(tail["cvar"])

    assets = {
        name: {
            "weight": float(w[i]),
            "volatility_annualized": float(vols[i] * np.sqrt(252)),
            "marginal_risk": float(marginal[i]),
            "vol_share": float(vol_share[i]),
            "cvar_share": float(tail["component_cvar"][name] / cvar) if cvar else 0.0,
        }
        for i, name in enumerate(names)
    }
    output = {
        "observations": len(returns),
        "lookback": args.lookback,
        "confidence": args.confidence,
        "portfolio_vol_annualized": float(np.sqrt(port_var * 252)),
        "var": float(tail["var"]),
        "cvar": cvar,
        "diversification_ratio": float(calculate_diversification_ratio(w, vols, cov)),
        "top_risk_contributor": max(assets, key=lambda n: assets[n]["vol_share"]),
        "assets": assets,
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    print(f"\nRisk budget  obs={len(returns)}  confidence={args.confidence:.0%}")
    print("=" * 58)
    print(f"{'Asset':<14}{'Weight':>10}{'Ann.vol':>10}{'Vol share':>12}{'CVaR share':>12}")
    print("-" * 58)
    for name, info in assets.items():
        print(
            f"{name:<14}{info['weight']:>10.2%}{info['volatility_annualized']:>10.2%}"
            f"{info['vol_share']:>12.2%}{info['cvar_share']:>12.2%}"
        )
    print("-" * 58)
    print(
        f"Portfolio vol (ann.): {output['portfolio_vol_annualized']:.2%}  "
        f"VaR: {output['var']:.2%}  CVaR: {cvar:.2%}"
    )
    print(
        f"Diversification ratio: {output['diversification_ratio']:.2f}  "
        f"Top risk contributor: {output['top_risk_contributor']}"
    )
    return 0


def cmd_voltarget(args: argparse.Namespace) -> int:
    """Report volatility-targeted exposure per asset and how well it worked.

    For every asset, the exposure that would bring its trailing realized
    volatility to ``--target-vol`` is compared with ``--current-exposure`` to
    flag rebalances. A walk-forward backtest (exposure set from the window
    ending the day before) shows realized volatility before and after scaling,
    and inverse-volatility weights are given for a fully invested portfolio.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.volatility_targeting import (
        VolatilityTargeter,
        VolTargetConfig,
        vol_targeted_returns,
    )

    if args.target_vol <= 0:
        print(f"Error: --target-vol must be positive, got {args.target_vol}")
        return 1
    if args.lookback < 2:
        print(f"Error: --lookback must be at least 2, got {args.lookback}")
        return 1
    if args.max_leverage <= 0:
        print(f"Error: --max-leverage must be positive, got {args.max_leverage}")
        return 1
    if args.current_exposure < 0:
        print(
            f"Error: --current-exposure must be non-negative, got {args.current_exposure}"
        )
        return 1

    settings = Settings()
    features_path = (
        Path(args.features)
        if args.features
        else Path(settings.data.gold_dir) / "features.parquet"
    )
    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    try:
        df = pl.read_parquet(features_path)
    except Exception as e:
        print(f"Error reading features file: {e}")
        return 1

    if args.asset_col:
        asset_col = args.asset_col
    elif "asset_id" in df.columns:
        asset_col = "asset_id"
    else:
        asset_col = "ticker"

    for column in (asset_col, args.return_col, args.date_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in features file")
            print(f"Available columns: {df.columns}")
            return 1

    config = VolTargetConfig(
        target_vol=args.target_vol,
        lookback_days=args.lookback,
        max_leverage=args.max_leverage,
        rebalance_threshold=args.threshold,
    )
    targeter = VolatilityTargeter(config)

    panel = (
        df.select([args.date_col, asset_col, args.return_col])
        .drop_nulls()
        .filter(pl.col(args.return_col).is_finite())
    )
    assets = {}
    series_by_asset = {}
    skipped = []
    for (asset,), group in panel.sort(args.date_col).group_by(
        asset_col, maintain_order=True
    ):
        returns = group[args.return_col].to_pandas()
        # The backtest needs at least one bar after the first full window.
        if len(returns) <= args.lookback:
            skipped.append(str(asset))
            continue

        rebalance = targeter.rebalance_portfolio(returns, args.current_exposure)
        backtest = vol_targeted_returns(returns, config).dropna()
        raw = returns.loc[backtest.index]
        assets[str(asset)] = {
            "observations": len(returns),
            "realized_vol": float(rebalance["current_vol"]),
            "target_exposure": float(rebalance["new_exposure"]),
            "deviation_pct": float(rebalance["deviation_pct"]),
            "rebalance_needed": bool(rebalance["rebalance_needed"]),
            "backtest": {
                "days": len(backtest),
                "unscaled_vol": float(raw.std() * np.sqrt(252)),
                "scaled_vol": float(backtest["scaled_return"].std() * np.sqrt(252)),
                "mean_exposure": float(backtest["exposure"].mean()),
            },
        }
        series_by_asset[str(asset)] = returns

    if not assets:
        print(f"Error: No asset has more than {args.lookback} return observations")
        return 1

    weights = targeter.calculate_multi_asset_positions(series_by_asset)
    output = {
        "target_vol": args.target_vol,
        "lookback": args.lookback,
        "max_leverage": args.max_leverage,
        "current_exposure": args.current_exposure,
        "assets": assets,
        "inverse_vol_weights": {k: float(v) for k, v in weights.items()},
        "skipped_assets": sorted(skipped),
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    print(
        f"\nVolatility targeting  target={args.target_vol:.1%}  "
        f"lookback={args.lookback}d  max leverage={args.max_leverage:.2f}x"
    )
    print("=" * 79)
    print(
        f"{'Asset':<12}{'Real.vol':>10}{'Target exp':>12}{'Rebal?':>8}"
        f"{'Unscaled':>11}{'Scaled':>10}{'Weight':>10}"
    )
    print("-" * 79)
    for asset, info in assets.items():
        bt = info["backtest"]
        print(
            f"{asset:<12}{info['realized_vol']:>10.2%}"
            f"{info['target_exposure']:>11.2f}x"
            f"{'yes' if info['rebalance_needed'] else 'no':>8}"
            f"{bt['unscaled_vol']:>11.2%}{bt['scaled_vol']:>10.2%}"
            f"{weights[asset]:>10.2%}"
        )
    print(
        "\nReal.vol: trailing annualized vol. Unscaled/Scaled: backtest vol "
        "before/after targeting."
    )
    if skipped:
        print(f"Skipped (<= {args.lookback} observations): {', '.join(sorted(skipped))}")
    return 0


def cmd_pbo(args: argparse.Namespace) -> int:
    """Report the probability that picking the best backtest variant overfits.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.backtest_overfitting import probability_of_backtest_overfitting

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    if "date" in df.columns:
        df = df.sort("date")
    if args.columns:
        columns = [c.strip() for c in args.columns.split(",") if c.strip()]
        missing = [c for c in columns if c not in df.columns]
        if missing:
            print(f"Error: Columns not found: {missing}")
            print(f"Available columns: {df.columns}")
            return 1
    else:
        columns = [c for c, t in df.schema.items() if t.is_numeric()]

    try:
        result = probability_of_backtest_overfitting(
            df.select(pl.col(columns).cast(pl.Float64)).to_numpy(),
            n_blocks=args.blocks,
        )
    except (ValueError, pl.exceptions.PolarsError) as e:
        print(f"Error: {e}")
        return 1

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Probability of Backtest Overfitting (CSCV) ===\n")
    print(f"Variants:          {result['n_strategies']:>10,}")
    print(f"Observations:      {result['n_observations']:>10,}")
    print(f"Splits:            {result['n_splits']:>10,}\n")
    print(f"PBO:               {result['pbo']:>10.1%}")
    print(f"Median logit:      {result['logit_median']:>10.2f}")
    print(f"P(OOS Sharpe < 0): {result['prob_oos_loss']:>10.1%}")
    print(f"IS->OOS slope:     {result['degradation_slope']:>10.2f}")
    if result["pbo"] > 0.5:
        print("\nBest in-sample variant usually ranks below median out-of-sample: likely overfit.")
    print()
    return 0


def cmd_bootstrap(args: argparse.Namespace) -> int:
    """Report block-bootstrap confidence intervals for headline strategy metrics.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.block_bootstrap import bootstrap_metrics

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    if args.returns_col not in df.columns:
        print(f"Error: Column '{args.returns_col}' not found")
        print(f"Available columns: {df.columns}")
        return 1

    if "date" in df.columns:
        df = df.sort("date")

    try:
        result = bootstrap_metrics(
            df[args.returns_col].cast(pl.Float64).to_numpy(),
            n_resamples=args.resamples,
            mean_block=args.block,
            confidence=args.confidence,
            periods_per_year=args.periods,
            seed=args.seed,
        )
    except (ValueError, pl.exceptions.PolarsError) as e:
        print(f"Error: {e}")
        return 1

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    pct = f"{result['confidence']:.0%}"
    print("\n=== Bootstrap Confidence Intervals ===\n")
    print(f"Observations:   {result['n_observations']:>10,}")
    print(f"Resamples:      {result['n_resamples']:>10,}")
    print(f"Mean Block:     {result['mean_block']:>10.1f} periods\n")
    print(f"{'Metric':<15}{'Point':>10}{pct + ' Low':>12}{pct + ' High':>12}")
    for name, label, fmt in (
        ("sharpe", "Sharpe", "{:>10.2f}"),
        ("annual_return", "Annual Return", "{:>10.2%}"),
        ("max_drawdown", "Max Drawdown", "{:>10.2%}"),
    ):
        m = result[name]
        print(
            f"{label:<15}{fmt.format(m['point'])}"
            f"  {fmt.format(m['lower'])}  {fmt.format(m['upper'])}"
        )
    print(f"\nP(Sharpe > 0):  {result['prob_positive_sharpe']:>10.1%}")
    if result["sharpe"]["lower"] <= 0 <= result["sharpe"]["upper"]:
        print("Sharpe interval includes zero: edge is not distinguishable from luck.")
    print()
    return 0


def cmd_taildep(args: argparse.Namespace) -> int:
    """Report pairwise lower/upper tail dependence across assets.

    Lower tail dependence is P(B in its worst tail | A in its worst tail);
    independent assets score ``1 - quantile``, perfectly co-moving ones 1.
    ``crash_asymmetry`` = lower - upper: positive pairs fall together more
    than they rise together, so diversification fails exactly when needed.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import itertools
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.tail_risk import tail_dependency

    if not 0.5 < args.quantile < 1.0:
        print(f"Error: --quantile must be in (0.5, 1.0), got {args.quantile}")
        return 1
    if args.top < 1:
        print(f"Error: --top must be at least 1, got {args.top}")
        return 1

    features_path = (
        Path(args.features)
        if args.features
        else Path(Settings().data.gold_dir) / "features.parquet"
    )
    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1
    try:
        df = pl.read_parquet(features_path)
    except Exception as e:
        print(f"Error reading features file: {e}")
        return 1

    if args.asset_col:
        asset_col = args.asset_col
    elif "asset_id" in df.columns:
        asset_col = "asset_id"
    else:
        asset_col = "ticker"
    for column in (asset_col, args.return_col, args.date_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in features file")
            print(f"Available columns: {df.columns}")
            return 1

    wide = (
        df.select([args.date_col, asset_col, args.return_col])
        .drop_nulls()
        .filter(pl.col(args.return_col).is_finite())
        .unique(subset=[args.date_col, asset_col], keep="last")
        .pivot(on=asset_col, index=args.date_col, values=args.return_col)
        .sort(args.date_col)
        .drop_nulls()
    )
    returns = wide.drop(args.date_col)
    returns.columns = [str(c) for c in returns.columns]

    # Need a handful of tail days per asset for the ratio to mean anything
    min_obs = int(np.ceil(5 / (1 - args.quantile)))
    if returns.width < 2:
        print("Error: Need at least 2 assets with overlapping returns")
        return 1
    if returns.height < min_obs:
        print(
            f"Error: Need at least {min_obs} overlapping dates for "
            f"--quantile {args.quantile}, got {returns.height}"
        )
        return 1

    pairs = []
    for a, b in itertools.combinations(returns.columns, 2):
        lower, upper = tail_dependency(returns[a], returns[b], quantile=args.quantile)
        corr = float(np.corrcoef(returns[a].to_numpy(), returns[b].to_numpy())[0, 1])
        pairs.append({
            "asset_a": a,
            "asset_b": b,
            "lower_tail_dep": lower,
            "upper_tail_dep": upper,
            "crash_asymmetry": lower - upper,
            "correlation": corr if np.isfinite(corr) else 0.0,
        })
    pairs.sort(key=lambda p: p["lower_tail_dep"], reverse=True)

    payload = {
        "n_dates": returns.height,
        "n_assets": returns.width,
        "quantile": args.quantile,
        "independence_baseline": 1 - args.quantile,
        "mean_lower_tail_dep": float(np.mean([p["lower_tail_dep"] for p in pairs])),
        "mean_upper_tail_dep": float(np.mean([p["upper_tail_dep"] for p in pairs])),
        "pairs": pairs[: args.top],
    }

    if args.json:
        print(json_module.dumps(payload, indent=2))
        return 0

    print("\n=== Tail Dependence ===\n")
    print(f"Dates x Assets:      {payload['n_dates']} x {payload['n_assets']}")
    print(f"Tail:                worst/best {1 - args.quantile:.0%} of days")
    print(f"Independent pairs:   {payload['independence_baseline']:.2f}")
    print(f"Mean lower tail dep: {payload['mean_lower_tail_dep']:.2f}")
    print(f"Mean upper tail dep: {payload['mean_upper_tail_dep']:.2f}")
    print()
    print(f"{'Pair':<24}{'Lower':>8}{'Upper':>8}{'Asym':>8}{'Corr':>8}")
    for p in payload["pairs"]:
        name = f"{p['asset_a']}/{p['asset_b']}"
        print(
            f"{name:<24}{p['lower_tail_dep']:>8.2f}{p['upper_tail_dep']:>8.2f}"
            f"{p['crash_asymmetry']:>+8.2f}{p['correlation']:>8.2f}"
        )
    return 0


def cmd_drift(args: argparse.Namespace) -> int:
    """Report weight drift vs targets, the rebalance trigger and the orders to fix it.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module
    import math
    from dataclasses import asdict

    import polars as pl

    from imst_quant.utils.rebalance_signals import rebalance_summary

    path = Path(args.portfolio)
    if not path.exists():
        print(f"Error: Portfolio file not found: {path}")
        return 1
    try:
        df = pl.read_parquet(path)
    except Exception as e:
        print(f"Error reading portfolio file: {e}")
        return 1

    cols = (args.symbol_col, args.weight_col, args.target_col)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {df.columns}")
        return 1
    if not (math.isfinite(args.value) and args.value > 0):
        print(f"Error: --value must be positive, got {args.value}")
        return 1
    if not (args.min_trade >= 0 and args.cost_bps >= 0):
        print("Error: --min-trade and --cost-bps must be non-negative")
        return 1
    if not (args.abs_threshold > 0 and args.rel_threshold > 0):
        print("Error: thresholds must be positive")
        return 1

    current: dict = {}
    target: dict = {}
    for sym, w, t in df.select(cols).iter_rows():
        w = 0.0 if w is None else float(w)
        t = 0.0 if t is None else float(t)
        if sym is None or not (math.isfinite(w) and math.isfinite(t)):
            # A NaN weight would silently pass every threshold comparison
            print(f"Error: non-finite or missing value for symbol {sym!r}")
            return 1
        sym = str(sym)
        current[sym] = current.get(sym, 0.0) + w
        target[sym] = target.get(sym, 0.0) + t
    if not current:
        print("Error: portfolio file has no rows")
        return 1

    summary = rebalance_summary(
        current,
        target,
        portfolio_value=args.value,
        abs_threshold=args.abs_threshold,
        rel_threshold=args.rel_threshold,
        transaction_cost_bps=args.cost_bps,
        min_trade_size=args.min_trade,
    )
    target_sum = sum(target.values())

    if args.json:
        payload = asdict(summary)
        for d in payload["drift_metrics"]:
            if not math.isfinite(d["relative_drift"]):
                d["relative_drift"] = None  # target 0: relative drift undefined
        payload["target_weight_sum"] = target_sum
        print(json_module.dumps(payload, indent=2))
        return 0

    print("\n=== Rebalance Drift ===\n")
    print(f"{'Symbol':<10}{'Current':>10}{'Target':>10}{'Drift':>10}{'Rel':>10}")
    for d in sorted(summary.drift_metrics, key=lambda d: -abs(d.absolute_drift)):
        rel = f"{d.relative_drift:>+10.1%}" if math.isfinite(d.relative_drift) else f"{'exit':>10}"
        print(
            f"{d.asset:<10}{d.current_weight:>10.2%}{d.target_weight:>10.2%}"
            f"{d.absolute_drift:>+10.2%}{rel}"
        )
    print(f"\nMax abs drift:  {summary.max_absolute_drift:.2%}")
    print(f"Turnover:       {summary.total_turnover:.2%}")
    print(f"Signal:         {'REBALANCE' if summary.trigger else 'hold'} ({summary.reason})")
    if abs(target_sum - 1.0) > 0.01:
        print(f"Warning: target weights sum to {target_sum:.2%}, not 100%")
    if summary.orders:
        print("\nOrders:")
        for o in summary.orders:
            print(f"  {o.side:<5}{o.asset:<10}${o.dollar_amount:>14,.2f}")
        print(f"\nEstimated cost: ${summary.estimated_cost:,.2f}")
    print()
    return 0


def cmd_rebalance(args: argparse.Namespace) -> int:
    """Compare rebalancing policies for a target allocation over past returns.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module
    import math

    import numpy as np
    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.rebalance_strategies import simulate_policy

    if not 0 <= args.cost_bps < 10_000:
        print(f"Error: --cost-bps must be between 0 and 10000, got {args.cost_bps}")
        return 1
    try:
        bands = [float(b) for b in args.bands.split(",") if b.strip()]
    except ValueError:
        bands = [math.nan]
    if not all(0 < b < 1 for b in bands):
        print(f"Error: --bands must be numbers between 0 and 1, got {args.bands!r}")
        return 1

    path = (
        Path(args.features)
        if args.features
        else Path(Settings().data.gold_dir) / "features.parquet"
    )
    if not path.exists():
        print(f"Error: Features file not found at {path}")
        return 1
    try:
        df = pl.read_parquet(path)
    except Exception as e:
        print(f"Error reading features file: {e}")
        return 1

    asset_col = "asset_id" if "asset_id" in df.columns else "ticker"
    missing = [c for c in ("date", asset_col, args.return_col) if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {df.columns}")
        return 1
    if df["date"].dtype == pl.String:
        df = df.with_columns(pl.col("date").str.slice(0, 10).str.to_date(strict=False))
    if not df["date"].dtype.is_temporal():
        print(f"Error: date column must hold dates, got {df['date'].dtype}")
        return 1

    available = sorted(str(a) for a in df[asset_col].drop_nulls().unique())
    if args.weights:
        target: dict = {}
        for pair in args.weights.split(","):
            name, sep, value = pair.partition("=")
            name = name.strip()
            try:
                weight = float(value)
            except ValueError:
                weight = math.nan
            if not sep or not name or name in target or not 0 < weight <= 1:
                print(f"Error: Invalid --weights entry {pair!r}, expected asset=weight in (0, 1]")
                return 1
            target[name] = weight
        unknown = [a for a in target if a not in available]
        if unknown:
            print(f"Error: No returns for {', '.join(unknown)}. Available: {', '.join(available)}")
            return 1
        total = sum(target.values())
        if abs(total - 1) > 0.001:
            print(f"Error: --weights must sum to 1, got {total:g}")
            return 1
        target = {a: w / total for a, w in target.items()}
    else:
        target = {a: 1 / len(available) for a in available}
    if len(target) < 2:
        print("Error: Need at least 2 assets to rebalance between")
        return 1

    # Only sessions where every asset has a return, so weights drift on real prices
    panel = (
        df.select("date", pl.col(asset_col).cast(pl.String), pl.col(args.return_col).cast(pl.Float64))
        .filter(pl.col(asset_col).is_in(list(target)) & pl.col(args.return_col).is_finite())
        .drop_nulls()
        .unique(subset=["date", asset_col], keep="last")
        .pivot(on=asset_col, index="date", values=args.return_col)
        .sort("date")
        .drop_nulls()
    )
    if panel.height < 20 or panel.width != len(target) + 1:
        print(f"Error: Need at least 20 dates shared by all assets, got {panel.height}")
        return 1

    dates = panel["date"].to_list()
    returns = panel.select(list(target)).to_numpy()
    weights = np.array(list(target.values()))
    policies = [("never", None, None)]
    policies += [(f, f, None) for f in ("weekly", "monthly", "quarterly", "yearly")]
    policies += [(f"band {b:.1%}", None, b) for b in bands]

    years = len(returns) / 252
    rows = []
    for name, frequency, band in policies:
        try:
            sim = simulate_policy(dates, returns, weights, frequency, band, args.cost_bps)
        except ValueError as e:
            print(f"Error: {e}")
            return 1
        stats = _equity_stats(sim["returns"], 252)
        rows.append({
            "policy": name,
            "cagr": (1 + stats["total_return"]) ** (1 / years) - 1,
            **stats,
            "rebalances": sim["rebalances"],
            "annual_turnover": sim["turnover"] / years,
            "annual_cost": sim["cost"] / years,
            "max_drift": sim["max_drift"],
        })

    if args.json:
        print(json_module.dumps({
            "start": str(dates[0]),
            "end": str(dates[-1]),
            "observations": len(returns),
            "cost_bps": args.cost_bps,
            "target_weights": target,
            "policies": rows,
        }, indent=2))
        return 0

    print(f"\nRebalancing policies  {dates[0]} to {dates[-1]}  cost={args.cost_bps:g} bps")
    print("Target: " + ", ".join(f"{a} {w:.1%}" for a, w in target.items()))
    print("=" * 84)
    print(
        f"{'Policy':<12}{'CAGR':>9}{'Vol':>9}{'Sharpe':>8}{'Max DD':>9}"
        f"{'Trades':>8}{'Turnover':>10}{'Cost/yr':>9}{'Max drift':>10}"
    )
    print("-" * 84)
    for r in rows:
        print(
            f"{r['policy']:<12}{r['cagr']:>9.2%}{r['volatility_annualized']:>9.2%}"
            f"{r['sharpe']:>8.2f}{r['max_drawdown']:>9.2%}{r['rebalances']:>8}"
            f"{r['annual_turnover']:>10.1%}{r['annual_cost']:>9.3%}{r['max_drift']:>10.2%}"
        )
    print("-" * 84)
    print("Turnover is the value traded per year; the initial purchase is not charged.")
    return 0


def cmd_paper(args: argparse.Namespace) -> int:
    """Replay an order blotter through the paper trading simulator.

    Orders run in timestamp order. Positions are marked at the latest price seen
    for each symbol, so equity and drawdown are sampled once per order.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module
    import math

    import polars as pl

    from imst_quant.paper_trading import OrderStatus, PaperTradingSimulator, SimulatorConfig

    path = Path(args.orders)
    if not path.exists():
        print(f"Error: Orders file not found: {path}")
        return 1
    if not (math.isfinite(args.cash) and args.cash > 0):
        print(f"Error: --cash must be positive, got {args.cash}")
        return 1
    if not 0 <= args.slippage_bps < 10_000:
        print("Error: --slippage-bps must be between 0 and 10000")
        return 1
    if not (args.commission >= 0 and args.min_commission >= 0):
        print("Error: --commission and --min-commission must be non-negative")
        return 1
    if args.max_position is not None and not args.max_position > 0:
        print("Error: --max-position must be positive")
        return 1

    try:
        if path.suffix.lower() == ".csv":
            df = pl.read_csv(path, try_parse_dates=True)
        else:
            df = pl.read_parquet(path)
    except Exception as e:
        print(f"Error reading orders file: {e}")
        return 1

    cols = ["timestamp", "symbol", "side", "quantity", "price"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {df.columns}")
        return 1
    if df.is_empty():
        print("Error: orders file has no rows")
        return 1
    if not df["timestamp"].dtype.is_temporal():
        print(f"Error: timestamp column must hold dates, got {df['timestamp'].dtype}")
        return 1

    # Check the whole blotter first: a half-replayed file gives a misleading result
    try:
        df = df.with_columns(
            pl.col("timestamp").cast(pl.Datetime),
            pl.col("symbol").cast(pl.String),
            pl.col("side").cast(pl.String).str.strip_chars().str.to_lowercase(),
            pl.col("quantity").cast(pl.Float64),
            pl.col("price").cast(pl.Float64),
        )
    except pl.exceptions.PolarsError as e:
        print(f"Error: orders file has values of the wrong type: {e}")
        return 1
    for i, (ts, symbol, side, qty, price) in enumerate(df.select(cols).iter_rows(), start=1):
        if ts is None or symbol is None:
            problem = "missing timestamp or symbol"
        elif side not in ("buy", "sell"):
            problem = f"side must be buy or sell, got {side!r}"
        elif qty is None or not (math.isfinite(qty) and qty > 0 and qty == int(qty)):
            problem = f"quantity must be a positive whole number, got {qty}"
        elif price is None or not (math.isfinite(price) and price > 0):
            problem = f"price must be positive, got {price}"
        else:
            continue
        print(f"Error: order {i}: {problem}")
        return 1

    sim = PaperTradingSimulator(
        args.cash,
        SimulatorConfig(
            slippage_bps=args.slippage_bps,
            commission_per_share=args.commission,
            min_commission=args.min_commission,
            allow_short_selling=not args.no_short,
            max_position_value=args.max_position,
        ),
    )
    marks: dict = {}
    peak, max_dd = args.cash, 0.0
    commission = slippage = traded = 0.0
    for ts, symbol, side, qty, price in (
        df.select(cols).sort("timestamp", maintain_order=True).iter_rows()
    ):
        marks[symbol] = price
        cash_before = sim.cash
        order = sim.submit_order(symbol, int(qty), side, price, timestamp=ts)
        if order.status == OrderStatus.FILLED:
            notional = order.price * qty
            cash_flow = sim.cash - cash_before
            commission += -cash_flow - notional if side == "buy" else notional - cash_flow
            slippage += abs(order.price - price) * qty
            traded += notional
        equity = sim.get_account_summary(marks)["total_equity"]
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)

    summary = sim.get_account_summary(marks)
    positions = [
        {
            **p,
            "last_price": marks[p["symbol"]],
            "market_value": p["quantity"] * marks[p["symbol"]],
            "unrealized_pnl": p["quantity"] * (marks[p["symbol"]] - p["avg_cost"]),
        }
        for p in sim.get_all_positions()
    ]
    rejected = [t for t in sim.get_trade_history() if t["status"] == "rejected"]
    output = {
        "initial_cash": args.cash,
        **{k: v for k, v in summary.items() if k != "unpriced_symbols"},
        "rejected_orders": len(rejected),
        "max_drawdown": max_dd,
        "traded_notional": traded,
        "commission_paid": commission,
        "slippage_cost": slippage,
        "positions": positions,
        "rejections": rejected,
    }
    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    print("\n=== Paper Trading Replay ===\n")
    print(f"Orders:         {summary['filled_orders']} filled, {len(rejected)} rejected")
    print(f"Final equity:   ${summary['total_equity']:,.2f} ({summary['return_pct']:+.2f}%)")
    print(f"Cash:           ${summary['cash']:,.2f}")
    print(f"Realized P&L:   ${summary['total_realized_pnl']:,.2f} (before commission)")
    print(f"Unrealized P&L: ${summary['total_unrealized_pnl']:,.2f}")
    print(f"Max drawdown:   {max_dd:.2%}")
    print(f"Costs:          ${commission:,.2f} commission + ${slippage:,.2f} slippage")
    if positions:
        print(f"\n{'Symbol':<10}{'Qty':>10}{'Avg cost':>12}{'Last':>12}{'Unrealized':>14}")
        for p in sorted(positions, key=lambda p: -abs(p["market_value"])):
            print(
                f"{p['symbol']:<10}{p['quantity']:>10}{p['avg_cost']:>12.2f}"
                f"{p['last_price']:>12.2f}{p['unrealized_pnl']:>14,.2f}"
            )
    if rejected:
        print("\nRejected:")
        for t in rejected:
            print(
                f"  {t['timestamp']}  {t['side']:<5}{t['quantity']} {t['symbol']} "
                f"@ {t['price']:.2f}: {t['reject_reason']}"
            )
    print()
    return 0


def cmd_sigvalidate(args: argparse.Namespace) -> int:
    """Gate a trading signal on Sharpe, hit rate and turnover thresholds.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 if the signal passes, 2 if it fails a check, 1 on bad input).
    """
    import json as json_module
    import math

    import numpy as np
    import pandas as pd

    from imst_quant.utils.signal_validator import check_signal_consistency, validate_signal_quality

    path = Path(args.data)
    if not path.exists():
        print(f"Error: Data file not found: {path}")
        return 1
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1
    missing = [c for c in (args.signal_col, args.returns_col) if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {list(df.columns)}")
        return 1

    signal = pd.to_numeric(df[args.signal_col], errors="coerce")
    returns = pd.to_numeric(df[args.returns_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    ok = signal.notna() & returns.notna()
    if ok.sum() < 3:
        print(f"Error: need at least 3 rows with finite signal and returns, got {int(ok.sum())}")
        return 1
    if not signal[ok].isin([-1, 0, 1]).all():
        print("Error: signal values must be -1, 0 or 1")
        return 1
    signal, returns = signal[ok].reset_index(drop=True), returns[ok].reset_index(drop=True)

    result = validate_signal_quality(
        signal, returns,
        min_sharpe=args.min_sharpe, min_hit_rate=args.min_hit_rate, max_turnover=args.max_turnover,
    )
    consistency = check_signal_consistency(signal, window=min(20, len(signal)))
    # Constant signals have undefined autocorrelation; keep JSON valid
    consistency = {k: (v if math.isfinite(v) else None) for k, v in consistency.items()}
    checks = {k: bool(v) for k, v in result["checks"].items()}
    passed = all(checks.values())

    if args.json:
        payload = {
            "passed": passed,
            "n_observations": len(signal),
            "sharpe": result["sharpe"],
            "hit_rate": result["hit_rate"],
            "turnover": result["turnover"],
            "checks": checks,
            "thresholds": result["thresholds"],
            "consistency": consistency,
        }
        print(json_module.dumps(payload, indent=2))
        return 0 if passed else 2

    mark = {True: "PASS", False: "FAIL"}
    print("\n=== Signal Validation ===\n")
    print(f"Observations: {len(signal)}")
    print(f"Sharpe:       {result['sharpe']:>8.2f}  (min {args.min_sharpe:.2f})  {mark[checks['sharpe_check']]}")
    print(f"Hit rate:     {result['hit_rate']:>8.1%}  (min {args.min_hit_rate:.1%})  {mark[checks['hit_rate_check']]}")
    print(f"Turnover:     {result['turnover']:>8.2f}  (max {args.max_turnover:.2f})  {mark[checks['turnover_check']]}")
    print(
        f"Long/Short/Flat: {consistency['pct_long']:.1%} / "
        f"{consistency['pct_short']:.1%} / {consistency['pct_flat']:.1%}"
    )
    print(f"\nVerdict: {'PASS' if passed else 'FAIL'}\n")
    return 0 if passed else 2


def cmd_stopsweep(args: argparse.Namespace) -> int:
    """Compare long-only trailing stops of several distances against buy-and-hold.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import numpy as np
    import pandas as pd

    from imst_quant.trading.trailing_stop import simulate_trailing_stop

    path = Path(args.data)
    if not path.exists():
        print(f"Error: Data file not found: {path}")
        return 1
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1
    if args.price_col not in df.columns:
        print(f"Error: Missing column '{args.price_col}'. Available columns: {list(df.columns)}")
        return 1
    try:
        pcts = sorted({float(x) for x in args.pcts.split(",") if x.strip()})
    except ValueError:
        print(f"Error: --pcts must be comma-separated numbers, got {args.pcts!r}")
        return 1
    if not pcts or any(not 0 < p < 1 for p in pcts):
        print("Error: every --pcts value must be between 0 and 1")
        return 1
    if args.cooldown < 0:
        print("Error: --cooldown must be >= 0")
        return 1

    prices = pd.to_numeric(df[args.price_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    prices = prices[prices > 0].tolist()
    if len(prices) < 2:
        print(f"Error: need at least 2 positive finite prices, got {len(prices)}")
        return 1

    rows = [{"pct": p, **simulate_trailing_stop(prices, p, args.cooldown)} for p in pcts]
    for r in rows:
        r["n_stops"] = int(r["n_stops"])
    best = max(rows, key=lambda r: r["total_return"])
    buy_hold = rows[0]["buy_hold_return"]

    if args.json:
        print(json_module.dumps({
            "n_prices": len(prices),
            "cooldown": args.cooldown,
            "buy_hold_return": buy_hold,
            "results": [{k: v for k, v in r.items() if k != "buy_hold_return"} for r in rows],
            "best_pct": best["pct"],
        }, indent=2))
        return 0

    print("\n=== Trailing Stop Sweep ===\n")
    print(f"Prices: {len(prices)}   Cooldown: {args.cooldown} bars   Buy & hold: {buy_hold:+.2%}\n")
    print(f"{'Stop':>6} {'Return':>9} {'vs B&H':>9} {'MaxDD':>8} {'Stops':>6} {'InMkt':>6}")
    for r in rows:
        print(
            f"{r['pct']:>6.1%} {r['total_return']:>+9.2%} {r['total_return'] - buy_hold:>+9.2%} "
            f"{r['max_drawdown']:>8.2%} {r['n_stops']:>6d} {r['time_in_market']:>6.0%}"
        )
    print(f"\nBest: {best['pct']:.1%} trailing stop ({best['total_return']:+.2%})\n")
    return 0


def cmd_chandelier(args: argparse.Namespace) -> int:
    """Report current chandelier exit stop levels for long and short positions.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import polars as pl

    from imst_quant.trading.trailing_stop import chandelier_exit

    path = Path(args.data)
    if not path.exists():
        print(f"Error: Data file not found: {path}")
        return 1
    try:
        df = pl.read_parquet(path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {df.columns}")
        return 1
    if args.period < 1:
        print("Error: --period must be >= 1")
        return 1
    if not args.mult > 0:
        print("Error: --mult must be > 0")
        return 1

    # Drop bars with any null/NaN/inf/non-positive price; one bad bar would
    # poison the Wilder ATR for every bar after it.
    df = df.select([pl.col(c).cast(pl.Float64, strict=False) for c in cols])
    df = df.filter(pl.all_horizontal([pl.col(c).is_finite() & (pl.col(c) > 0) for c in cols]))
    if df.height < args.period:
        print(f"Error: need at least {args.period} clean bars, got {df.height}")
        return 1

    out = chandelier_exit(
        df, period=args.period, multiplier=args.mult,
        high_col=args.high_col, low_col=args.low_col, close_col=args.close_col,
    )
    close = out[args.close_col]
    long_hits = int((close <= out["long_stop"]).fill_null(False).sum())
    short_hits = int((close >= out["short_stop"]).fill_null(False).sum())
    last = out.row(-1, named=True)
    c, ls, ss = last[args.close_col], last["long_stop"], last["short_stop"]
    result = {
        "n_bars": out.height,
        "period": args.period,
        "multiplier": args.mult,
        "close": c,
        "atr": last["atr"],
        "long_stop": ls,
        "short_stop": ss,
        "long_distance_pct": (c - ls) / c,
        "short_distance_pct": (ss - c) / c,
        "long_exit": c <= ls,
        "short_exit": c >= ss,
        "long_exit_bars": long_hits,
        "short_exit_bars": short_hits,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Chandelier Exit ===\n")
    print(f"Bars: {out.height}   Period: {args.period}   Multiplier: {args.mult}   ATR: {last['atr']:.4f}")
    print(f"Close: {c:.4f}\n")
    print(f"{'Side':<6} {'Stop':>12} {'Distance':>10} {'Exit now':>9} {'Exit bars':>10}")
    print(f"{'Long':<6} {ls:>12.4f} {result['long_distance_pct']:>+10.2%} "
          f"{'YES' if result['long_exit'] else 'no':>9} {long_hits:>10d}")
    print(f"{'Short':<6} {ss:>12.4f} {result['short_distance_pct']:>+10.2%} "
          f"{'YES' if result['short_exit'] else 'no':>9} {short_hits:>10d}")
    print()
    return 0


def cmd_supertrend(args: argparse.Namespace) -> int:
    """Report the current Supertrend trend, line level and flip history.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.technical_indicators import supertrend

    path = Path(args.data)
    if not path.exists():
        print(f"Error: Data file not found: {path}")
        return 1
    try:
        df = pl.read_parquet(path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {df.columns}")
        return 1
    if args.period < 1:
        print("Error: --period must be >= 1")
        return 1
    if not args.mult > 0:
        print("Error: --mult must be > 0")
        return 1

    # One null/NaN bar would poison the Wilder ATR and every band after it.
    df = df.select([pl.col(c).cast(pl.Float64, strict=False) for c in cols])
    df = df.filter(pl.all_horizontal([pl.col(c).is_finite() & (pl.col(c) > 0) for c in cols]))
    if df.height < args.period:
        print(f"Error: need at least {args.period} clean bars, got {df.height}")
        return 1

    out = supertrend(
        df, period=args.period, multiplier=args.mult,
        high_col=args.high_col, low_col=args.low_col, close_col=args.close_col,
    )
    dirs = out["st_direction"].drop_nulls().to_list()
    flips = sum(1 for a, b in zip(dirs, dirs[1:]) if a != b)
    bars_in_trend = 1
    for prev in reversed(dirs[:-1]):
        if prev != dirs[-1]:
            break
        bars_in_trend += 1
    last = out.row(-1, named=True)
    c, line, d = last[args.close_col], last["supertrend"], last["st_direction"]
    result = {
        "n_bars": out.height,
        "period": args.period,
        "multiplier": args.mult,
        "close": c,
        "atr": last["atr"],
        "supertrend": line,
        "trend": "up" if d == 1 else "down",
        "distance_pct": (c - line) / c,
        "bars_in_trend": bars_in_trend,
        "flipped_this_bar": len(dirs) > 1 and dirs[-2] != d,
        "flips": flips,
        "pct_bars_up": sum(1 for x in dirs if x == 1) / len(dirs),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Supertrend ===\n")
    print(f"Bars: {out.height}   Period: {args.period}   Multiplier: {args.mult}   ATR: {last['atr']:.4f}")
    print(f"Close: {c:.4f}   Supertrend: {line:.4f}   Distance: {result['distance_pct']:+.2%}")
    flag = "  (flipped this bar)" if result["flipped_this_bar"] else ""
    print(f"Trend: {result['trend'].upper()} for {bars_in_trend} bars{flag}")
    print(f"Flips: {flips}   Time in uptrend: {result['pct_bars_up']:.1%}")
    print()
    return 0


def cmd_squeeze(args: argparse.Namespace) -> int:
    """Report the Bollinger/Keltner volatility squeeze state.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.technical_indicators import bollinger_squeeze

    path = Path(args.data)
    if not path.exists():
        print(f"Error: Data file not found: {path}")
        return 1
    try:
        df = pl.read_parquet(path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {df.columns}")
        return 1
    if args.window < 2:
        print("Error: --window must be >= 2")
        return 1
    if not (args.bb_std > 0 and args.kc_mult > 0):
        print("Error: --bb-std and --kc-mult must be > 0")
        return 1

    # One null/NaN bar would poison the EMA/ATR for every bar after it.
    df = df.select([pl.col(c).cast(pl.Float64, strict=False) for c in cols])
    df = df.filter(pl.all_horizontal([pl.col(c).is_finite() & (pl.col(c) > 0) for c in cols]))
    if df.height < args.window:
        print(f"Error: need at least {args.window} clean bars, got {df.height}")
        return 1

    out = bollinger_squeeze(
        df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col,
        window=args.window, bb_std=args.bb_std, kc_mult=args.kc_mult,
    )
    flags = out["squeeze_on"].drop_nulls().to_list()
    if not flags:
        print("Error: not enough bars to evaluate the squeeze")
        return 1
    run = 0
    for f in reversed(flags):
        if f != flags[-1]:
            break
        run += 1
    episodes = sum(1 for a, b in zip([False] + flags, flags) if b and not a)
    last = out.row(-1, named=True)
    c, mid = last[args.close_col], last["kc_middle"]
    result = {
        "n_bars": out.height,
        "window": args.window,
        "squeeze_on": flags[-1],
        "squeeze_fired": last["squeeze_fired"],
        "bars_in_state": run,
        "squeeze_episodes": episodes,
        "pct_bars_squeezed": sum(flags) / len(flags),
        "bb_width": last["bb_width"],
        "close": c,
        "kc_middle": mid,
        "bias": "up" if c > mid else "down" if c < mid else "flat",
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    state = "ON" if result["squeeze_on"] else "off"
    print("\n" + "=== Volatility Squeeze ===" + "\n")
    print(f"Bars: {out.height}   Window: {args.window}   BB std: {args.bb_std}   KC mult: {args.kc_mult}")
    print(f"Squeeze: {state} for {run} bars   Episodes: {episodes}   Time squeezed: {result['pct_bars_squeezed']:.1%}")
    if result["squeeze_fired"]:
        print(f"FIRED this bar, bias {result['bias'].upper()} (close {c:.4f} vs midline {mid:.4f})")
    else:
        print(f"Bias: {result['bias']} (close {c:.4f} vs midline {mid:.4f})")
    print()
    return 0


def cmd_psar(args: argparse.Namespace) -> int:
    """Report the current Parabolic SAR trend, stop level and flip history.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.technical_indicators import parabolic_sar

    path = Path(args.data)
    if not path.exists():
        print(f"Error: Data file not found: {path}")
        return 1
    try:
        df = pl.read_parquet(path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {df.columns}")
        return 1
    if not (args.step > 0 and args.max_step >= args.step):
        print("Error: need --step > 0 and --max-step >= --step")
        return 1

    # A NaN high/low would compare false everywhere and freeze the SAR.
    df = df.select([pl.col(c).cast(pl.Float64, strict=False) for c in cols])
    df = df.filter(pl.all_horizontal([pl.col(c).is_finite() & (pl.col(c) > 0) for c in cols]))
    if df.height < 2:
        print(f"Error: need at least 2 clean bars, got {df.height}")
        return 1

    out = parabolic_sar(
        df, high_col=args.high_col, low_col=args.low_col,
        step=args.step, max_step=args.max_step,
    )
    dirs = out["psar_direction"].drop_nulls().to_list()
    flips = sum(1 for a, b in zip(dirs, dirs[1:]) if a != b)
    bars_in_trend = 1
    for prev in reversed(dirs[:-1]):
        if prev != dirs[-1]:
            break
        bars_in_trend += 1
    last = out.row(-1, named=True)
    c, sar, d = last[args.close_col], last["psar"], last["psar_direction"]
    result = {
        "n_bars": out.height,
        "step": args.step,
        "max_step": args.max_step,
        "close": c,
        "psar": sar,
        "trend": "up" if d == 1 else "down",
        "distance_pct": (c - sar) / c,
        "acceleration": last["psar_af"],
        "bars_in_trend": bars_in_trend,
        "flipped_this_bar": len(dirs) > 1 and dirs[-2] != d,
        "flips": flips,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n" + "=== Parabolic SAR ===" + "\n")
    print(f"Bars: {out.height}   Step: {args.step}   Max step: {args.max_step}")
    print(f"Close: {c:.4f}   SAR: {sar:.4f}   Distance: {result['distance_pct']:+.2%}   AF: {last['psar_af']:.2f}")
    flag = "  (reversed this bar)" if result["flipped_this_bar"] else ""
    print(f"Trend: {result['trend'].upper()} for {bars_in_trend} bars{flag}   Flips: {flips}")
    print()
    return 0


def _load_clean_ohlc(args: argparse.Namespace, cols: list, min_rows: int):
    """Read ``args.data`` and keep rows where every column in ``cols`` is finite and > 0.

    Returns the DataFrame, or None after printing an error.
    """
    import polars as pl

    path = Path(args.data)
    if not path.exists():
        print(f"Error: Data file not found: {path}")
        return None
    try:
        df = pl.read_parquet(path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return None
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {df.columns}")
        return None
    df = df.select([pl.col(c).cast(pl.Float64, strict=False) for c in cols])
    df = df.filter(pl.all_horizontal([pl.col(c).is_finite() & (pl.col(c) > 0) for c in cols]))
    if df.height < min_rows:
        print(f"Error: need at least {min_rows} clean bars, got {df.height}")
        return None
    return df


def cmd_donchian(args: argparse.Namespace) -> int:
    """Report the Donchian channel, where price sits in it, and breakouts.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import donchian_channels

    if args.window < 1:
        print("Error: --window must be >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col, args.close_col], args.window + 1)
    if df is None:
        return 1

    out = donchian_channels(
        df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col, window=args.window,
    )
    brk = out["dc_breakout"].to_list()
    hits = [i for i, b in enumerate(brk) if b]
    last = out.row(-1, named=True)
    c, up, lo = last[args.close_col], last["dc_upper"], last["dc_lower"]
    width = up - lo
    result = {
        "n_bars": out.height,
        "window": args.window,
        "close": c,
        "upper": up,
        "lower": lo,
        "middle": last["dc_middle"],
        "position_pct": (c - lo) / width if width else 0.5,
        "width_pct": width / c,
        "breakout_now": {1: "up", -1: "down"}.get(last["dc_breakout"], "none"),
        "last_breakout": ({1: "up", -1: "down"}[brk[hits[-1]]] if hits else None),
        "bars_since_breakout": (out.height - 1 - hits[-1]) if hits else None,
        "breakouts_up": sum(1 for b in brk if b == 1),
        "breakouts_down": sum(1 for b in brk if b == -1),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n" + "=== Donchian Channel ===" + "\n")
    print(f"Bars: {out.height}   Window: {args.window}")
    print(f"Close: {c:.4f}   Upper: {up:.4f}   Lower: {lo:.4f}   Middle: {last['dc_middle']:.4f}")
    print(f"Position in channel: {result['position_pct']:.0%}   Width: {result['width_pct']:.2%} of price")
    since = (
        f"{result['last_breakout'].upper()} {result['bars_since_breakout']} bars ago"
        if hits else "none"
    )
    print(f"Breakout this bar: {result['breakout_now'].upper()}   Last breakout: {since}")
    print(f"Breakouts: {result['breakouts_up']} up / {result['breakouts_down']} down")
    print()
    return 0


def cmd_aroon(args: argparse.Namespace) -> int:
    """Report Aroon up/down, the oscillator, trend regime and recent crossovers.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import aroon

    if args.period < 1:
        print("Error: --period must be >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col], args.period + 1)
    if df is None:
        return 1

    out = aroon(df, high_col=args.high_col, low_col=args.low_col, period=args.period)
    last = out.row(-1, named=True)
    up, down, osc = last["aroon_up"], last["aroon_down"], last["aroon_osc"]
    if up >= 70 and down <= 30:
        regime = "strong_up"
    elif down >= 70 and up <= 30:
        regime = "strong_down"
    else:
        regime = "consolidation"
    signs = [(o > 0) - (o < 0) for o in out["aroon_osc"].drop_nulls().to_list()]
    nonzero = [s for s in signs if s]
    crosses = sum(1 for a, b in zip(nonzero, nonzero[1:]) if a != b)
    result = {
        "n_bars": out.height,
        "period": args.period,
        "aroon_up": up,
        "aroon_down": down,
        "oscillator": osc,
        "regime": regime,
        "bars_since_high": round(args.period * (1 - up / 100)),
        "bars_since_low": round(args.period * (1 - down / 100)),
        "crossovers": crosses,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n" + "=== Aroon ===" + "\n")
    print(f"Bars: {out.height}   Period: {args.period}")
    print(f"Aroon Up: {up:.1f}   Aroon Down: {down:.1f}   Oscillator: {osc:+.1f}")
    print(f"Regime: {regime.replace('_', ' ').upper()}   "
          f"Bars since high/low: {result['bars_since_high']}/{result['bars_since_low']}   Crossovers: {crosses}")
    print()
    return 0


def cmd_vortex(args: argparse.Namespace) -> int:
    """Report the Vortex indicator (VI+/VI-), trend direction and VI crossovers.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import vortex

    if args.period < 1:
        print("Error: --period must be >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col, args.close_col], args.period + 1)
    if df is None:
        return 1

    out = vortex(df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col, period=args.period)
    diffs = out["vi_diff"].to_list()
    last = out.row(-1, named=True)
    if last["vi_diff"] is None:
        print("Error: true range is zero over the last window (flat prices); Vortex undefined")
        return 1
    # Sign per bar (0 = tie / undefined); a cross is a sign change between non-zero bars.
    signs = [((d > 0) - (d < 0)) if d is not None else 0 for d in diffs]
    cross_bars = []
    prev = 0
    for i, sgn in enumerate(signs):
        if sgn:
            if prev and sgn != prev:
                cross_bars.append(i)
            prev = sgn
    trend = "up" if last["vi_diff"] > 0 else "down" if last["vi_diff"] < 0 else "neutral"
    result = {
        "n_bars": out.height,
        "period": args.period,
        "vi_plus": last["vi_plus"],
        "vi_minus": last["vi_minus"],
        "vi_diff": last["vi_diff"],
        "trend": trend,
        "cross_now": bool(cross_bars) and cross_bars[-1] == out.height - 1,
        "bars_since_cross": (out.height - 1 - cross_bars[-1]) if cross_bars else None,
        "crossovers": len(cross_bars),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Vortex Indicator ===\n")
    print(f"Bars: {out.height}   Period: {args.period}")
    print(f"VI+: {result['vi_plus']:.4f}   VI-: {result['vi_minus']:.4f}   Diff: {result['vi_diff']:+.4f}")
    since = f"{result['bars_since_cross']} bars ago" if cross_bars else "none"
    print(f"Trend: {trend.upper()}   Cross this bar: {'YES' if result['cross_now'] else 'no'}   "
          f"Last cross: {since}   Crossovers: {len(cross_bars)}")
    print()
    return 0


def cmd_mfi(args: argparse.Namespace) -> int:
    """Report the Money Flow Index, its zone, recent change and time spent at extremes.

    Zero-volume bars are dropped with other unclean rows (they carry no flow).

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import money_flow_index

    if args.period < 1:
        print("Error: --period must be >= 1")
        return 1
    if not 50 <= args.overbought <= 100 or not 0 <= args.oversold <= 50:
        print("Error: need 50 <= --overbought <= 100 and 0 <= --oversold <= 50")
        return 1
    cols = [args.high_col, args.low_col, args.close_col, args.volume_col]
    df = _load_clean_ohlc(args, cols, args.period + 1)
    if df is None:
        return 1

    out = money_flow_index(
        df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col,
        volume_col=args.volume_col, period=args.period,
    )
    vals = out["mfi"].drop_nulls().to_list()
    now = vals[-1]

    def zone(v: float) -> str:
        return "overbought" if v >= args.overbought else "oversold" if v <= args.oversold else "neutral"

    z = zone(now)
    streak = 0
    for v in reversed(vals):
        if zone(v) != z:
            break
        streak += 1
    lookback = min(args.period, len(vals) - 1)
    result = {
        "n_bars": out.height,
        "period": args.period,
        "mfi": now,
        "zone": z,
        "bars_in_zone": streak,
        "mfi_change": now - vals[-1 - lookback],
        "pct_overbought": sum(v >= args.overbought for v in vals) / len(vals),
        "pct_oversold": sum(v <= args.oversold for v in vals) / len(vals),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Money Flow Index ===\n")
    print(f"Bars: {out.height}   Period: {args.period}   Bands: {args.oversold:g}/{args.overbought:g}")
    print(f"MFI: {now:.1f}   Zone: {z.upper()} ({streak} bars)   "
          f"Change over {lookback} bars: {result['mfi_change']:+.1f}")
    print(f"Time overbought: {result['pct_overbought']:.0%}   Time oversold: {result['pct_oversold']:.0%}")
    print()
    return 0


def cmd_ichimoku(args: argparse.Namespace) -> int:
    """Report Ichimoku: price vs cloud, TK cross, chikou confirmation and overall bias.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import ichimoku

    if min(args.tenkan, args.kijun, args.senkou, args.displacement) < 1:
        print("Error: --tenkan, --kijun, --senkou and --displacement must be >= 1")
        return 1
    # The cloud at the last bar needs full windows `displacement` bars back.
    need = max(args.tenkan, args.kijun, args.senkou) + args.displacement
    df = _load_clean_ohlc(args, [args.high_col, args.low_col, args.close_col], need)
    if df is None:
        return 1

    out = ichimoku(
        df, high_col=args.high_col, low_col=args.low_col, tenkan=args.tenkan,
        kijun=args.kijun, senkou=args.senkou, displacement=args.displacement,
    )
    last = out.row(-1, named=True)
    close = last[args.close_col]
    a, b = last["ichi_senkou_a"], last["ichi_senkou_b"]
    top, bottom = max(a, b), min(a, b)
    position = "above" if close > top else "below" if close < bottom else "inside"

    def color(x: float, y: float) -> str:
        return "green" if x > y else "red" if x < y else "flat"

    tk = (out["ichi_tenkan"] - out["ichi_kijun"]).to_list()
    signs = [((d > 0) - (d < 0)) if d is not None else 0 for d in tk]
    cross_at = None
    prev = 0
    for i, sgn in enumerate(signs):
        if sgn:
            if prev and sgn != prev:
                cross_at = i
            prev = sgn
    tk_state = {1: "bullish", -1: "bearish", 0: "flat"}[signs[-1]]
    past_close = out[args.close_col][-1 - args.displacement]
    chikou = "above" if close > past_close else "below" if close < past_close else "equal"
    if position == "above" and tk_state == "bullish" and chikou == "above":
        bias = "bullish"
    elif position == "below" and tk_state == "bearish" and chikou == "below":
        bias = "bearish"
    else:
        bias = "mixed"
    edge = {"above": top, "below": bottom}.get(position, close)
    result = {
        "n_bars": out.height,
        "close": close,
        "tenkan": last["ichi_tenkan"],
        "kijun": last["ichi_kijun"],
        "cloud_top": top,
        "cloud_bottom": bottom,
        "cloud_color": color(a, b),
        "future_cloud_color": color(last["ichi_lead_a"], last["ichi_lead_b"]),
        "price_vs_cloud": position,
        "distance_to_cloud_pct": (close - edge) / close,
        "tk_state": tk_state,
        "bars_since_tk_cross": (out.height - 1 - cross_at) if cross_at is not None else None,
        "chikou": chikou,
        "bias": bias,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Ichimoku Cloud ===\n")
    print(f"Bars: {out.height}   Windows: {args.tenkan}/{args.kijun}/{args.senkou}   "
          f"Displacement: {args.displacement}")
    print(f"Close: {close:.4f}   Tenkan: {result['tenkan']:.4f}   Kijun: {result['kijun']:.4f}")
    print(f"Cloud: {bottom:.4f} - {top:.4f} ({result['cloud_color']})   "
          f"Future cloud: {result['future_cloud_color']}")
    print(f"Price {position.upper()} cloud ({result['distance_to_cloud_pct']:+.2%})   "
          f"TK: {tk_state}   Chikou: {chikou} close {args.displacement} bars ago")
    since = f"{result['bars_since_tk_cross']} bars ago" if cross_at is not None else "none"
    print(f"Last TK cross: {since}   Bias: {bias.upper()}")
    print()
    return 0


def _streak(vals: list, label) -> int:
    """Count trailing items of ``vals`` whose ``label(v)`` equals that of the last item."""
    n, last = 0, label(vals[-1])
    for v in reversed(vals):
        if label(v) != last:
            break
        n += 1
    return n


def cmd_cmf(args: argparse.Namespace) -> int:
    """Report Chaikin Money Flow, pressure, zero-line crosses and price/flow divergence.

    Divergence compares the sign of the close change and the CMF change over the
    last ``period`` bars: price up with flow falling is bearish, and vice versa.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import chaikin_money_flow

    if args.period < 1:
        print("Error: --period must be >= 1")
        return 1
    if not 0 <= args.threshold < 1:
        print("Error: --threshold must be in [0, 1)")
        return 1
    cols = [args.high_col, args.low_col, args.close_col, args.volume_col]
    df = _load_clean_ohlc(args, cols, args.period + 1)
    if df is None:
        return 1

    out = chaikin_money_flow(
        df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col,
        volume_col=args.volume_col, period=args.period,
    ).drop_nulls("cmf")
    vals = out["cmf"].to_list()
    closes = out[args.close_col].to_list()
    now = vals[-1]

    def pressure(v: float) -> str:
        return "buying" if v > args.threshold else "selling" if v < -args.threshold else "neutral"

    signs = [(v > 0) - (v < 0) for v in vals]
    crosses, prev = [], 0
    for i, sgn in enumerate(signs):
        if sgn:
            if prev and sgn != prev:
                crosses.append(i)
            prev = sgn
    lookback = min(args.period, len(vals) - 1)
    d_price = closes[-1] - closes[-1 - lookback]
    d_flow = now - vals[-1 - lookback]
    divergence = (
        "bearish" if d_price > 0 and d_flow < 0 else "bullish" if d_price < 0 and d_flow > 0 else "none"
    )
    result = {
        "n_bars": df.height,
        "period": args.period,
        "cmf": now,
        "pressure": pressure(now),
        "bars_in_pressure": _streak(vals, pressure),
        "cmf_change": d_flow,
        "divergence": divergence,
        "bars_since_zero_cross": (len(vals) - 1 - crosses[-1]) if crosses else None,
        "zero_crosses": len(crosses),
        "pct_positive": sum(v > 0 for v in vals) / len(vals),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Chaikin Money Flow ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   Threshold: +/-{args.threshold:g}")
    print(f"CMF: {now:+.4f}   Pressure: {result['pressure'].upper()} ({result['bars_in_pressure']} bars)   "
          f"Change over {lookback} bars: {d_flow:+.4f}")
    since = f"{result['bars_since_zero_cross']} bars ago" if crosses else "none"
    print(f"Divergence: {divergence.upper()}   Last zero cross: {since}   "
          f"Time positive: {result['pct_positive']:.0%}")
    print()
    return 0


def cmd_chop(args: argparse.Namespace) -> int:
    """Report the Choppiness Index, trend/chop regime, its streak and time in each regime.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import choppiness_index

    if args.period < 2:
        print("Error: --period must be >= 2")
        return 1
    if not 0 <= args.trending < args.choppy <= 100:
        print("Error: need 0 <= --trending < --choppy <= 100")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col, args.close_col], args.period)
    if df is None:
        return 1

    vals = choppiness_index(
        df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col, period=args.period,
    )["chop"].drop_nulls().to_list()
    if not vals:
        print("Error: price range is zero in every window (flat prices); Choppiness undefined")
        return 1
    now = vals[-1]

    def regime(v: float) -> str:
        return "choppy" if v > args.choppy else "trending" if v < args.trending else "transition"

    lookback = min(args.period, len(vals) - 1)
    result = {
        "n_bars": df.height,
        "period": args.period,
        "chop": now,
        "regime": regime(now),
        "bars_in_regime": _streak(vals, regime),
        "chop_change": now - vals[-1 - lookback],
        "pct_choppy": sum(v > args.choppy for v in vals) / len(vals),
        "pct_trending": sum(v < args.trending for v in vals) / len(vals),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Choppiness Index ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   Bands: {args.trending:g}/{args.choppy:g}")
    print(f"CHOP: {now:.1f}   Regime: {result['regime'].upper()} ({result['bars_in_regime']} bars)   "
          f"Change over {lookback} bars: {result['chop_change']:+.1f}")
    print(f"Time choppy: {result['pct_choppy']:.0%}   Time trending: {result['pct_trending']:.0%}")
    print()
    return 0


def cmd_kama(args: argparse.Namespace) -> int:
    """Report the Kaufman Efficiency Ratio, KAMA, price position vs KAMA and crosses.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import kaufman_efficiency

    if args.period < 1:
        print("Error: --period must be >= 1")
        return 1
    if not 1 <= args.fast < args.slow:
        print("Error: need 1 <= --fast < --slow")
        return 1
    if not 0 < args.efficient <= 1:
        print("Error: --efficient must be in (0, 1]")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + 2)
    if df is None:
        return 1

    out = kaufman_efficiency(
        df, close_col=args.close_col, period=args.period, fast=args.fast, slow=args.slow,
    ).drop_nulls("kama")
    ers, kamas = out["er"].to_list(), out["kama"].to_list()
    closes = out[args.close_col].to_list()
    gaps = [c - k for c, k in zip(closes, kamas)]

    def side(g: float) -> str:
        return "above" if g > 0 else "below" if g < 0 else "at"

    def regime(e: float) -> str:
        return "efficient" if e >= args.efficient else "noisy"

    crosses, prev = [], 0
    for i, g in enumerate(gaps):
        sgn = (g > 0) - (g < 0)
        if sgn:
            if prev and sgn != prev:
                crosses.append(i)
            prev = sgn
    slope = kamas[-1] - kamas[-2]
    result = {
        "n_bars": df.height,
        "period": args.period,
        "er": ers[-1],
        "regime": regime(ers[-1]),
        "bars_in_regime": _streak(ers, regime),
        "kama": kamas[-1],
        "kama_slope": slope,
        "kama_direction": "up" if slope > 0 else "down" if slope < 0 else "flat",
        "close": closes[-1],
        "price_vs_kama": side(gaps[-1]),
        "distance_pct": gaps[-1] / kamas[-1],
        "bars_since_cross": (len(gaps) - 1 - crosses[-1]) if crosses else None,
        "crosses": len(crosses),
        "pct_efficient": sum(e >= args.efficient for e in ers) / len(ers),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Kaufman Adaptive Moving Average ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   Fast/Slow: {args.fast}/{args.slow}")
    print(f"ER: {ers[-1]:.3f}   Regime: {result['regime'].upper()} ({result['bars_in_regime']} bars)   "
          f"Time efficient: {result['pct_efficient']:.0%}")
    since = f"{result['bars_since_cross']} bars ago" if crosses else "none"
    print(f"KAMA: {kamas[-1]:.4f} ({result['kama_direction']})   Close {result['price_vs_kama']} KAMA by "
          f"{result['distance_pct']:+.2%}   Last cross: {since}")
    print()
    return 0


def cmd_elder(args: argparse.Namespace) -> int:
    """Report Elder Ray bull/bear power, EMA trend and Elder's buy/sell setups.

    Setups (Elder): buy when the EMA is rising and bear power is negative but
    rising; sell when the EMA is falling and bull power is positive but falling.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import elder_ray

    if args.period < 1:
        print("Error: --period must be >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col, args.close_col], args.period + 2)
    if df is None:
        return 1

    out = elder_ray(
        df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col, period=args.period,
    ).drop_nulls("ema_slope")
    bull, bear = out["bull_power"].to_list(), out["bear_power"].to_list()
    slope = out["ema_slope"][-1]
    if slope > 0 and bear[-1] < 0 and bear[-1] > bear[-2]:
        setup = "buy"
    elif slope < 0 and bull[-1] > 0 and bull[-1] < bull[-2]:
        setup = "sell"
    else:
        setup = "none"
    result = {
        "n_bars": df.height,
        "period": args.period,
        "ema": out["ema"][-1],
        "ema_trend": "rising" if slope > 0 else "falling" if slope < 0 else "flat",
        "bull_power": bull[-1],
        "bear_power": bear[-1],
        "bull_power_change": bull[-1] - bull[-2],
        "bear_power_change": bear[-1] - bear[-2],
        "setup": setup,
        "pct_bull_positive": sum(b > 0 for b in bull) / len(bull),
        "pct_bear_negative": sum(b < 0 for b in bear) / len(bear),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Elder Ray ===\n")
    print(f"Bars: {df.height}   EMA({args.period}): {result['ema']:.4f} ({result['ema_trend']})")
    print(f"Bull power: {bull[-1]:+.4f} ({result['bull_power_change']:+.4f})   "
          f"Bear power: {bear[-1]:+.4f} ({result['bear_power_change']:+.4f})")
    print(f"Setup: {setup.upper()}   Bull>0: {result['pct_bull_positive']:.0%}   "
          f"Bear<0: {result['pct_bear_negative']:.0%}")
    print()
    return 0


def cmd_pivots(args: argparse.Namespace) -> int:
    """Report next-session pivot levels from the last bar and where the close sits among them.

    Levels for the *next* bar come from the last completed bar. Position and
    nearest support/resistance are measured from the last close.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.technical_indicators import PIVOT_LEVELS, pivot_points

    df = _load_clean_ohlc(args, [args.high_col, args.low_col, args.close_col], 1)
    if df is None:
        return 1
    # Append a placeholder bar so the last real bar's levels land on it.
    pad = pl.DataFrame({c: [None] for c in df.columns}, schema=df.schema)
    row = pivot_points(
        pl.concat([df, pad]), high_col=args.high_col, low_col=args.low_col,
        close_col=args.close_col, method=args.method,
    ).row(-1, named=True)
    levels = {k: row[k] for k in PIVOT_LEVELS}
    close = df[args.close_col][-1]
    below = [(k, v) for k, v in levels.items() if v < close]
    above = [(k, v) for k, v in levels.items() if v > close]
    support = max(below, key=lambda kv: kv[1]) if below else None
    resistance = min(above, key=lambda kv: kv[1]) if above else None
    if support and resistance:
        zone = f"between {support[0]} and {resistance[0]}"
    elif support:
        zone = f"above {support[0]}"
    elif resistance:
        zone = f"below {resistance[0]}"
    else:
        zone = "at pivot"  # zero-range bar: every level equals the close
    result = {
        "n_bars": df.height,
        "method": args.method,
        "close": close,
        "levels": levels,
        "zone": zone,
        "bias": "bullish" if close > levels["pivot"] else "bearish" if close < levels["pivot"] else "neutral",
        "support": support[0] if support else None,
        "support_distance_pct": (support[1] - close) / close if support else None,
        "resistance": resistance[0] if resistance else None,
        "resistance_distance_pct": (resistance[1] - close) / close if resistance else None,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print(f"\n=== Pivot Points ({args.method}) ===\n")
    for k in reversed(PIVOT_LEVELS):
        print(f"  {k.upper():>5}: {levels[k]:.4f}")
    print(f"\nClose: {close:.4f}   Zone: {zone}   Bias: {result['bias'].upper()}")
    if support:
        print(f"Nearest support:    {support[0].upper()} ({result['support_distance_pct']:+.2%})")
    if resistance:
        print(f"Nearest resistance: {resistance[0].upper()} ({result['resistance_distance_pct']:+.2%})")
    print()
    return 0


def _last_cross(gaps: list):
    """Return ``(direction, bars_ago, count)`` for sign changes in ``gaps``.

    Zeros are skipped (a touch is not a cross). ``direction`` is ``"up"`` when
    the gap went negative to positive. ``(None, None, 0)`` when it never crossed.
    """
    crosses, prev = [], 0
    for i, g in enumerate(gaps):
        sgn = (g > 0) - (g < 0)
        if sgn:
            if prev and sgn != prev:
                crosses.append((i, "up" if sgn > 0 else "down"))
            prev = sgn
    if not crosses:
        return None, None, 0
    i, direction = crosses[-1]
    return direction, len(gaps) - 1 - i, len(crosses)


def cmd_sentdiv(args: argparse.Namespace) -> int:
    """Report sentiment/price divergence now and how past divergences played out.

    Each divergence *onset* (first bar of a run) is scored by the compounded
    return over the next ``--horizon`` bars; a hit is a forward return with the
    sign the divergence predicted (bullish = up). Onsets too close to the end to
    have a full horizon are skipped.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.utils.sentiment_signals import calculate_sentiment_divergence

    if args.window < 1 or args.horizon < 1:
        print("Error: --window and --horizon must be >= 1")
        return 1
    path = Path(args.data)
    if not path.exists():
        print(f"Error: Data file not found: {path}")
        return 1
    try:
        df = pl.read_parquet(path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1
    cols = [args.sentiment_col, args.return_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}. Available columns: {df.columns}")
        return 1
    df = df.select([pl.col(c).cast(pl.Float64, strict=False) for c in cols])
    df = df.filter(pl.all_horizontal([pl.col(c).is_finite() for c in cols]))
    if df.height < args.window + 2:
        print(f"Error: need at least {args.window + 2} clean rows, got {df.height}")
        return 1

    out = calculate_sentiment_divergence(
        df, sentiment_col=args.sentiment_col, price_returns_col=args.return_col, window=args.window,
    )
    sig = out["divergence_signal"].to_list()
    rets = df[args.return_col].to_numpy()
    growth = np.concatenate([[0.0], np.cumsum(np.log1p(np.clip(rets, -0.999999, None)))])

    scored = {1: [], -1: []}
    for i, v in enumerate(sig):
        if v and (i == 0 or sig[i - 1] != v) and i + args.horizon < len(sig):
            scored[v].append(float(np.expm1(growth[i + 1 + args.horizon] - growth[i + 1])))

    def summary(fwd: list, sign: int) -> dict:
        return {
            "count": len(fwd),
            "avg_forward_return": float(np.mean(fwd)) if fwd else None,
            "hit_rate": sum(r * sign > 0 for r in fwd) / len(fwd) if fwd else None,
        }

    last = out.row(-1, named=True)
    names = {1: "bullish", -1: "bearish", 0: "none"}
    result = {
        "n_bars": df.height,
        "window": args.window,
        "horizon": args.horizon,
        "sentiment_direction": last["sentiment_direction"],
        "price_direction": last["price_direction"],
        "divergence_now": names[sig[-1]],
        "bars_in_state": _streak(sig, lambda v: v),
        "pct_divergent": sum(1 for v in sig if v) / len(sig),
        "bullish": summary(scored[1], 1),
        "bearish": summary(scored[-1], -1),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    arrow = {1: "UP", -1: "DOWN", 0: "FLAT", None: "n/a"}
    print("\n=== Sentiment / Price Divergence ===\n")
    print(f"Bars: {df.height}   Window: {args.window}   Forward horizon: {args.horizon}")
    print(f"Sentiment: {arrow[last['sentiment_direction']]}   Price: {arrow[last['price_direction']]}   "
          f"Divergence: {result['divergence_now'].upper()} ({result['bars_in_state']} bars)")
    print(f"Time divergent: {result['pct_divergent']:.0%}")
    for side in ("bullish", "bearish"):
        st = result[side]
        if st["count"]:
            print(f"  Past {side:<8} onsets: {st['count']:>3}   avg fwd {st['avg_forward_return']:+.2%}   "
                  f"hit rate {st['hit_rate']:.0%}")
        else:
            print(f"  Past {side:<8} onsets:   0")
    print()
    return 0


def cmd_crsi(args: argparse.Namespace) -> int:
    """Report Connors RSI and its components on the last bar.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import connors_rsi

    if min(args.rsi_period, args.streak_period, args.rank_period) < 1:
        print("Error: --rsi-period, --streak-period and --rank-period must be >= 1")
        return 1
    if not 0 <= args.oversold < args.overbought <= 100:
        print("Error: need 0 <= --oversold < --overbought <= 100")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.rank_period + 2)
    if df is None:
        return 1

    out = connors_rsi(
        df, close_col=args.close_col, rsi_period=args.rsi_period,
        streak_period=args.streak_period, rank_period=args.rank_period,
    )
    vals = out["crsi"].drop_nulls().to_list()

    def zone(v: float) -> str:
        return "overbought" if v >= args.overbought else "oversold" if v <= args.oversold else "neutral"

    streak = out["crsi_streak"][-1]
    result = {
        "n_bars": df.height,
        "crsi": vals[-1],
        "zone": zone(vals[-1]),
        "bars_in_zone": _streak(vals, zone),
        "streak": streak,
        "change": vals[-1] - vals[-2] if len(vals) > 1 else None,
        "pct_overbought": sum(zone(v) == "overbought" for v in vals) / len(vals),
        "pct_oversold": sum(zone(v) == "oversold" for v in vals) / len(vals),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    run = f"{abs(streak)} {'up' if streak > 0 else 'down'} close{'s' * (abs(streak) > 1)}" if streak else "flat close"
    print("\n=== Connors RSI ===\n")
    print(f"Bars: {df.height}   RSI/Streak/Rank: {args.rsi_period}/{args.streak_period}/{args.rank_period}")
    print(f"CRSI: {vals[-1]:.1f}   Zone: {result['zone'].upper()} ({result['bars_in_zone']} bars)   Streak: {run}")
    print(f"Time overbought: {result['pct_overbought']:.0%}   oversold: {result['pct_oversold']:.0%}")
    print()
    return 0


def cmd_stochrsi(args: argparse.Namespace) -> int:
    """Report Stochastic RSI %K/%D, its zone, and the latest K/D cross.

    A K/D cross on the last bar reads as a signal only when %K came from the
    matching extreme zone (bullish cross out of oversold, bearish out of overbought).

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import stoch_rsi

    if min(args.rsi_period, args.stoch_period, args.k, args.d) < 1:
        print("Error: --rsi-period, --stoch-period, --k and --d must be >= 1")
        return 1
    if not 0 <= args.oversold < args.overbought <= 100:
        print("Error: need 0 <= --oversold < --overbought <= 100")
        return 1
    warmup = args.stoch_period + args.k + args.d - 2
    df = _load_clean_ohlc(args, [args.close_col], warmup + 2)
    if df is None:
        return 1

    out = stoch_rsi(
        df, close_col=args.close_col, rsi_period=args.rsi_period,
        stoch_period=args.stoch_period, k_smooth=args.k, d_smooth=args.d,
    ).drop_nulls("stochrsi_d")
    ks, ds = out["stochrsi_k"].to_list(), out["stochrsi_d"].to_list()

    def zone(v: float) -> str:
        return "overbought" if v >= args.overbought else "oversold" if v <= args.oversold else "neutral"

    direction, ago, n_cross = _last_cross([k - d for k, d in zip(ks, ds)])
    signal = "none"
    if ago == 0:
        if direction == "up" and zone(ks[-2]) == "oversold":
            signal = "buy"
        elif direction == "down" and zone(ks[-2]) == "overbought":
            signal = "sell"
    result = {
        "n_bars": df.height,
        "k": ks[-1],
        "d": ds[-1],
        "zone": zone(ks[-1]),
        "bars_in_zone": _streak(ks, zone),
        "last_cross": direction,
        "bars_since_cross": ago,
        "crosses": n_cross,
        "signal": signal,
        "pct_overbought": sum(zone(k) == "overbought" for k in ks) / len(ks),
        "pct_oversold": sum(zone(k) == "oversold" for k in ks) / len(ks),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Stochastic RSI ===\n")
    print(f"Bars: {df.height}   RSI/Stoch: {args.rsi_period}/{args.stoch_period}   K/D: {args.k}/{args.d}")
    print(f"%K: {ks[-1]:.1f}   %D: {ds[-1]:.1f}   Zone: {result['zone'].upper()} ({result['bars_in_zone']} bars)")
    since = f"{direction.upper()} {ago} bars ago" if direction else "none"
    print(f"Last K/D cross: {since}   Signal: {signal.upper()}")
    print(f"Time overbought: {result['pct_overbought']:.0%}   oversold: {result['pct_oversold']:.0%}")
    print()
    return 0


def cmd_trix(args: argparse.Namespace) -> int:
    """Report TRIX, its signal line, and the latest zero-line and signal crosses.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import trix

    if args.period < 1 or args.signal < 1:
        print("Error: --period and --signal must be >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], 3)
    if df is None:
        return 1

    out = trix(df, close_col=args.close_col, period=args.period, signal=args.signal).drop_nulls("trix")
    tx, sig = out["trix"].to_list(), out["trix_signal"].to_list()
    hist = [t - s for t, s in zip(tx, sig)]
    zero_dir, zero_ago, _ = _last_cross(tx)
    sig_dir, sig_ago, _ = _last_cross(hist)
    slope = tx[-1] - tx[-2]
    result = {
        "n_bars": df.height,
        "period": args.period,
        "trix": tx[-1],
        "signal": sig[-1],
        "histogram": hist[-1],
        "momentum": "bullish" if tx[-1] > 0 else "bearish" if tx[-1] < 0 else "flat",
        "direction": "rising" if slope > 0 else "falling" if slope < 0 else "flat",
        "vs_signal": "above" if hist[-1] > 0 else "below" if hist[-1] < 0 else "at",
        "last_zero_cross": zero_dir,
        "bars_since_zero_cross": zero_ago,
        "last_signal_cross": sig_dir,
        "bars_since_signal_cross": sig_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    def since(d, ago):
        return f"{d.upper()} {ago} bars ago" if d else "none"

    print("\n=== TRIX ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   Signal: {args.signal}")
    print(f"TRIX: {tx[-1]:+.4f}%/bar ({result['direction']})   Signal: {sig[-1]:+.4f}   "
          f"Histogram: {hist[-1]:+.4f}")
    print(f"Momentum: {result['momentum'].upper()}   TRIX {result['vs_signal']} signal")
    print(f"Zero-line cross: {since(zero_dir, zero_ago)}   Signal cross: {since(sig_dir, sig_ago)}")
    print()
    return 0


def cmd_uo(args: argparse.Namespace) -> int:
    """Report the Ultimate Oscillator on the last bar: zone, direction, time in extremes.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import ultimate_oscillator

    s, m, l = args.periods
    if not 1 <= s < m < l:
        print("Error: --periods must satisfy 1 <= SHORT < MED < LONG")
        return 1
    if not 0 <= args.oversold < args.overbought <= 100:
        print("Error: need 0 <= --oversold < --overbought <= 100")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col, args.close_col], l + 2)
    if df is None:
        return 1

    out = ultimate_oscillator(df, high_col=args.high_col, low_col=args.low_col,
                              close_col=args.close_col, periods=(s, m, l))
    vals = out["uo"].drop_nulls().to_list()

    def zone(v: float) -> str:
        return "overbought" if v >= args.overbought else "oversold" if v <= args.oversold else "neutral"

    change = vals[-1] - vals[-2]
    result = {
        "n_bars": df.height,
        "periods": [s, m, l],
        "uo": vals[-1],
        "zone": zone(vals[-1]),
        "bars_in_zone": _streak(vals, zone),
        "change": change,
        "direction": "rising" if change > 0 else "falling" if change < 0 else "flat",
        "pct_overbought": sum(zone(v) == "overbought" for v in vals) / len(vals),
        "pct_oversold": sum(zone(v) == "oversold" for v in vals) / len(vals),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Ultimate Oscillator ===\n")
    print(f"Bars: {df.height}   Periods: {s}/{m}/{l}")
    print(f"UO: {vals[-1]:.1f} ({result['direction']}, {change:+.1f})   "
          f"Zone: {result['zone'].upper()} ({result['bars_in_zone']} bars)")
    print(f"Time overbought: {result['pct_overbought']:.0%}   oversold: {result['pct_oversold']:.0%}")
    print()
    return 0


def cmd_fisher(args: argparse.Namespace) -> int:
    """Report the Fisher Transform, whether it is at an extreme, and its latest trigger cross.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import fisher_transform

    if args.period < 2:
        print("Error: --period must be >= 2")
        return 1
    if args.extreme <= 0:
        print("Error: --extreme must be > 0")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col], args.period + 2)
    if df is None:
        return 1

    out = fisher_transform(df, high_col=args.high_col, low_col=args.low_col,
                           period=args.period).drop_nulls("fisher_trigger")
    fish, trig = out["fisher"].to_list(), out["fisher_trigger"].to_list()
    cross_dir, cross_ago, _ = _last_cross([f - t for f, t in zip(fish, trig)])
    f = fish[-1]
    state = "extreme_high" if f >= args.extreme else "extreme_low" if f <= -args.extreme else "normal"
    # trigger[-1] is fisher[-2]: a fresh turn that starts from an extreme is the reversal cue.
    if cross_ago == 0 and cross_dir == "down" and trig[-1] >= args.extreme:
        reversal = "bearish"
    elif cross_ago == 0 and cross_dir == "up" and trig[-1] <= -args.extreme:
        reversal = "bullish"
    else:
        reversal = None
    result = {
        "n_bars": df.height,
        "period": args.period,
        "fisher": f,
        "trigger": trig[-1],
        "state": state,
        "direction": "rising" if f > trig[-1] else "falling" if f < trig[-1] else "flat",
        "last_turn": cross_dir,
        "bars_since_turn": cross_ago,
        "reversal_signal": reversal,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    turn = f"{cross_dir.upper()} {cross_ago} bars ago" if cross_dir else "none"
    print("\n=== Fisher Transform ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   Extreme: +/-{args.extreme}")
    print(f"Fisher: {f:+.3f}   Trigger: {trig[-1]:+.3f}   ({result['direction']})   "
          f"State: {state.upper()}")
    print(f"Last turn: {turn}" + (f"   >> {reversal.upper()} REVERSAL" if reversal else ""))
    print()
    return 0


def cmd_ppo(args: argparse.Namespace) -> int:
    """Report the Percentage Price Oscillator, its signal and histogram, and latest crosses.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import ppo

    if not 1 <= args.fast < args.slow or args.signal < 1:
        print("Error: need 1 <= --fast < --slow and --signal >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.slow + 1)
    if df is None:
        return 1

    out = ppo(df, close_col=args.close_col, fast=args.fast, slow=args.slow, signal=args.signal)
    p, sig, hist = out["ppo"].to_list(), out["ppo_signal"].to_list(), out["ppo_hist"].to_list()
    zero_dir, zero_ago, _ = _last_cross(p)
    sig_dir, sig_ago, _ = _last_cross(hist)
    result = {
        "n_bars": df.height,
        "ppo": p[-1],
        "signal": sig[-1],
        "histogram": hist[-1],
        "momentum": "bullish" if p[-1] > 0 else "bearish" if p[-1] < 0 else "flat",
        "histogram_trend": "expanding" if abs(hist[-1]) > abs(hist[-2]) else "contracting",
        "last_zero_cross": zero_dir,
        "bars_since_zero_cross": zero_ago,
        "last_signal_cross": sig_dir,
        "bars_since_signal_cross": sig_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    def since(d, ago):
        return f"{d.upper()} {ago} bars ago" if d else "none"

    print("\n=== Percentage Price Oscillator ===\n")
    print(f"Bars: {df.height}   Fast/Slow/Signal: {args.fast}/{args.slow}/{args.signal}")
    print(f"PPO: {p[-1]:+.3f}%   Signal: {sig[-1]:+.3f}%   Histogram: {hist[-1]:+.3f} "
          f"({result['histogram_trend']})")
    print(f"Momentum: {result['momentum'].upper()}   Zero cross: {since(zero_dir, zero_ago)}   "
          f"Signal cross: {since(sig_dir, sig_ago)}")
    print()
    return 0


def cmd_cmo(args: argparse.Namespace) -> int:
    """Report the Chande Momentum Oscillator, its zone, streak and latest zero cross.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import chande_momentum

    if args.period < 1 or not 0 < args.level < 100:
        print("Error: need --period >= 1 and 0 < --level < 100")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + 2)
    if df is None:
        return 1

    vals = chande_momentum(df, close_col=args.close_col, period=args.period)["cmo"].drop_nulls().to_list()
    last = vals[-1]

    def zone_of(v: float) -> str:
        return "overbought" if v >= args.level else "oversold" if v <= -args.level else "neutral"

    zone = zone_of(last)
    cross_dir, cross_ago, _ = _last_cross(vals)
    result = {
        "n_bars": df.height,
        "cmo": last,
        "zone": zone,
        "bars_in_zone": _streak(vals, zone_of),
        "momentum": "bullish" if last > 0 else "bearish" if last < 0 else "flat",
        "last_zero_cross": cross_dir,
        "bars_since_zero_cross": cross_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Chande Momentum Oscillator ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   Levels: +/-{args.level:g}")
    print(f"CMO: {last:+.1f}   Zone: {zone.upper()} ({result['bars_in_zone']} bars)")
    cross = f"{cross_dir.upper()} {cross_ago} bars ago" if cross_dir else "none"
    print(f"Momentum: {result['momentum'].upper()}   Zero cross: {cross}")
    print()
    return 0


def cmd_ao(args: argparse.Namespace) -> int:
    """Report the Awesome Oscillator: value, bar-color streak, zero cross and saucer setup.

    A bullish saucer is AO above zero with two red bars followed by a green bar
    (dip then resume); bearish is the mirror below zero.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import awesome_oscillator

    if not 1 <= args.fast < args.slow:
        print("Error: need 1 <= --fast < --slow")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col], args.slow + 3)
    if df is None:
        return 1

    out = awesome_oscillator(df, high_col=args.high_col, low_col=args.low_col,
                             fast=args.fast, slow=args.slow)
    out = out.drop_nulls(["ao_delta"])
    ao, delta = out["ao"].to_list(), out["ao_delta"].to_list()

    def color_of(d: float) -> str:
        return "green" if d > 0 else "red" if d < 0 else "flat"

    color = color_of(delta[-1])
    # ponytail: classic 3-bar saucer only (red, red, green above zero); no swing-based variants
    d2, d1, d0 = delta[-3:]
    saucer = None
    if min(ao[-3:]) > 0 and d2 < 0 and d1 < 0 and d0 > 0:
        saucer = "bullish"
    elif max(ao[-3:]) < 0 and d2 > 0 and d1 > 0 and d0 < 0:
        saucer = "bearish"
    cross_dir, cross_ago, _ = _last_cross(ao)
    result = {
        "n_bars": df.height,
        "ao": ao[-1],
        "bar_color": color,
        "color_streak": _streak(delta, color_of),
        "momentum": "bullish" if ao[-1] > 0 else "bearish" if ao[-1] < 0 else "flat",
        "saucer": saucer,
        "last_zero_cross": cross_dir,
        "bars_since_zero_cross": cross_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Awesome Oscillator ===\n")
    print(f"Bars: {df.height}   Fast/Slow: {args.fast}/{args.slow}")
    print(f"AO: {ao[-1]:+.4f}   Bar: {color.upper()} x{result['color_streak']}   "
          f"Momentum: {result['momentum'].upper()}")
    cross = f"{cross_dir.upper()} {cross_ago} bars ago" if cross_dir else "none"
    print(f"Zero cross: {cross}   Saucer: {saucer.upper() if saucer else 'none'}")
    print()
    return 0


def cmd_hma(args: argparse.Namespace) -> int:
    """Report the Hull Moving Average trend: slope direction, flip age, price distance.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import hull_ma

    if args.period < 2:
        print("Error: need --period >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + int(args.period ** 0.5) + 1)
    if df is None:
        return 1

    out = hull_ma(df, close_col=args.close_col, period=args.period).drop_nulls(["hma_slope"])
    hma, slope = out["hma"].to_list(), out["hma_slope"].to_list()
    close = out[args.close_col][-1]
    flip_dir, flip_ago, n_flips = _last_cross(slope)
    result = {
        "n_bars": df.height,
        "hma": hma[-1],
        "slope": slope[-1],
        "trend": "up" if slope[-1] > 0 else "down" if slope[-1] < 0 else "flat",
        "close": close,
        "close_vs_hma_pct": (close - hma[-1]) / hma[-1] * 100 if hma[-1] else None,
        "last_turn": flip_dir,
        "bars_since_turn": flip_ago,
        "turns": n_flips,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Hull Moving Average ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   Turns: {n_flips}")
    dist = result["close_vs_hma_pct"]
    print(f"HMA: {hma[-1]:.4f}   Close: {close:.4f}   Distance: "
          + (f"{dist:+.2f}%" if dist is not None else "n/a"))
    turn = f"{flip_dir.upper()} {flip_ago} bars ago" if flip_dir else "none"
    print(f"Trend: {result['trend'].upper()}   Last turn: {turn}")
    print()
    return 0


def cmd_coppock(args: argparse.Namespace) -> int:
    """Report the Coppock Curve and its latest turns.

    A *buy* turn is the curve turning up while below zero; a *sell* turn is it
    turning down while above zero. Turns are sign changes of the bar-over-bar
    change, so a flat curve never turns.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import coppock_curve

    if min(args.long_roc, args.short_roc, args.wma) < 1:
        print("Error: --long-roc, --short-roc and --wma must be >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], max(args.long_roc, args.short_roc) + args.wma + 2)
    if df is None:
        return 1

    vals = coppock_curve(df, close_col=args.close_col, long_roc=args.long_roc,
                         short_roc=args.short_roc, wma_period=args.wma)["coppock"].drop_nulls().to_list()
    deltas = [b - a for a, b in zip(vals, vals[1:])]
    last_buy = last_sell = None
    prev = 0
    for i, d in enumerate(deltas):
        sgn = (d > 0) - (d < 0)
        if sgn and prev and sgn != prev:
            level = vals[i]  # curve value at the turning point
            if sgn > 0 and level < 0:
                last_buy = len(deltas) - 1 - i
            elif sgn < 0 and level > 0:
                last_sell = len(deltas) - 1 - i
        prev = sgn or prev
    result = {
        "n_bars": df.height,
        "coppock": vals[-1],
        "direction": "rising" if deltas[-1] > 0 else "falling" if deltas[-1] < 0 else "flat",
        "momentum": "bullish" if vals[-1] > 0 else "bearish" if vals[-1] < 0 else "flat",
        "bars_since_buy_turn": last_buy,
        "bars_since_sell_turn": last_sell,
        "signal": ("buy" if last_buy is not None and (last_sell is None or last_buy < last_sell)
                   else "sell" if last_sell is not None else None),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    def ago(n):
        return f"{n} bars ago" if n is not None else "none"

    print("\n=== Coppock Curve ===\n")
    print(f"Bars: {df.height}   ROC: {args.long_roc}/{args.short_roc}   WMA: {args.wma}")
    print(f"Coppock: {vals[-1]:+.3f}   {result['direction'].upper()}   Momentum: {result['momentum'].upper()}")
    print(f"Buy turn: {ago(last_buy)}   Sell turn: {ago(last_sell)}   "
          f"Active signal: {(result['signal'] or 'none').upper()}")
    print()
    return 0


def cmd_kst(args: argparse.Namespace) -> int:
    """Report the Know Sure Thing oscillator, its signal line and latest crosses.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import know_sure_thing

    if min(*args.roc, *args.sma, args.signal) < 1:
        print("Error: all --roc, --sma and --signal values must be >= 1")
        return 1
    warmup = max(r + s for r, s in zip(args.roc, args.sma)) + args.signal
    df = _load_clean_ohlc(args, [args.close_col], warmup + 1)
    if df is None:
        return 1

    out = know_sure_thing(df, close_col=args.close_col, roc_periods=tuple(args.roc),
                          sma_periods=tuple(args.sma), signal=args.signal).drop_nulls(["kst_signal"])
    kst, sig = out["kst"].to_list(), out["kst_signal"].to_list()
    gap = [a - b for a, b in zip(kst, sig)]
    zero_dir, zero_ago, _ = _last_cross(kst)
    sig_dir, sig_ago, _ = _last_cross(gap)
    result = {
        "n_bars": df.height,
        "kst": kst[-1],
        "signal": sig[-1],
        "momentum": "bullish" if kst[-1] > 0 else "bearish" if kst[-1] < 0 else "flat",
        "above_signal": gap[-1] > 0,
        "last_zero_cross": zero_dir,
        "bars_since_zero_cross": zero_ago,
        "last_signal_cross": sig_dir,
        "bars_since_signal_cross": sig_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    def since(d, ago):
        return f"{d.upper()} {ago} bars ago" if d else "none"

    print("\n=== Know Sure Thing ===\n")
    print(f"Bars: {df.height}   ROC: {args.roc}   SMA: {args.sma}   Signal: {args.signal}")
    print(f"KST: {kst[-1]:+.3f}   Signal: {sig[-1]:+.3f}   Momentum: {result['momentum'].upper()}")
    print(f"Zero cross: {since(zero_dir, zero_ago)}   Signal cross: {since(sig_dir, sig_ago)}")
    print()
    return 0


def cmd_massindex(args: argparse.Namespace) -> int:
    """Report the Mass Index and the most recent reversal bulge.

    A bulge *sets up* when the index closes above ``--setup`` and *triggers*
    on the first later close back below ``--trigger``. The Mass Index has no
    direction: a trigger warns the current trend may reverse.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import mass_index

    if args.ema < 1 or args.sum < 1 or args.trigger >= args.setup:
        print("Error: need --ema >= 1, --sum >= 1 and --trigger < --setup")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col], args.sum + 1)
    if df is None:
        return 1

    vals = mass_index(df, high_col=args.high_col, low_col=args.low_col,
                      ema_period=args.ema, sum_period=args.sum)["mass_index"].drop_nulls().to_list()
    armed, last_trigger, n_triggers = False, None, 0
    for i, v in enumerate(vals):
        if v > args.setup:
            armed = True
        elif armed and v < args.trigger:
            armed, last_trigger, n_triggers = False, i, n_triggers + 1
    state = "setup" if armed else "neutral"
    result = {
        "n_bars": df.height,
        "mass_index": vals[-1],
        "state": state,
        "bulge_triggers": n_triggers,
        "bars_since_trigger": len(vals) - 1 - last_trigger if last_trigger is not None else None,
        "max_recent": max(vals[-args.sum:]),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Mass Index ===\n")
    print(f"Bars: {df.height}   EMA/Sum: {args.ema}/{args.sum}   Setup/Trigger: {args.setup:g}/{args.trigger:g}")
    print(f"Mass Index: {vals[-1]:.2f}   Recent max: {result['max_recent']:.2f}   State: {state.upper()}")
    ago = result["bars_since_trigger"]
    print(f"Reversal bulges: {n_triggers}   Last trigger: " + (f"{ago} bars ago" if ago is not None else "none"))
    print()
    return 0


def cmd_tsi(args: argparse.Namespace) -> int:
    """Report the True Strength Index, its signal line, crosses and zone.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import true_strength_index

    if min(args.long, args.short, args.signal) < 1 or args.extreme <= 0:
        print("Error: need --long, --short, --signal >= 1 and --extreme > 0")
        return 1
    # ponytail: EMAs never fully warm up; require ~2x the slow spans so early bars don't dominate
    df = _load_clean_ohlc(args, [args.close_col], 2 * (args.long + args.short) + args.signal)
    if df is None:
        return 1

    out = true_strength_index(df, close_col=args.close_col, long=args.long,
                              short=args.short, signal=args.signal).drop_nulls(["tsi"])
    tsi, sig = out["tsi"].to_list(), out["tsi_signal"].to_list()
    gap = [a - b for a, b in zip(tsi, sig)]
    zero_dir, zero_ago, _ = _last_cross(tsi)
    sig_dir, sig_ago, _ = _last_cross(gap)
    zone = "overbought" if tsi[-1] > args.extreme else "oversold" if tsi[-1] < -args.extreme else "neutral"
    result = {
        "n_bars": df.height,
        "tsi": tsi[-1],
        "signal": sig[-1],
        "zone": zone,
        "momentum": "bullish" if tsi[-1] > 0 else "bearish" if tsi[-1] < 0 else "flat",
        "above_signal": gap[-1] > 0,
        "last_zero_cross": zero_dir,
        "bars_since_zero_cross": zero_ago,
        "last_signal_cross": sig_dir,
        "bars_since_signal_cross": sig_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    def since(d, ago):
        return f"{d.upper()} {ago} bars ago" if d else "none"

    print("\n=== True Strength Index ===\n")
    print(f"Bars: {df.height}   Long/Short/Signal: {args.long}/{args.short}/{args.signal}")
    print(f"TSI: {tsi[-1]:+.2f}   Signal: {sig[-1]:+.2f}   Zone: {zone.upper()}")
    print(f"Zero cross: {since(zero_dir, zero_ago)}   Signal cross: {since(sig_dir, sig_ago)}")
    print()
    return 0


def cmd_dpo(args: argparse.Namespace) -> int:
    """Report the Detrended Price Oscillator and the dominant cycle it implies.

    The cycle length is estimated as twice the median spacing between DPO
    zero crosses (each cross is a half-cycle).

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module
    import statistics

    from imst_quant.utils.technical_indicators import detrended_price_oscillator

    if args.period < 2:
        print("Error: --period must be >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + 2)
    if df is None:
        return 1

    vals = detrended_price_oscillator(df, close_col=args.close_col,
                                      period=args.period)["dpo"].drop_nulls().to_list()
    cross_idx, prev = [], 0
    for i, v in enumerate(vals):
        sgn = (v > 0) - (v < 0)
        if sgn:
            if prev and sgn != prev:
                cross_idx.append(i)
            prev = sgn
    spacing = [b - a for a, b in zip(cross_idx, cross_idx[1:])]
    cycle = 2 * statistics.median(spacing) if spacing else None
    last_close = df[args.close_col][-1]
    result = {
        "n_bars": df.height,
        "dpo": vals[-1],
        "dpo_pct": 100 * vals[-1] / last_close,
        "phase": "above_trend" if vals[-1] > 0 else "below_trend" if vals[-1] < 0 else "on_trend",
        "zero_crosses": len(cross_idx),
        "bars_since_cross": len(vals) - 1 - cross_idx[-1] if cross_idx else None,
        "est_cycle_bars": cycle,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Detrended Price Oscillator ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"DPO: {vals[-1]:+.4f} ({result['dpo_pct']:+.2f}% of price)   Phase: {result['phase'].upper()}")
    ago = result["bars_since_cross"]
    print(f"Zero crosses: {len(cross_idx)}   Last: " + (f"{ago} bars ago" if ago is not None else "none")
          + "   Est. cycle: " + (f"{cycle:g} bars" if cycle else "n/a"))
    print()
    return 0


def cmd_force(args: argparse.Namespace) -> int:
    """Report Elder's Force Index and any counter-trend pullback setup.

    A *buy setup* is a rising price trend (trend EMA up) while the short Force
    Index is negative (a volume-confirmed dip); a *sell setup* mirrors it.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.technical_indicators import force_index

    if min(args.short, args.long, args.trend) < 1 or args.short >= args.long:
        print("Error: need 1 <= --short < --long and --trend >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col, args.volume_col], 2 * max(args.long, args.trend))
    if df is None:
        return 1

    out = force_index(df, close_col=args.close_col, volume_col=args.volume_col,
                      short=args.short, long=args.long)
    out = out.with_columns(pl.col(args.close_col).ewm_mean(span=args.trend, adjust=False).alias("_t"))
    out = out.drop_nulls(["fi_long"])
    fs, fl, trend = out["fi_short"].to_list(), out["fi_long"].to_list(), out["_t"].to_list()
    trend_up = trend[-1] > trend[-2]
    setup = ("buy" if trend_up and fs[-1] < 0 else
             "sell" if not trend_up and fs[-1] > 0 else None)
    # scale-free strength: latest long FI vs mean |long FI|
    mean_abs = sum(abs(v) for v in fl) / len(fl)
    zero_dir, zero_ago, _ = _last_cross(fl)
    result = {
        "n_bars": df.height,
        "fi_short": fs[-1],
        "fi_long": fl[-1],
        "control": "bulls" if fl[-1] > 0 else "bears" if fl[-1] < 0 else "none",
        "relative_strength": fl[-1] / mean_abs if mean_abs else 0.0,
        "trend": "up" if trend_up else "down",
        "setup": setup,
        "last_zero_cross": zero_dir,
        "bars_since_zero_cross": zero_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Elder Force Index ===\n")
    print(f"Bars: {df.height}   Short/Long: {args.short}/{args.long}   Trend EMA: {args.trend}")
    print(f"FI short: {fs[-1]:+,.0f}   FI long: {fl[-1]:+,.0f} "
          f"({result['relative_strength']:+.2f}x avg)   Control: {result['control'].upper()}")
    print(f"Trend: {result['trend'].upper()}   Setup: {(setup or 'none').upper()}   Zero cross: "
          + (f"{zero_dir.upper()} {zero_ago} bars ago" if zero_dir else "none"))
    print()
    return 0


def cmd_emv(args: argparse.Namespace) -> int:
    """Report Ease of Movement, its zero crosses and the current effort regime.

    The regime compares ``|emv_sma|`` to its own history: below the 25th
    percentile is ``heavy`` (big volume, little movement - often before a
    turn), otherwise ``easy_up``/``easy_down`` by sign.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import numpy as np

    from imst_quant.utils.technical_indicators import ease_of_movement

    if args.period < 1:
        print("Error: --period must be >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col, args.volume_col], args.period + 2)
    if df is None:
        return 1

    vals = ease_of_movement(df, high_col=args.high_col, low_col=args.low_col,
                            volume_col=args.volume_col, period=args.period)["emv_sma"].drop_nulls().to_list()
    mags = np.abs(vals)
    pct = float((mags < mags[-1]).mean() * 100)
    regime = ("heavy" if pct < 25 or vals[-1] == 0 else
              "easy_up" if vals[-1] > 0 else "easy_down")
    zero_dir, zero_ago, n_cross = _last_cross(vals)
    result = {
        "n_bars": df.height,
        "emv_sma": vals[-1],
        "magnitude_percentile": pct,
        "regime": regime,
        "zero_crosses": n_cross,
        "last_zero_cross": zero_dir,
        "bars_since_zero_cross": zero_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Ease of Movement ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"EMV SMA: {vals[-1]:+.4g}   Magnitude pctile: {pct:.0f}   Regime: {regime.upper()}")
    print("Zero cross: " + (f"{zero_dir.upper()} {zero_ago} bars ago" if zero_dir else "none"))
    print()
    return 0


def cmd_stc(args: argparse.Namespace) -> int:
    """Report the Schaff Trend Cycle, its zone and the latest 25/75 crossings.

    A *buy* is STC crossing up through 25, a *sell* crossing down through 75.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import schaff_trend_cycle

    if not 1 <= args.fast < args.slow or args.cycle < 2:
        print("Error: need 1 <= --fast < --slow and --cycle >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.slow + 2 * args.cycle)
    if df is None:
        return 1

    vals = schaff_trend_cycle(df, close_col=args.close_col, fast=args.fast, slow=args.slow,
                              cycle=args.cycle)["stc"].drop_nulls().to_list()
    last_signal, last_i = None, None
    for i in range(1, len(vals)):
        if vals[i - 1] <= 25 < vals[i]:
            last_signal, last_i = "buy", i
        elif vals[i - 1] >= 75 > vals[i]:
            last_signal, last_i = "sell", i
    zone = "overbought" if vals[-1] > 75 else "oversold" if vals[-1] < 25 else "neutral"
    result = {
        "n_bars": df.height,
        "stc": vals[-1],
        "zone": zone,
        "rising": vals[-1] > vals[-2] if len(vals) > 1 else None,
        "last_signal": last_signal,
        "bars_since_signal": len(vals) - 1 - last_i if last_i is not None else None,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Schaff Trend Cycle ===\n")
    print(f"Bars: {df.height}   Fast/Slow/Cycle: {args.fast}/{args.slow}/{args.cycle}")
    print(f"STC: {vals[-1]:.1f}   Zone: {zone.upper()}   Rising: {result['rising']}")
    ago = result["bars_since_signal"]
    print("Last signal: " + (f"{last_signal.upper()} {ago} bars ago" if last_signal else "none"))
    print()
    return 0


def cmd_chaikinosc(args: argparse.Namespace) -> int:
    """Report the Chaikin Oscillator and any price vs A/D-line divergence.

    Divergence compares the sign of the price change and the A/D-line change
    over ``--lookback`` bars: price up / A/D down is *bearish* (rally on
    distribution), price down / A/D up is *bullish* (selloff on accumulation).

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import chaikin_oscillator

    if not 1 <= args.fast < args.slow or args.lookback < 1:
        print("Error: need 1 <= --fast < --slow and --lookback >= 1")
        return 1
    cols = [args.high_col, args.low_col, args.close_col, args.volume_col]
    df = _load_clean_ohlc(args, cols, max(2 * args.slow, args.lookback + 1))
    if df is None:
        return 1

    out = chaikin_oscillator(df, high_col=args.high_col, low_col=args.low_col,
                             close_col=args.close_col, volume_col=args.volume_col,
                             fast=args.fast, slow=args.slow)
    osc, adl, close = out["chaikin_osc"].to_list(), out["adl"].to_list(), out[args.close_col].to_list()
    k = args.lookback
    d_px, d_adl = close[-1] - close[-1 - k], adl[-1] - adl[-1 - k]
    divergence = ("bearish" if d_px > 0 and d_adl < 0 else
                  "bullish" if d_px < 0 and d_adl > 0 else None)
    zero_dir, zero_ago, _ = _last_cross(osc[args.slow:])
    result = {
        "n_bars": df.height,
        "chaikin_osc": osc[-1],
        "flow": "accumulation" if osc[-1] > 0 else "distribution" if osc[-1] < 0 else "flat",
        "rising": osc[-1] > osc[-2],
        "divergence": divergence,
        "last_zero_cross": zero_dir,
        "bars_since_zero_cross": zero_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Chaikin Oscillator ===\n")
    print(f"Bars: {df.height}   Fast/Slow: {args.fast}/{args.slow}   Divergence lookback: {k}")
    print(f"Oscillator: {osc[-1]:+,.0f}   Flow: {result['flow'].upper()}   Rising: {result['rising']}")
    print(f"Divergence: {(divergence or 'none').upper()}   Zero cross: "
          + (f"{zero_dir.upper()} {zero_ago} bars ago" if zero_dir else "none"))
    print()
    return 0


def cmd_klinger(args: argparse.Namespace) -> int:
    """Report the Klinger Volume Oscillator, its signal line and latest cross.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import klinger_oscillator

    if not 1 <= args.fast < args.slow or args.signal < 1:
        print("Error: need 1 <= --fast < --slow and --signal >= 1")
        return 1
    cols = [args.high_col, args.low_col, args.close_col, args.volume_col]
    df = _load_clean_ohlc(args, cols, args.slow + args.signal)
    if df is None:
        return 1

    out = klinger_oscillator(df, high_col=args.high_col, low_col=args.low_col,
                             close_col=args.close_col, volume_col=args.volume_col,
                             fast=args.fast, slow=args.slow, signal=args.signal)
    kvo, sig = out["kvo"].to_list(), out["kvo_signal"].to_list()
    cross_dir, cross_ago, _ = _last_cross([k - s for k, s in zip(kvo[args.slow:], sig[args.slow:])])
    result = {
        "n_bars": df.height,
        "kvo": kvo[-1],
        "signal": sig[-1],
        "flow": "inflow" if kvo[-1] > 0 else "outflow" if kvo[-1] < 0 else "flat",
        "above_signal": kvo[-1] > sig[-1],
        "last_cross": cross_dir,
        "bars_since_cross": cross_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Klinger Volume Oscillator ===\n")
    print(f"Bars: {df.height}   Fast/Slow/Signal: {args.fast}/{args.slow}/{args.signal}")
    print(f"KVO: {kvo[-1]:+,.0f}   Signal: {sig[-1]:+,.0f}   Flow: {result['flow'].upper()}")
    print("Last KVO/signal cross: "
          + (f"{cross_dir.upper()} {cross_ago} bars ago" if cross_dir else "none"))
    print()
    return 0


def cmd_rvgi(args: argparse.Namespace) -> int:
    """Report the Relative Vigor Index, its signal line and latest cross.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import relative_vigor_index

    if args.period < 1:
        print("Error: need --period >= 1")
        return 1
    cols = [args.open_col, args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, args.period + 8)
    if df is None:
        return 1

    out = relative_vigor_index(df, open_col=args.open_col, high_col=args.high_col,
                               low_col=args.low_col, close_col=args.close_col, period=args.period)
    out = out.drop_nulls(["rvgi", "rvgi_signal"])
    rv, sig = out["rvgi"].to_list(), out["rvgi_signal"].to_list()
    cross_dir, cross_ago, _ = _last_cross([r - s for r, s in zip(rv, sig)])
    zone = "bullish" if rv[-1] > 0 else "bearish" if rv[-1] < 0 else "neutral"
    result = {
        "n_bars": df.height,
        "rvgi": rv[-1],
        "signal": sig[-1],
        "zone": zone,
        "above_signal": rv[-1] > sig[-1],
        "last_cross": cross_dir,
        "bars_since_cross": cross_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Relative Vigor Index ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"RVGI: {rv[-1]:+.3f}   Signal: {sig[-1]:+.3f}   Zone: {zone.upper()}")
    print("Last RVGI/signal cross: "
          + (f"{cross_dir.upper()} {cross_ago} bars ago" if cross_dir else "none"))
    print()
    return 0


def cmd_pvt(args: argparse.Namespace) -> int:
    """Report the Price Volume Trend slope and any price vs PVT divergence.

    Divergence compares the sign of the price change and the PVT change over
    ``--lookback`` bars: price up / PVT down is *bearish* (rally on selling
    volume), price down / PVT up is *bullish* (selloff on buying volume).

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import price_volume_trend

    if args.lookback < 1:
        print("Error: need --lookback >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col, args.volume_col], args.lookback + 1)
    if df is None:
        return 1

    out = price_volume_trend(df, close_col=args.close_col, volume_col=args.volume_col)
    pvt, close = out["pvt"].to_list(), out[args.close_col].to_list()
    k = args.lookback
    d_px, d_pvt = close[-1] - close[-1 - k], pvt[-1] - pvt[-1 - k]
    divergence = ("bearish" if d_px > 0 and d_pvt < 0 else
                  "bullish" if d_px < 0 and d_pvt > 0 else None)
    result = {
        "n_bars": df.height,
        "pvt": pvt[-1],
        "slope_per_bar": d_pvt / k,
        "trend": "accumulation" if d_pvt > 0 else "distribution" if d_pvt < 0 else "flat",
        "divergence": divergence,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Price Volume Trend ===\n")
    print(f"Bars: {df.height}   Lookback: {k}")
    print(f"PVT: {pvt[-1]:+,.0f}   Slope/bar: {result['slope_per_bar']:+,.0f}   "
          f"Trend: {result['trend'].upper()}")
    print(f"Divergence: {(divergence or 'none').upper()}")
    print()
    return 0


def cmd_nvi(args: argparse.Namespace) -> int:
    """Report the Negative and Positive Volume Index against their EMAs.

    NVI above its EMA reads *smart money bullish* (price rising on quiet days);
    PVI above its EMA reads *crowd bullish* (price rising on busy days).

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import volume_indices

    if args.signal < 1:
        print("Error: need --signal >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col, args.volume_col], max(args.signal, 2))
    if df is None:
        return 1

    out = volume_indices(df, close_col=args.close_col, volume_col=args.volume_col, signal=args.signal)

    def side(name: str) -> str:
        gap = out[name][-1] - out[f"{name}_signal"][-1]
        return "bullish" if gap > 0 else "bearish" if gap < 0 else "neutral"

    result = {
        "n_bars": df.height,
        "nvi": out["nvi"][-1],
        "nvi_signal": out["nvi_signal"][-1],
        "smart_money": side("nvi"),
        "pvi": out["pvi"][-1],
        "pvi_signal": out["pvi_signal"][-1],
        "crowd": side("pvi"),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Negative/Positive Volume Index ===\n")
    print(f"Bars: {df.height}   Signal EMA: {args.signal}")
    print(f"NVI: {result['nvi']:,.1f} (EMA {result['nvi_signal']:,.1f})   "
          f"Smart money: {result['smart_money'].upper()}")
    print(f"PVI: {result['pvi']:,.1f} (EMA {result['pvi_signal']:,.1f})   "
          f"Crowd: {result['crowd'].upper()}")
    print()
    return 0


def cmd_qstick(args: argparse.Namespace) -> int:
    """Report Qstick, how long its sign has held and the latest zero cross.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import qstick

    if args.period < 1:
        print("Error: need --period >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.open_col, args.close_col], args.period + 2)
    if df is None:
        return 1

    vals = qstick(df, open_col=args.open_col, close_col=args.close_col,
                  period=args.period)["qstick"].drop_nulls().to_list()
    streak = 1
    while streak < len(vals) and (vals[-1 - streak] > 0) == (vals[-1] > 0):
        streak += 1
    zero_dir, zero_ago, _ = _last_cross(vals)
    result = {
        "n_bars": df.height,
        "qstick": vals[-1],
        "pressure": "buying" if vals[-1] > 0 else "selling" if vals[-1] < 0 else "flat",
        "sign_streak": streak,
        "last_zero_cross": zero_dir,
        "bars_since_zero_cross": zero_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Qstick ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"Qstick: {vals[-1]:+.4f}   Pressure: {result['pressure'].upper()}   "
          f"Same side for {streak} bars")
    print("Zero cross: " + (f"{zero_dir.upper()} {zero_ago} bars ago" if zero_dir else "none"))
    print()
    return 0


def cmd_bop(args: argparse.Namespace) -> int:
    """Report the Balance of Power, who controls the bars and for how long.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import balance_of_power

    if args.period < 1:
        print("Error: need --period >= 1")
        return 1
    cols = [args.open_col, args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, args.period + 2)
    if df is None:
        return 1

    vals = balance_of_power(df, open_col=args.open_col, high_col=args.high_col,
                            low_col=args.low_col, close_col=args.close_col,
                            period=args.period)["bop"].drop_nulls().to_list()
    streak = 1
    while streak < len(vals) and (vals[-1 - streak] > 0) == (vals[-1] > 0):
        streak += 1
    result = {
        "n_bars": df.height,
        "bop": vals[-1],
        "control": "bulls" if vals[-1] > 0 else "bears" if vals[-1] < 0 else "balanced",
        "control_streak": streak,
        "rising": vals[-1] > vals[-2] if len(vals) > 1 else None,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Balance of Power ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"BOP: {vals[-1]:+.3f}   Control: {result['control'].upper()} for {streak} bars   "
          f"Rising: {result['rising']}")
    print()
    return 0


def cmd_vhf(args: argparse.Namespace) -> int:
    """Report the Vertical Horizontal Filter regime, its percentile and direction.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import vertical_horizontal_filter

    if args.period < 2:
        print("Error: need --period >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + 2)
    if df is None:
        return 1

    vals = vertical_horizontal_filter(df, close_col=args.close_col,
                                      period=args.period)["vhf"].drop_nulls().to_list()
    now = vals[-1]
    trending = now >= args.trend_level
    streak = 1
    while streak < len(vals) and (vals[-1 - streak] >= args.trend_level) == trending:
        streak += 1
    closes = df[args.close_col]
    net = closes[-1] - closes[-1 - args.period]
    result = {
        "n_bars": df.height,
        "vhf": now,
        "regime": "trending" if trending else "congested",
        "regime_streak": streak,
        "percentile": sum(v <= now for v in vals) / len(vals),
        "rising": vals[-1] > vals[-2] if len(vals) > 1 else None,
        "direction": "up" if net > 0 else "down" if net < 0 else "flat",
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Vertical Horizontal Filter ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   Trend level: {args.trend_level:.2f}")
    print(f"VHF: {now:.3f} ({result['percentile']:.0%} pct)   Rising: {result['rising']}")
    print(f"Regime: {result['regime'].upper()} for {streak} bars   "
          f"Net move: {result['direction'].upper()}")
    print()
    return 0


def cmd_rwi(args: argparse.Namespace) -> int:
    """Report the Random Walk Index, which side beats a random walk, and crosses.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import random_walk_index

    if args.period < 2:
        print("Error: need --period >= 2")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, args.period + 2)
    if df is None:
        return 1

    out = random_walk_index(df, high_col=args.high_col, low_col=args.low_col,
                            close_col=args.close_col, period=args.period).drop_nulls(
                                ["rwi_high", "rwi_low"])
    hi, lo = out["rwi_high"].to_list(), out["rwi_low"].to_list()
    gaps = [a - b for a, b in zip(hi, lo)]
    cross_dir, cross_ago, _ = _last_cross(gaps)
    if hi[-1] > 1 and hi[-1] > lo[-1]:
        trend = "uptrend"
    elif lo[-1] > 1 and lo[-1] > hi[-1]:
        trend = "downtrend"
    else:
        trend = "random walk"
    result = {
        "n_bars": df.height,
        "rwi_high": hi[-1],
        "rwi_low": lo[-1],
        "trend": trend,
        "last_cross": cross_dir,
        "bars_since_cross": cross_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Random Walk Index ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"RWI high: {hi[-1]:.3f}   RWI low: {lo[-1]:.3f}   Trend: {trend.upper()}")
    print("High/low cross: " + (f"{cross_dir.upper()} {cross_ago} bars ago" if cross_dir else "none"))
    print()
    return 0


def cmd_smi(args: argparse.Namespace) -> int:
    """Report the Stochastic Momentum Index zone and its latest signal-line cross.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import stochastic_momentum_index

    spans = (args.period, args.smooth1, args.smooth2, args.signal)
    if min(spans) < 1 or args.level <= 0:
        print("Error: need --period/--smooth1/--smooth2/--signal >= 1 and --level > 0")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, args.period + 2)
    if df is None:
        return 1

    out = stochastic_momentum_index(
        df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col,
        period=args.period, smooth1=args.smooth1, smooth2=args.smooth2, signal=args.signal,
    ).drop_nulls(["smi", "smi_signal"])
    smi, sig = out["smi"].to_list(), out["smi_signal"].to_list()
    cross_dir, cross_ago, _ = _last_cross([a - b for a, b in zip(smi, sig)])
    zone = ("overbought" if smi[-1] >= args.level
            else "oversold" if smi[-1] <= -args.level else "neutral")
    # a cross on the extreme side of the zero line is the classic SMI entry
    setup = None
    if cross_ago == 0:
        if cross_dir == "up" and smi[-1] < 0:
            setup = "buy"
        elif cross_dir == "down" and smi[-1] > 0:
            setup = "sell"
    result = {
        "n_bars": df.height,
        "smi": smi[-1],
        "smi_signal": sig[-1],
        "zone": zone,
        "last_signal_cross": cross_dir,
        "bars_since_signal_cross": cross_ago,
        "setup": setup,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Stochastic Momentum Index ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   Smooth: {args.smooth1}/{args.smooth2}   "
          f"Signal: {args.signal}")
    print(f"SMI: {smi[-1]:+.2f}   Signal: {sig[-1]:+.2f}   Zone: {zone.upper()} (+/-{args.level:g})")
    print("Signal cross: " + (f"{cross_dir.upper()} {cross_ago} bars ago" if cross_dir else "none")
          + (f"   Setup: {setup.upper()}" if setup else ""))
    print()
    return 0


def cmd_mcginley(args: argparse.Namespace) -> int:
    """Report price vs the McGinley Dynamic, its slope and the latest cross.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import mcginley_dynamic

    if args.period < 1:
        print("Error: need --period >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + 2)
    if df is None:
        return 1

    md = mcginley_dynamic(df, close_col=args.close_col, period=args.period)["mcginley"].to_list()
    closes = df[args.close_col].to_list()
    # skip the warmup where md still sits near the seed close
    gaps = [c - m for c, m in zip(closes[args.period:], md[args.period:])]
    cross_dir, cross_ago, _ = _last_cross(gaps)
    result = {
        "n_bars": df.height,
        "close": closes[-1],
        "mcginley": md[-1],
        "distance_pct": closes[-1] / md[-1] - 1,
        "price_side": "above" if gaps[-1] > 0 else "below" if gaps[-1] < 0 else "on",
        "slope": "up" if md[-1] > md[-2] else "down" if md[-1] < md[-2] else "flat",
        "last_cross": cross_dir,
        "bars_since_cross": cross_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== McGinley Dynamic ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"Close: {closes[-1]:,.4f}   McGinley: {md[-1]:,.4f}   "
          f"Distance: {result['distance_pct']:+.2%}")
    print(f"Price {result['price_side'].upper()} the line   Slope: {result['slope'].upper()}")
    print("Cross: " + (f"{cross_dir.upper()} {cross_ago} bars ago" if cross_dir else "none"))
    print()
    return 0


def cmd_kroll(args: argparse.Namespace) -> int:
    """Report the Chande Kroll Stop bias, the active stop and how far price is from it.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import chande_kroll_stop

    if args.period < 1 or args.stop_period < 1 or args.multiplier < 0:
        print("Error: need --period, --stop-period >= 1 and --multiplier >= 0")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, args.period + args.stop_period + 1)
    if df is None:
        return 1

    out = chande_kroll_stop(
        df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col,
        period=args.period, multiplier=args.multiplier, stop_period=args.stop_period,
    ).drop_nulls(["ck_stop_long", "ck_stop_short"])
    close, long_stop, short_stop = (out[c].to_list() for c in
                                    (args.close_col, "ck_stop_long", "ck_stop_short"))

    def bias_at(i: int) -> str:
        if close[i] > max(long_stop[i], short_stop[i]):
            return "bullish"
        if close[i] < min(long_stop[i], short_stop[i]):
            return "bearish"
        return "undecided"

    bias = bias_at(-1)
    streak = 1
    while streak < len(close) and bias_at(-1 - streak) == bias:
        streak += 1
    # longs trail under the higher line, shorts above the lower line
    stop = max(long_stop[-1], short_stop[-1]) if bias == "bullish" else (
        min(long_stop[-1], short_stop[-1]) if bias == "bearish" else None)
    result = {
        "n_bars": df.height,
        "close": close[-1],
        "stop_long": long_stop[-1],
        "stop_short": short_stop[-1],
        "bias": bias,
        "bias_streak": streak,
        "active_stop": stop,
        "stop_distance_pct": abs(close[-1] / stop - 1) if stop else None,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Chande Kroll Stop ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   x{args.multiplier:g} ATR   "
          f"Stop period: {args.stop_period}")
    print(f"Close: {close[-1]:,.4f}   Stop long: {long_stop[-1]:,.4f}   "
          f"Stop short: {short_stop[-1]:,.4f}")
    print(f"Bias: {bias.upper()} for {streak} bars"
          + (f"   Active stop {stop:,.4f} ({result['stop_distance_pct']:.2%} away)" if stop else ""))
    print()
    return 0


def cmd_impulse(args: argparse.Namespace) -> int:
    """Report the Elder Impulse colour, how long it has held and the allowed side.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import elder_impulse

    if args.ema < 1 or args.signal < 1 or not 1 <= args.fast < args.slow:
        print("Error: need --ema, --signal >= 1 and 1 <= --fast < --slow")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.slow + args.signal)
    if df is None:
        return 1

    vals = elder_impulse(df, close_col=args.close_col, ema_period=args.ema, fast=args.fast,
                         slow=args.slow, signal=args.signal)["impulse"].drop_nulls().to_list()
    streak = 1
    while streak < len(vals) and vals[-1 - streak] == vals[-1]:
        streak += 1
    recent = vals[-20:]
    colour = {1: "green", -1: "red", 0: "blue"}[vals[-1]]
    result = {
        "n_bars": df.height,
        "impulse": vals[-1],
        "colour": colour,
        "streak": streak,
        "allowed": {1: "long only", -1: "short only", 0: "either"}[vals[-1]],
        "green_share_20": recent.count(1) / len(recent),
        "red_share_20": recent.count(-1) / len(recent),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Elder Impulse System ===\n")
    print(f"Bars: {df.height}   EMA: {args.ema}   MACD: {args.fast}/{args.slow}/{args.signal}")
    print(f"Colour: {colour.upper()} for {streak} bars   Allowed: {result['allowed'].upper()}")
    print(f"Last {len(recent)} bars: {result['green_share_20']:.0%} green, "
          f"{result['red_share_20']:.0%} red")
    print()
    return 0


def cmd_pgo(args: argparse.Namespace) -> int:
    """Report the Pretty Good Oscillator and Johnson's +/-threshold position state.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import pretty_good_oscillator

    if args.period < 1 or args.threshold <= 0:
        print("Error: need --period >= 1 and --threshold > 0")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, args.period + 1)
    if df is None:
        return 1

    vals = pretty_good_oscillator(df, high_col=args.high_col, low_col=args.low_col,
                                  close_col=args.close_col, period=args.period)["pgo"].drop_nulls().to_list()
    if not vals:
        print("Error: true range is zero throughout")
        return 1
    # replay Johnson's rule: enter beyond +/-threshold, exit when PGO crosses back through zero
    pos, entered = "flat", None
    for i, v in enumerate(vals):
        if pos == "flat" and abs(v) >= args.threshold:
            pos, entered = ("long" if v > 0 else "short"), i
        elif (pos == "long" and v <= 0) or (pos == "short" and v >= 0):
            pos, entered = "flat", None
    result = {
        "n_bars": df.height,
        "pgo": vals[-1],
        "threshold": args.threshold,
        "position": pos,
        "position_bars": len(vals) - 1 - entered if entered is not None else None,
        "extreme": abs(vals[-1]) >= args.threshold,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Pretty Good Oscillator ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"PGO: {vals[-1]:+.2f} ATRs from the SMA   Threshold: +/-{args.threshold:g}")
    held = f" for {result['position_bars']} bars" if entered is not None else ""
    print(f"Position: {pos.upper()}{held}")
    print()
    return 0


def cmd_gapo(args: argparse.Namespace) -> int:
    """Report the Gopalakrishnan Range Index against its own history.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import gopalakrishnan_range_index

    if args.period < 2:
        print("Error: need --period >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col], args.period + 1)
    if df is None:
        return 1

    vals = gopalakrishnan_range_index(df, high_col=args.high_col, low_col=args.low_col,
                                      period=args.period)["gapo"].drop_nulls().to_list()
    if not vals:
        print("Error: high-low range is zero throughout")
        return 1
    now = vals[-1]
    pct = sum(v <= now for v in vals) / len(vals)
    result = {
        "n_bars": df.height,
        "gapo": now,
        "mean": sum(vals) / len(vals),
        "percentile": pct,
        "regime": "erratic" if pct >= 0.8 else "quiet" if pct <= 0.2 else "normal",
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Gopalakrishnan Range Index ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"GAPO: {now:.3f}   Mean: {result['mean']:.3f}   Percentile: {pct:.0%}   "
          f"Regime: {result['regime'].upper()}")
    print()
    return 0


def _bars_since_sign_change(diff: list):
    """Bars since ``diff`` last changed sign (zeros skipped), or None if it never did."""
    signs = [(i, d > 0) for i, d in enumerate(diff) if d != 0]
    for k in range(len(signs) - 1, 0, -1):
        if signs[k][1] != signs[k - 1][1]:
            return len(diff) - 1 - signs[k][0]
    return None


def cmd_zlema(args: argparse.Namespace) -> int:
    """Report the Zero-Lag EMA, which side price is on and how long it has been there.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import zero_lag_ema

    if args.period < 2:
        print("Error: need --period >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + 1)
    if df is None:
        return 1

    out = zero_lag_ema(df, close_col=args.close_col, period=args.period).drop_nulls("zlema")
    close, z = out[args.close_col].to_list(), out["zlema"].to_list()
    diff = [c - v for c, v in zip(close, z)]
    result = {
        "n_bars": df.height,
        "close": close[-1],
        "zlema": z[-1],
        "side": "above" if diff[-1] > 0 else "below" if diff[-1] < 0 else "at",
        "distance_pct": 100 * diff[-1] / z[-1] if z[-1] else None,
        "slope": "rising" if z[-1] > z[-2] else "falling" if z[-1] < z[-2] else "flat",
        "bars_since_cross": _bars_since_sign_change(diff),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Zero-Lag EMA ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    dist = f"{result['distance_pct']:+.2f}%" if result["distance_pct"] is not None else "n/a"
    print(f"Close: {close[-1]:.4f}   ZLEMA: {z[-1]:.4f} ({result['slope']})   Distance: {dist}")
    since = result["bars_since_cross"]
    print(f"Price {result['side'].upper()} ZLEMA" + (f" for {since} bars" if since is not None else " (no cross yet)"))
    print()
    return 0


def cmd_tema(args: argparse.Namespace) -> int:
    """Report TEMA/DEMA against the plain EMA of the same span.

    TEMA has no lag on a steady trend while the EMA trails it, so TEMA above
    the EMA marks upward momentum and a cross marks a momentum turn.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import triple_ema

    if args.period < 2:
        print("Error: need --period >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + 1)
    if df is None:
        return 1

    out = triple_ema(df, close_col=args.close_col, period=args.period)
    # ponytail: skip one span of EMA warm-up before reading crosses
    tema, ema = out["tema"].to_list()[args.period:], out["ema"].to_list()[args.period:]
    diff = [t - e for t, e in zip(tema, ema)]
    result = {
        "n_bars": df.height,
        "close": out[args.close_col][-1],
        "tema": tema[-1],
        "dema": out["dema"][-1],
        "ema": ema[-1],
        "lead_pct": 100 * diff[-1] / ema[-1] if ema[-1] else None,
        "trend": "bullish" if diff[-1] > 0 else "bearish" if diff[-1] < 0 else "neutral",
        "bars_since_cross": _bars_since_sign_change(diff),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== TEMA Momentum ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"Close: {result['close']:.4f}   TEMA: {tema[-1]:.4f}   DEMA: {result['dema']:.4f}   EMA: {ema[-1]:.4f}")
    since = result["bars_since_cross"]
    print(f"Trend: {result['trend'].upper()}" + (f" for {since} bars" if since is not None else " (no cross yet)"))
    print()
    return 0


def cmd_wad(args: argparse.Namespace) -> int:
    """Report Williams A/D over a window and any divergence with price.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import williams_ad

    if args.window < 2:
        print("Error: need --window >= 2")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, args.window + 1)
    if df is None:
        return 1

    out = williams_ad(df, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col)
    close = out[args.close_col].to_list()[-args.window:]
    wad = out["wad"].to_list()[-args.window:]
    # ponytail: divergence = price at a window extreme the accumulation line does not confirm
    divergence = None
    if close[-1] >= max(close) and wad[-1] < max(wad):
        divergence = "bearish"
    elif close[-1] <= min(close) and wad[-1] > min(wad):
        divergence = "bullish"
    change = wad[-1] - wad[0]
    result = {
        "n_bars": df.height,
        "wad": wad[-1],
        "wad_change": change,
        "price_change_pct": 100 * (close[-1] / close[0] - 1),
        "flow": "accumulation" if change > 0 else "distribution" if change < 0 else "flat",
        "divergence": divergence,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Williams Accumulation/Distribution ===\n")
    print(f"Bars: {df.height}   Window: {args.window}")
    print(f"WAD: {wad[-1]:.4f}   Window change: {change:+.4f}   Price: {result['price_change_pct']:+.2f}%")
    print(f"Flow: {result['flow'].upper()}   Divergence: {(divergence or 'none').upper()}")
    print()
    return 0


def cmd_safezone(args: argparse.Namespace) -> int:
    """Report Elder SafeZone long/short stops for the next bar and last-bar breaches.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.technical_indicators import elder_safezone

    if args.lookback < 1 or args.hold < 1 or args.mult <= 0:
        print("Error: need --lookback >= 1, --hold >= 1 and --mult > 0")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, args.lookback + args.hold + 2)
    if df is None:
        return 1

    # one extra empty row so the shifted stop for the *next* bar is computed too
    nxt = pl.concat([df, pl.DataFrame({c: [None] for c in cols}, schema={c: pl.Float64 for c in cols})])
    out = elder_safezone(nxt, high_col=args.high_col, low_col=args.low_col,
                         lookback=args.lookback, mult=args.mult, hold=args.hold)
    long_next, short_next = out["safezone_long"][-1], out["safezone_short"][-1]
    long_last, short_last = out["safezone_long"][-2], out["safezone_short"][-2]
    close, high, low = df[args.close_col][-1], df[args.high_col][-1], df[args.low_col][-1]
    result = {
        "n_bars": df.height,
        "close": close,
        "long_stop": long_next,
        "short_stop": short_next,
        "long_distance_pct": 100 * (close / long_next - 1) if long_next else None,
        "short_distance_pct": 100 * (short_next / close - 1) if short_next else None,
        "long_stopped": long_last is not None and low < long_last,
        "short_stopped": short_last is not None and high > short_last,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    def fmt(v):
        return f"{v:.4f}" if v is not None else "n/a"

    print("\n=== Elder SafeZone Stops ===\n")
    print(f"Bars: {df.height}   Lookback: {args.lookback}   Mult: {args.mult:g}   Hold: {args.hold}")
    print(f"Close: {close:.4f}   Long stop: {fmt(long_next)}   Short stop: {fmt(short_next)}")
    hits = [s for s, f in (("LONG", result["long_stopped"]), ("SHORT", result["short_stopped"])) if f]
    print(f"Stopped out on last bar: {', '.join(hits) or 'none'}")
    print()
    return 0


def cmd_vidya(args: argparse.Namespace) -> int:
    """Report Chande's VIDYA, the current CMO-based speed and price side.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import chande_momentum, vidya

    if args.period < 1 or args.cmo_period < 1:
        print("Error: need --period >= 1 and --cmo-period >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.cmo_period + 2)
    if df is None:
        return 1

    out = vidya(df, close_col=args.close_col, period=args.period, cmo_period=args.cmo_period)
    cmo = chande_momentum(df, close_col=args.close_col, period=args.cmo_period)["cmo"][-1]
    out = out.drop_nulls("vidya")
    close, v = out[args.close_col].to_list(), out["vidya"].to_list()
    diff = [c - x for c, x in zip(close, v)]
    result = {
        "n_bars": df.height,
        "close": close[-1],
        "vidya": v[-1],
        "cmo": cmo,
        "speed": abs(cmo) / 100 * 2 / (args.period + 1),
        "side": "above" if diff[-1] > 0 else "below" if diff[-1] < 0 else "at",
        "slope": "rising" if v[-1] > v[-2] else "falling" if v[-1] < v[-2] else "flat",
        "regime": "trending" if abs(cmo) >= 50 else "choppy" if abs(cmo) < 20 else "mixed",
        "bars_since_cross": _bars_since_sign_change(diff),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== VIDYA ===\n")
    print(f"Bars: {df.height}   Period: {args.period}   CMO period: {args.cmo_period}")
    print(f"Close: {close[-1]:.4f}   VIDYA: {v[-1]:.4f} ({result['slope']})   "
          f"CMO: {cmo:+.1f} ({result['regime']})")
    since = result["bars_since_cross"]
    print(f"Price {result['side'].upper()} VIDYA" + (f" for {since} bars" if since is not None else " (no cross yet)"))
    print()
    return 0


def cmd_ift_rsi(args: argparse.Namespace) -> int:
    """Report the Inverse Fisher RSI, its zone and the latest Ehlers signal.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import inverse_fisher_rsi

    if args.period < 1 or args.smooth < 1:
        print("Error: need --period >= 1 and --smooth >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + args.smooth + 1)
    if df is None:
        return 1

    vals = inverse_fisher_rsi(df, close_col=args.close_col, period=args.period,
                              smooth=args.smooth)["ift_rsi"].drop_nulls().to_list()
    if len(vals) < 2:
        print("Error: not enough bars after RSI/WMA warm-up")
        return 1
    signal, signal_bars = None, None
    for i in range(1, len(vals)):
        if vals[i - 1] < -0.5 <= vals[i]:
            signal, signal_bars = "buy", len(vals) - 1 - i
        elif vals[i - 1] > 0.5 >= vals[i]:
            signal, signal_bars = "sell", len(vals) - 1 - i
    now = vals[-1]
    result = {
        "n_bars": df.height,
        "ift_rsi": now,
        "zone": "overbought" if now > 0.5 else "oversold" if now < -0.5 else "neutral",
        "last_signal": signal,
        "signal_bars_ago": signal_bars,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Inverse Fisher RSI ===\n")
    print(f"Bars: {df.height}   RSI period: {args.period}   Smooth: {args.smooth}")
    print(f"IFT-RSI: {now:+.3f}   Zone: {result['zone'].upper()}")
    if signal:
        print(f"Last signal: {signal.upper()} {signal_bars} bars ago")
    else:
        print("Last signal: none")
    print()
    return 0


def _last_level_cross(vals: list, low: float, high: float):
    """Latest ("buy", bars_ago) up-cross of ``low`` or ("sell", bars_ago) down-cross of ``high``."""
    signal, bars = None, None
    for i in range(1, len(vals)):
        if vals[i - 1] < low <= vals[i]:
            signal, bars = "buy", len(vals) - 1 - i
        elif vals[i - 1] > high >= vals[i]:
            signal, bars = "sell", len(vals) - 1 - i
    return signal, bars


def cmd_demarker(args: argparse.Namespace) -> int:
    """Report the DeMarker oscillator, its zone and the latest zone-exit signal.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import demarker

    if args.period < 1:
        print("Error: need --period >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col], args.period + 2)
    if df is None:
        return 1

    vals = demarker(df, high_col=args.high_col, low_col=args.low_col,
                    period=args.period)["demarker"].drop_nulls().to_list()
    signal, signal_bars = _last_level_cross(vals, 0.3, 0.7)
    now = vals[-1]
    result = {
        "n_bars": df.height,
        "demarker": now,
        "zone": "overbought" if now > 0.7 else "oversold" if now < 0.3 else "neutral",
        "last_signal": signal,
        "signal_bars_ago": signal_bars,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== DeMarker ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"DeMarker: {now:.3f}   Zone: {result['zone'].upper()}")
    print(f"Last signal: {signal.upper()} {signal_bars} bars ago" if signal else "Last signal: none")
    print()
    return 0


def cmd_laguerre_rsi(args: argparse.Namespace) -> int:
    """Report Ehlers' Laguerre RSI, its zone and the latest 0.2/0.8 signal.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import laguerre_rsi

    if not 0 <= args.gamma < 1:
        print("Error: need 0 <= --gamma < 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], 10)
    if df is None:
        return 1

    vals = laguerre_rsi(df, close_col=args.close_col, gamma=args.gamma)["laguerre_rsi"].to_list()
    signal, signal_bars = _last_level_cross(vals, 0.2, 0.8)
    now = vals[-1]
    result = {
        "n_bars": df.height,
        "laguerre_rsi": now,
        "zone": "overbought" if now > 0.8 else "oversold" if now < 0.2 else "neutral",
        "slope": "rising" if now > vals[-2] else "falling" if now < vals[-2] else "flat",
        "last_signal": signal,
        "signal_bars_ago": signal_bars,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Laguerre RSI ===\n")
    print(f"Bars: {df.height}   Gamma: {args.gamma}")
    print(f"Laguerre RSI: {now:.3f} ({result['slope']})   Zone: {result['zone'].upper()}")
    print(f"Last signal: {signal.upper()} {signal_bars} bars ago" if signal else "Last signal: none")
    print()
    return 0


def cmd_alma(args: argparse.Namespace) -> int:
    """Report the Arnaud Legoux Moving Average, which side price is on and since when.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import alma

    if args.window < 1 or not 0 <= args.offset <= 1 or args.sigma <= 0:
        print("Error: need --window >= 1, 0 <= --offset <= 1 and --sigma > 0")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.window + 1)
    if df is None:
        return 1

    out = alma(df, close_col=args.close_col, window=args.window, offset=args.offset,
               sigma=args.sigma).drop_nulls("alma")
    close, a = out[args.close_col].to_list(), out["alma"].to_list()
    diff = [c - x for c, x in zip(close, a)]
    result = {
        "n_bars": df.height,
        "close": close[-1],
        "alma": a[-1],
        "distance_pct": 100 * diff[-1] / a[-1],
        "side": "above" if diff[-1] > 0 else "below" if diff[-1] < 0 else "at",
        "slope": "rising" if a[-1] > a[-2] else "falling" if a[-1] < a[-2] else "flat",
        "bars_since_cross": _bars_since_sign_change(diff),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== ALMA ===\n")
    print(f"Bars: {df.height}   Window: {args.window}   Offset: {args.offset}   Sigma: {args.sigma}")
    print(f"Close: {close[-1]:.4f}   ALMA: {a[-1]:.4f} ({result['slope']})   "
          f"Distance: {result['distance_pct']:+.2f}%")
    since = result["bars_since_cross"]
    print(f"Price {result['side'].upper()} ALMA" + (f" for {since} bars" if since is not None else " (no cross yet)"))
    print()
    return 0


def cmd_tii(args: argparse.Namespace) -> int:
    """Report the Trend Intensity Index, its trend zone and the latest zone entry.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import trend_intensity_index

    if args.period < 2:
        print("Error: need --period >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + args.period // 2)
    if df is None:
        return 1

    vals = trend_intensity_index(df, close_col=args.close_col,
                                 period=args.period)["tii"].drop_nulls().to_list()

    def zone(v):
        return "strong_up" if v > 80 else "strong_down" if v < 20 else "neutral"

    zones = [zone(v) for v in vals]
    run = next((i for i, z in enumerate(reversed(zones)) if z != zones[-1]), len(zones))
    now = vals[-1]
    result = {
        "n_bars": df.height,
        "tii": now,
        "zone": zones[-1],
        "bars_in_zone": run,
        "change": now - vals[-2] if len(vals) > 1 else None,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Trend Intensity Index ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"TII: {now:.1f}   Zone: {zones[-1].replace('_', ' ').upper()} for {run} bars")
    print()
    return 0


def cmd_heikin_ashi(args: argparse.Namespace) -> int:
    """Report the latest Heikin-Ashi candle, its type and the current color streak.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import heikin_ashi

    cols = [args.open_col, args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, 2)
    if df is None:
        return 1

    ha = heikin_ashi(df, *cols)
    o, h, l, c = (ha[x].to_list() for x in ("ha_open", "ha_high", "ha_low", "ha_close"))
    diff = [cc - oo for cc, oo in zip(c, o)]
    color = "green" if diff[-1] > 0 else "red" if diff[-1] < 0 else "doji"
    streak = next((i for i, d in enumerate(reversed(diff)) if (d > 0) != (diff[-1] > 0) or d == 0), len(diff))
    rng = h[-1] - l[-1]
    body = abs(diff[-1])
    if rng > 0 and body / rng < 0.25:
        kind = "indecision"
    elif color == "green" and min(o[-1], c[-1]) == l[-1]:
        kind = "strong_bull"
    elif color == "red" and max(o[-1], c[-1]) == h[-1]:
        kind = "strong_bear"
    else:
        kind = {"green": "bull", "red": "bear"}.get(color, "doji")
    result = {
        "n_bars": df.height,
        "ha_open": o[-1],
        "ha_high": h[-1],
        "ha_low": l[-1],
        "ha_close": c[-1],
        "color": color,
        "candle": kind,
        "body_pct_of_range": 100 * body / rng if rng > 0 else 0.0,
        "streak": streak,
        "bars_since_flip": _bars_since_sign_change(diff),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Heikin-Ashi ===\n")
    print(f"Bars: {df.height}")
    print(f"HA O/H/L/C: {o[-1]:.4f} / {h[-1]:.4f} / {l[-1]:.4f} / {c[-1]:.4f}")
    print(f"Candle: {kind.replace('_', ' ').upper()}   Body: {result['body_pct_of_range']:.0f}% of range")
    print(f"Color streak: {result['streak']} {color} bars")
    print()
    return 0


def cmd_frama(args: argparse.Namespace) -> int:
    """Report FRAMA, its fractal dimension and adaptive speed, and price side.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import frama

    if args.period < 2 or args.period % 2:
        print("Error: need an even --period >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col, args.close_col], args.period + 1)
    if df is None:
        return 1

    out = frama(df, args.high_col, args.low_col, args.close_col, args.period).drop_nulls("frama")
    close, f = out[args.close_col].to_list(), out["frama"].to_list()
    dim = out["frama_dim"][-1]
    diff = [cc - x for cc, x in zip(close, f)]
    result = {
        "n_bars": df.height,
        "close": close[-1],
        "frama": f[-1],
        "fractal_dim": dim,
        "alpha": out["frama_alpha"][-1],
        "regime": "trending" if dim < 1.4 else "choppy" if dim > 1.6 else "mixed",
        "distance_pct": 100 * diff[-1] / f[-1],
        "side": "above" if diff[-1] > 0 else "below" if diff[-1] < 0 else "at",
        "slope": "rising" if f[-1] > f[-2] else "falling" if f[-1] < f[-2] else "flat",
        "bars_since_cross": _bars_since_sign_change(diff),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== FRAMA ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"Close: {close[-1]:.4f}   FRAMA: {f[-1]:.4f} ({result['slope']})   "
          f"Distance: {result['distance_pct']:+.2f}%")
    print(f"Fractal dim: {dim:.2f} ({result['regime']})   Alpha: {result['alpha']:.3f}")
    since = result["bars_since_cross"]
    print(f"Price {result['side'].upper()} FRAMA" + (f" for {since} bars" if since is not None else " (no cross yet)"))
    print()
    return 0


def cmd_rvi(args: argparse.Namespace) -> int:
    """Report the Dorsey Relative Volatility Index, its zone and 50-line cross.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import relative_volatility_index

    if args.std_period < 2 or args.period < 1:
        print("Error: need --std-period >= 2 and --period >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.std_period + args.period)
    if df is None:
        return 1

    vals = relative_volatility_index(df, close_col=args.close_col, std_period=args.std_period,
                                     period=args.period)["rvi"].drop_nulls().to_list()
    now = vals[-1]
    above = now > 50
    streak = 1
    while streak < len(vals) and (vals[-1 - streak] > 50) == above:
        streak += 1
    result = {
        "n_bars": df.height,
        "rvi": now,
        "zone": "high" if now >= 60 else "low" if now <= 40 else "neutral",
        # Dorsey's filter: only take longs when volatility sits on up days, shorts the reverse
        "confirms": "long" if now > 50 else "short" if now < 50 else "none",
        "side_streak": streak,
        "change_5": now - vals[-6] if len(vals) > 5 else None,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Relative Volatility Index ===\n")
    print(f"Bars: {df.height}")
    print(f"RVI: {now:.1f} ({result['zone']})   Confirms: {result['confirms'].upper()}   "
          f"{'above' if above else 'at/below'} 50 for {streak} bars")
    print()
    return 0


def cmd_chaikin_vol(args: argparse.Namespace) -> int:
    """Report Chaikin Volatility, its percentile and whether ranges are expanding.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import chaikin_volatility

    if args.ema_period < 1 or args.roc_period < 1:
        print("Error: need --ema-period >= 1 and --roc-period >= 1")
        return 1
    df = _load_clean_ohlc(args, [args.high_col, args.low_col], args.ema_period + args.roc_period + 1)
    if df is None:
        return 1

    vals = chaikin_volatility(df, high_col=args.high_col, low_col=args.low_col,
                              ema_period=args.ema_period, roc_period=args.roc_period
                              )["chaikin_vol"].drop_nulls().to_list()
    if not vals:
        print("Error: high-low range is zero throughout")
        return 1
    now = vals[-1]
    pct = sum(v <= now for v in vals) / len(vals)
    result = {
        "n_bars": df.height,
        "chaikin_vol": now,
        "percentile": pct,
        "regime": "expanding" if now > 0 else "contracting",
        # ponytail: fixed +/-25% spike cut-off, make it a flag if assets differ a lot
        "spike": now >= 25,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Chaikin Volatility ===\n")
    print(f"Bars: {df.height}")
    print(f"Chaikin Vol: {now:+.1f}%   Percentile: {pct:.0%}   Ranges {result['regime'].upper()}"
          + ("   SPIKE" if result["spike"] else ""))
    print()
    return 0


def cmd_linreg(args: argparse.Namespace) -> int:
    """Report the rolling regression trend, its quality and where price sits in the channel.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import linear_regression_channel

    if args.period < 3 or args.width <= 0:
        print("Error: need --period >= 3 and --width > 0")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + 1)
    if df is None:
        return 1

    out = linear_regression_channel(df, close_col=args.close_col, period=args.period)
    last = out.row(-1, named=True)
    fit, sd, close = last["lr_fit"], last["lr_resid_std"], last[args.close_col]
    z = (close - fit) / sd if sd > 0 else 0.0
    r2 = last["lr_r2"] or 0.0
    slope_pct = last["lr_slope"] / fit if fit else 0.0
    result = {
        "n_bars": df.height,
        "period": args.period,
        "slope": last["lr_slope"],
        "slope_pct_per_bar": slope_pct,
        "r2": r2,
        "fit": fit,
        "upper": fit + args.width * sd,
        "lower": fit - args.width * sd,
        "z": z,
        # ponytail: fixed R^2 cut-offs; tune per asset if they misclassify
        "trend": ("none" if r2 < 0.3 else "up" if slope_pct > 0 else "down"),
        "position": ("above channel" if z > args.width else "below channel" if z < -args.width
                     else "upper half" if z > 0 else "lower half"),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Linear Regression Channel ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"Slope: {last['lr_slope']:,.4f}/bar ({slope_pct:+.3%})   R^2: {r2:.2f}   "
          f"Trend: {result['trend'].upper()}")
    print(f"Channel: {result['lower']:,.4f} / {fit:,.4f} / {result['upper']:,.4f}")
    print(f"Close: {close:,.4f}   z: {z:+.2f}   ({result['position']})")
    print()
    return 0


def cmd_cog(args: argparse.Namespace) -> int:
    """Report the Center of Gravity oscillator, its signal cross and how recent it was.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import center_of_gravity

    if args.period < 2:
        print("Error: need --period >= 2")
        return 1
    df = _load_clean_ohlc(args, [args.close_col], args.period + 2)
    if df is None:
        return 1

    out = center_of_gravity(df, close_col=args.close_col, period=args.period).drop_nulls(
        ["cog", "cog_signal"])
    cog, sig = out["cog"].to_list(), out["cog_signal"].to_list()
    diff = [c - s for c, s in zip(cog, sig, strict=True)]
    cross, bars_ago = None, None
    for i in range(len(diff) - 1, 0, -1):
        if (diff[i] > 0) != (diff[i - 1] > 0):
            cross, bars_ago = ("bullish" if diff[i] > 0 else "bearish"), len(diff) - 1 - i
            break
    result = {
        "n_bars": df.height,
        "cog": cog[-1],
        "signal": sig[-1],
        "side": "above zero" if cog[-1] > 0 else "below zero",
        "momentum": "rising" if diff[-1] > 0 else "falling",
        "last_cross": cross,
        "cross_bars_ago": bars_ago,
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Center of Gravity ===\n")
    print(f"Bars: {df.height}   Period: {args.period}")
    print(f"CG: {cog[-1]:+.4f}   Signal: {sig[-1]:+.4f}   {result['momentum'].upper()}, {result['side']}")
    if cross:
        print(f"Last cross: {cross.upper()} {bars_ago} bars ago")
    print()
    return 0


def cmd_alligator(args: argparse.Namespace) -> int:
    """Report the Williams Alligator state and how long it has held.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import williams_alligator

    df = _load_clean_ohlc(args, [args.high_col, args.low_col], 30)
    if df is None:
        return 1

    out = williams_alligator(df, high_col=args.high_col, low_col=args.low_col).drop_nulls(
        ["gator_jaw", "gator_teeth", "gator_lips"])
    jaw, teeth, lips = (out[c].to_list() for c in ("gator_jaw", "gator_teeth", "gator_lips"))

    def state(i: int) -> str:
        if lips[i] > teeth[i] > jaw[i]:
            return "eating up"
        if lips[i] < teeth[i] < jaw[i]:
            return "eating down"
        return "sleeping"

    now = state(-1)
    streak = 1
    while streak < len(jaw) and state(-1 - streak) == now:
        streak += 1
    mid = (df[args.high_col][-1] + df[args.low_col][-1]) / 2
    result = {
        "n_bars": df.height,
        "jaw": jaw[-1],
        "teeth": teeth[-1],
        "lips": lips[-1],
        "state": now,
        "state_streak": streak,
        # line spread relative to price: widening mouth = strengthening trend
        "mouth_width_pct": (max(jaw[-1], teeth[-1], lips[-1]) - min(jaw[-1], teeth[-1], lips[-1])) / mid,
        "price_vs_lines": ("above" if mid > max(jaw[-1], teeth[-1], lips[-1])
                           else "below" if mid < min(jaw[-1], teeth[-1], lips[-1]) else "inside"),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Williams Alligator ===\n")
    print(f"Bars: {df.height}")
    print(f"Jaw: {jaw[-1]:,.4f}   Teeth: {teeth[-1]:,.4f}   Lips: {lips[-1]:,.4f}")
    print(f"State: {now.upper()} for {streak} bars   Mouth: {result['mouth_width_pct']:.2%}   "
          f"Price {result['price_vs_lines'].upper()} the lines")
    print()
    return 0


def cmd_fractals(args: argparse.Namespace) -> int:
    """Report the latest confirmed fractal high/low and whether price broke them.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    from imst_quant.utils.technical_indicators import williams_fractals

    if args.span < 1:
        print("Error: need --span >= 1")
        return 1
    cols = [args.high_col, args.low_col, args.close_col]
    df = _load_clean_ohlc(args, cols, 2 * args.span + 2)
    if df is None:
        return 1

    out = williams_fractals(df, high_col=args.high_col, low_col=args.low_col, span=args.span)
    n = out.height
    ups = [i for i, f in enumerate(out["fractal_up"].to_list()) if f]
    downs = [i for i, f in enumerate(out["fractal_down"].to_list()) if f]
    close = out[args.close_col][-1]

    def latest(idx: list, col: str):
        if not idx:
            return None
        i = idx[-1]
        return {"level": out[col][i], "bars_ago": n - 1 - i}

    up, down = latest(ups, args.high_col), latest(downs, args.low_col)
    result = {
        "n_bars": n,
        "close": close,
        "fractal_high": up,
        "fractal_low": down,
        "n_fractal_highs": len(ups),
        "n_fractal_lows": len(downs),
        # Williams: close through the last swing high/low is the breakout trigger
        "breakout": ("up" if up and close > up["level"]
                     else "down" if down and close < down["level"] else None),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Williams Fractals ===\n")
    print(f"Bars: {n}   Span: {args.span}   Close: {close:,.4f}")
    for name, f in (("Fractal high", up), ("Fractal low", down)):
        print(f"{name}: " + (f"{f['level']:,.4f} ({f['bars_ago']} bars ago)" if f else "none"))
    print(f"Breakout: {(result['breakout'] or 'none').upper()}")
    print()
    return 0


def cmd_confluence(args: argparse.Namespace) -> int:
    """Report a chop-gated multi-indicator vote on the latest bar.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 on success, 1 on bad input).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.technical_indicators import indicator_confluence

    if not 0 < args.threshold <= 1:
        print("Error: --threshold must be in (0, 1]")
        return 1
    try:
        has_volume = args.volume_col in pl.read_parquet_schema(args.data)
    except Exception:
        has_volume = False  # _load_clean_ohlc reports the missing/unreadable file
    cols = [args.high_col, args.low_col, args.close_col] + ([args.volume_col] if has_volume else [])
    df = _load_clean_ohlc(args, cols, 35)  # MACD(12, 26, 9) needs 26 + 9 bars
    if df is None:
        return 1
    names = ["high", "low", "close", "volume"][: len(cols)]
    df = df.select([pl.col(c).alias(n) for c, n in zip(cols, names)])

    res = indicator_confluence(df)
    score = res["score"]
    bias = "bullish" if score >= args.threshold else "bearish" if score <= -args.threshold else "neutral"
    result = {"n_bars": df.height, "bias": bias, **res}

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Indicator Confluence ===\n")
    chop = "n/a" if res["chop"] is None else f"{res['chop']:.1f}"
    print(f"Bars: {df.height}   Choppiness: {chop}{' (CHOPPY: trend votes halved)' if res['choppy'] else ''}")
    label = {1: "BULL", -1: "BEAR", 0: "flat", None: "n/a"}
    print("   ".join(f"{k}: {label[v]}" for k, v in res["votes"].items()))
    print(f"Score: {score:+.2f} from {res['n_votes']} indicators   Bias: {bias.upper()}")
    if not has_volume:
        print(f"(no '{args.volume_col}' column: MFI/CMF skipped)")
    print()
    return 0


def main() -> int:

    """Main CLI entry point for IMST-Quant.

    Parses command-line arguments and dispatches to the appropriate
    subcommand handler.

    Returns:
        Exit code from the executed subcommand (0 for success).
    """
    # Reports use glyphs like α, β, ✓, ⚠. A Windows pipe/redirect defaults to
    # cp1252, which cannot encode them and crashes mid-report. Degrade to '?'.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    parser = create_parser()
    args = parser.parse_args()

    # structlog prints to stdout by default, which interleaves log lines with
    # command output and breaks every --json payload. Keep stdout for results.
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))

    if args.verbose:
        structlog.configure(
            wrapper_class=structlog.make_filtering_bound_logger(0),
        )

    if args.command is None:
        parser.print_help()
        return 0

    handler = COMMANDS.get(args.command)
    if handler:
        return handler(args)
    else:
        parser.print_help()
        return 1


def cmd_comoments(args: argparse.Namespace) -> int:
    """Report higher-moment systematic risk of a strategy versus a benchmark.

    Prints unconditional, downside and upside beta, beta asymmetry,
    coskewness, cokurtosis and a defensive/symmetric/crash_exposed assessment.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.higher_moments import analyze_higher_moments

    settings = Settings()
    returns_path = (
        Path(args.returns)
        if args.returns
        else Path(settings.data.gold_dir) / "returns.parquet"
    )
    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns, benchmark_returns]")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    if args.benchmark:
        benchmark_path = Path(args.benchmark)
        if not benchmark_path.exists():
            print(f"Error: Benchmark file not found: {benchmark_path}")
            return 1
        try:
            benchmark_df = pl.read_parquet(benchmark_path)
        except Exception as e:
            print(f"Error reading benchmark file: {e}")
            return 1
    else:
        benchmark_df = df

    if args.benchmark_col not in benchmark_df.columns:
        print(f"Error: Column '{args.benchmark_col}' not found in benchmark data")
        print(f"Available columns: {benchmark_df.columns}")
        return 1

    strategy = df[args.return_col].to_numpy()
    benchmark = benchmark_df[args.benchmark_col].to_numpy()
    if len(strategy) != len(benchmark):
        print(
            f"Error: Strategy has {len(strategy)} observations but benchmark has "
            f"{len(benchmark)}; the two series must be aligned"
        )
        return 1

    try:
        result = analyze_higher_moments(strategy, benchmark, threshold=args.threshold)
    except ValueError as e:
        print(f"Error: {e}")
        return 1

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\nHigher-moment risk vs benchmark")
    print("=" * 40)
    print(f"Observations:    {result['n_observations']}")
    print(f"Beta:            {result['beta']:.3f}")
    print(
        f"Downside beta:   {result['downside_beta']:.3f}  "
        f"({result['n_down_periods']} periods)"
    )
    print(
        f"Upside beta:     {result['upside_beta']:.3f}  "
        f"({result['n_up_periods']} periods)"
    )
    print(f"Beta asymmetry:  {result['beta_asymmetry']:+.3f}")
    print(f"Coskewness:      {result['coskewness']:.3f}")
    print(f"Cokurtosis:      {result['cokurtosis']:.3f}")
    print(f"Assessment:      {result['assessment']}")
    return 0


def cmd_barriers(args: argparse.Namespace) -> int:
    """Label each asset's price history with the triple-barrier method.

    Barrier widths scale with EWM volatility. Reports per-asset label counts,
    class balance and mean realized return per label class.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.triple_barrier import label_distribution, triple_barrier_labels

    if args.pt_mult <= 0 or args.sl_mult <= 0:
        print("Error: --pt-mult and --sl-mult must be positive")
        return 1
    if args.max_holding < 1:
        print(f"Error: --max-holding must be at least 1, got {args.max_holding}")
        return 1
    if args.vol_span < 2:
        print(f"Error: --vol-span must be at least 2, got {args.vol_span}")
        return 1

    settings = Settings()
    features_path = (
        Path(args.features)
        if args.features
        else Path(settings.data.gold_dir) / "features.parquet"
    )
    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return 1

    try:
        df = pl.read_parquet(features_path)
    except Exception as e:
        print(f"Error reading features file: {e}")
        return 1

    if args.asset_col:
        asset_col = args.asset_col
    elif "asset_id" in df.columns:
        asset_col = "asset_id"
    else:
        asset_col = "ticker"

    for column in (asset_col, args.price_col, args.date_col):
        if column not in df.columns:
            print(f"Error: Column '{column}' not found in features file")
            print(f"Available columns: {df.columns}")
            return 1

    panel = (
        df.select([args.date_col, asset_col, args.price_col])
        .drop_nulls()
        .filter(pl.col(args.price_col).is_finite())
    )
    if (panel[args.price_col] <= 0).any():
        print(f"Error: Column '{args.price_col}' must contain positive prices")
        return 1

    assets = {}
    skipped = []
    for (asset,), group in panel.sort(args.date_col).group_by(
        asset_col, maintain_order=True
    ):
        try:
            res = triple_barrier_labels(
                group[args.price_col].to_numpy(),
                pt_mult=args.pt_mult,
                sl_mult=args.sl_mult,
                max_holding=args.max_holding,
                vol_span=args.vol_span,
            )
        except ValueError:
            skipped.append(str(asset))
            continue
        dist = label_distribution(res["labels"])
        # inf (single class) is not valid JSON
        if dist["imbalance_ratio"] == float("inf"):
            dist["imbalance_ratio"] = None
        dist["mean_return_by_label"] = {
            name: float(res["returns"][res["labels"] == code].mean())
            for name, code in (("upper", 1), ("lower", -1), ("vertical", 0))
            if (res["labels"] == code).any()
        }
        assets[str(asset)] = dist

    if not assets:
        print("Error: No asset had enough price history to label")
        return 1

    output = {
        "pt_mult": args.pt_mult,
        "sl_mult": args.sl_mult,
        "max_holding": args.max_holding,
        "vol_span": args.vol_span,
        "assets": assets,
        "skipped_assets": sorted(skipped),
    }

    if args.json:
        print(json_module.dumps(output, indent=2))
        return 0

    print(
        f"\nTriple-barrier labels  pt={args.pt_mult}x  sl={args.sl_mult}x  "
        f"horizon={args.max_holding} bars"
    )
    print("=" * 66)
    print(f"{'Asset':<12}{'Labels':>8}{'Upper':>9}{'Lower':>9}{'Vertical':>10}{'Directional':>13}")
    print("-" * 66)
    for asset, d in assets.items():
        p = d["proportions"]
        print(
            f"{asset:<12}{d['n_labels']:>8}{p['upper']:>9.1%}{p['lower']:>9.1%}"
            f"{p['vertical']:>10.1%}{d['directional_share']:>13.1%}"
        )
    if skipped:
        print(f"Skipped (too little history): {', '.join(sorted(skipped))}")
    return 0


def cmd_cfvar(args: argparse.Namespace) -> int:
    """Compare Cornish-Fisher tail risk with Gaussian and historical estimates.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module
    from dataclasses import asdict

    import polars as pl

    from imst_quant.config.settings import Settings
    from imst_quant.utils.cornish_fisher_var import (
        modified_sharpe_ratio,
        risk_summary,
    )

    if not 0 < args.confidence < 1:
        print(f"Error: --confidence must be between 0 and 1, got {args.confidence}")
        return 1

    settings = Settings()
    returns_path = (
        Path(args.returns)
        if args.returns
        else Path(settings.data.gold_dir) / "returns.parquet"
    )
    if not returns_path.exists():
        print(f"Error: Returns file not found: {returns_path}")
        print("Expected columns: [date, returns] or specify with --return-col")
        return 1

    try:
        df = pl.read_parquet(returns_path)
    except Exception as e:
        print(f"Error reading returns file: {e}")
        return 1

    if args.return_col not in df.columns:
        print(f"Error: Column '{args.return_col}' not found in returns file")
        print(f"Available columns: {df.columns}")
        return 1

    returns = df[args.return_col].cast(pl.Float64)
    n_obs = int(returns.drop_nulls().drop_nans().len())
    if n_obs < 4:
        print(f"Error: Need at least 4 finite returns, got {n_obs}")
        return 1

    summary = risk_summary(
        returns, confidence_level=args.confidence, risk_free_rate=args.risk_free
    )
    result = {
        "n_observations": n_obs,
        "confidence": args.confidence,
        **asdict(summary),
        "modified_sharpe": modified_sharpe_ratio(
            returns,
            risk_free_rate=args.risk_free,
            confidence_level=args.confidence,
            periods_per_year=args.periods_per_year,
        ),
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    pct = f"{args.confidence:.1%}"
    print(f"\nCornish-Fisher tail risk ({pct}, {n_obs} obs)")
    print("=" * 44)
    print(f"{'':<14}{'VaR':>10}{'CVaR':>10}")
    print(f"{'Parametric':<14}{summary.parametric_var:>10.4f}{summary.parametric_cvar:>10.4f}")
    print(f"{'Cornish-Fisher':<14}{summary.cornish_fisher_var:>10.4f}{summary.cornish_fisher_cvar:>10.4f}")
    print(f"{'Historical':<14}{summary.historical_var:>10.4f}{'-':>10}")
    print(f"\nSkewness:       {summary.skewness:+.3f}")
    print(f"Excess kurtosis: {summary.excess_kurtosis:+.3f}")
    print(
        f"Jarque-Bera p:   {summary.jarque_bera_pvalue:.4f} "
        f"({'normal' if summary.is_normal else 'non-normal'})"
    )
    print(f"CF adjustment:   {summary.cf_adjustment_pct:+.1f}% vs parametric VaR")
    print(f"Modified Sharpe: {result['modified_sharpe']:.3f}")
    return 0

def cmd_decay(args: argparse.Namespace) -> int:
    """Report how a signal's rank IC decays with horizon and whether it is stale.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module
    from dataclasses import asdict

    import polars as pl

    from imst_quant.utils.signal_decay import decay_report

    try:
        horizons = sorted({int(h) for h in args.horizons.split(",") if h.strip()})
    except ValueError:
        print(f"Error: --horizons must be comma-separated integers, got {args.horizons!r}")
        return 1
    if not horizons or horizons[0] < 1:
        print("Error: --horizons must contain positive integers")
        return 1
    if args.window < 10:
        print(f"Error: --window must be at least 10, got {args.window}")
        return 1

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    missing = [c for c in (args.signal_col, args.returns_col) if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}")
        print(f"Available columns: {df.columns}")
        return 1

    if df.height < args.window + 10:
        print(f"Error: Need at least {args.window + 10} rows for --window {args.window}, got {df.height}")
        return 1

    report = decay_report(
        df[args.signal_col], df[args.returns_col], horizons=horizons, window=args.window
    )
    curve, staleness = report["decay_curve"], report["staleness"]

    if args.json:
        payload = {
            "n_observations": df.height,
            "decay_curve": asdict(curve),
            "staleness": asdict(staleness),
            "rolling_ic_summary": report["rolling_ic_summary"],
            "recommendation": report["recommendation"],
        }
        print(json_module.dumps(payload, indent=2))
        return 0

    print(f"\nSignal decay ({df.height} obs)")
    print("=" * 40)
    print(f"{'Horizon':>8}{'IC':>10}{'p-value':>10}  sig")
    for h, ic, p, sig in zip(
        curve.horizons, curve.ic_values, curve.ic_pvalues, curve.is_significant_at
    ):
        print(f"{h:>8}{ic:>10.4f}{p:>10.4f}  {'*' if sig else ''}")
    half_life = f"{curve.half_life:.1f} bars" if curve.half_life is not None else "n/a"
    print(f"\nHalf-life:       {half_life}")
    print(f"Current IC:      {staleness.current_ic:+.4f} (z={staleness.ic_zscore:+.2f})")
    print(f"Hit rate:        {staleness.recent_hit_rate:.1%}")
    print(f"Stale:           {'yes' if staleness.is_stale else 'no'}")
    print(f"\n{report['recommendation']}")
    return 0


def cmd_sentiment_strength(args: argparse.Namespace) -> int:
    """Rank assets by sentiment signal strength and report its direction.

    Strength alone is direction-free (strong bearish and strong bullish both
    score high), so each asset also gets a bullish/bearish/neutral label from
    the sign of its long-window mean polarity.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import pandas as pd

    from imst_quant.utils.sentiment_strength import SentimentStrengthAnalyzer

    if args.top < 1:
        print(f"Error: --top must be at least 1, got {args.top}")
        return 1
    if args.min_volume < 0:
        print(f"Error: --min-volume must be non-negative, got {args.min_volume}")
        return 1

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        raw = pd.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    missing = [
        c for c in ("date", "asset_id", args.polarity_col, args.volume_col)
        if c not in raw.columns
    ]
    if missing:
        print(f"Error: Missing columns {missing}")
        print(f"Available columns: {list(raw.columns)}")
        return 1

    has_subjectivity = args.subjectivity_col in raw.columns
    df = pd.DataFrame({
        "date": raw["date"],
        "asset_id": raw["asset_id"],
        "polarity": pd.to_numeric(raw[args.polarity_col], errors="coerce"),
        "volume": pd.to_numeric(raw[args.volume_col], errors="coerce"),
        "subjectivity": (
            pd.to_numeric(raw[args.subjectivity_col], errors="coerce")
            if has_subjectivity else 0.5
        ),
    }).dropna()

    analyzer = SentimentStrengthAnalyzer(min_volume=args.min_volume)
    rows, skipped = [], []
    for asset, group in df.groupby("asset_id"):
        if len(group) < analyzer.long_window:
            skipped.append(str(asset))
            continue
        metrics = analyzer.analyze_sentiment_data(group, asset)
        long_mean = float(group.sort_values("date")["polarity"].tail(analyzer.long_window).mean())
        direction = "bullish" if long_mean > 0.01 else "bearish" if long_mean < -0.01 else "neutral"
        rows.append({"asset_id": str(asset), "direction": direction,
                     "mean_polarity": round(long_mean, 4), **metrics})

    if not rows:
        print(f"Error: No asset has at least {analyzer.long_window} sentiment observations")
        return 1

    rows.sort(key=lambda r: r["strength_score"], reverse=True)
    shown = rows[: args.top]

    if args.json:
        payload = {
            "n_assets": len(rows),
            "subjectivity_available": has_subjectivity,
            "assets": shown,
            "skipped_assets": sorted(skipped),
        }
        print(json_module.dumps(payload, indent=2))
        return 0

    print(f"\nSentiment strength ({len(rows)} assets, top {len(shown)})")
    print("=" * 72)
    print(f"{'Asset':<10}{'Dir':<9}{'Score':>7}{'Polar':>8}{'Cons':>7}{'Mom':>7}{'Stab':>7}{'Conv':>7}{'Vol':>7}")
    for r in shown:
        print(
            f"{r['asset_id']:<10}{r['direction']:<9}{r['strength_score']:>7.1f}"
            f"{r['mean_polarity']:>+8.3f}{r['consistency']:>7.2f}{r['momentum']:>+7.2f}"
            f"{r['stability']:>7.2f}{r['conviction']:>7.2f}{r['volume_quality']:>7.2f}"
        )
    if not has_subjectivity:
        print(f"\nNote: no '{args.subjectivity_col}' column; conviction assumes neutral subjectivity 0.5")
    if skipped:
        print(f"Skipped (< {analyzer.long_window} obs): {', '.join(sorted(skipped))}")
    return 0


def cmd_leadlag(args: argparse.Namespace) -> int:
    """Report the Granger lead-lag relationship between sentiment and returns.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module
    from dataclasses import asdict

    import polars as pl

    from imst_quant.utils.granger_causality import sentiment_price_causality

    if args.max_lag < 1:
        print(f"Error: --max-lag must be at least 1, got {args.max_lag}")
        return 1
    if not 0 < args.significance < 1:
        print(f"Error: --significance must be in (0, 1), got {args.significance}")
        return 1

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    missing = [c for c in (args.sentiment_col, args.returns_col) if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}")
        print(f"Available columns: {df.columns}")
        return 1

    # Unrestricted model needs 2*lag+1 params plus residual degrees of freedom.
    min_rows = 3 * args.max_lag + 10
    if df.height < min_rows:
        print(f"Error: Need at least {min_rows} rows for --max-lag {args.max_lag}, got {df.height}")
        return 1

    result = sentiment_price_causality(
        df[args.sentiment_col], df[args.returns_col],
        max_lag=args.max_lag, significance=args.significance,
    )

    if args.json:
        payload = {
            k: [asdict(r) for r in v] if k in ("sentiment_to_returns", "returns_to_sentiment") else v
            for k, v in result.items()
        }
        payload["n_observations"] = df.height
        print(json_module.dumps(payload, indent=2))
        return 0

    print(f"\nSentiment/returns lead-lag ({df.height} obs, max lag {args.max_lag})")
    print("=" * 50)
    print(f"{'Lag':>4}{'S->R F':>10}{'p':>9}{'R->S F':>10}{'p':>9}")
    for sr, rs in zip(result["sentiment_to_returns"], result["returns_to_sentiment"]):
        print(f"{sr.lag:>4}{sr.f_statistic:>10.2f}{sr.p_value:>9.4f}{rs.f_statistic:>10.2f}{rs.p_value:>9.4f}")
    print(f"\nAdjusted p (S->R): {result['adjusted_p_sentiment_to_returns']:.4f}")
    print(f"Adjusted p (R->S): {result['adjusted_p_returns_to_sentiment']:.4f}")
    print(f"\n{result['lead_lag_relationship']}")
    print(result["recommendation"])
    return 0


def cmd_consistency(args: argparse.Namespace) -> int:
    """Report how stable a trading signal is and whether its quality is degrading.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module
    from dataclasses import asdict

    import polars as pl

    from imst_quant.utils.signal_consistency import (
        analyze_signal_flip_rate,
        calculate_signal_persistence,
        detect_signal_degradation,
        signal_consistency_score,
    )

    if args.window < 2:
        print(f"Error: --window must be at least 2, got {args.window}")
        return 1

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    wanted = [c for c in (args.signal_col, args.returns_col, args.strength_col) if c]
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}")
        print(f"Available columns: {df.columns}")
        return 1

    df = df.select(wanted).drop_nulls()
    # NaN is not null in polars; drop it so one bad bar can't NaN every statistic
    floats = [c for c, t in df.schema.items() if t.is_float()]
    if floats:
        df = df.filter(pl.all_horizontal(pl.col(c).is_finite() for c in floats))
    if df.height < 2:
        print(f"Error: Need at least 2 non-null rows, got {df.height}")
        return 1

    signals = df[args.signal_col]
    strengths = df[args.strength_col] if args.strength_col else None
    returns = df[args.returns_col] if args.returns_col else None

    persistence = calculate_signal_persistence(signals)
    flips = analyze_signal_flip_rate(signals)
    score = signal_consistency_score(signals, signal_strengths=strengths)
    # Degradation needs the current window plus three lookback windows.
    degradation = (
        detect_signal_degradation(signals, returns=returns, window_size=args.window)
        if df.height >= 4 * args.window
        else []
    )

    if args.json:
        payload = {
            "n_observations": df.height,
            "consistency_score": score,
            "persistence": asdict(persistence),
            "flip_rate": flips,
            "degradation_events": degradation,
        }
        print(json_module.dumps(payload, indent=2))
        return 0

    print(f"\nSignal consistency ({df.height} obs)")
    print("=" * 40)
    print(f"Consistency score: {score:.3f}")
    print(f"Avg run length:    {persistence.avg_run_length:.1f} bars")
    print(f"Max run length:    {persistence.max_run_length} bars")
    print(f"Flip rate:         {flips['overall_flip_rate']:.1%}")
    print(f"Worst window flip: {flips['max_flip_rate_period']:.1%}")
    if df.height < 4 * args.window:
        print(f"\nDegradation: skipped (need {4 * args.window} rows for --window {args.window})")
    elif not degradation:
        print("\nDegradation: none detected")
    else:
        print(f"\nDegradation events ({len(degradation)}):")
        for e in degradation:
            print(
                f"  bar {e['period_start']:>6}: quality {e['quality_before']:.3f} -> "
                f"{e['quality_current']:.3f} ({e['degradation_pct']:.0%} drop)"
            )
    return 0


def cmd_recovery(args: argparse.Namespace) -> int:
    """Report how fast and in what shape a strategy recovers from drawdowns.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.drawdown_recovery import estimate_recovery_time
    from imst_quant.utils.recovery_speed import (
        analyze_recovery_velocity,
        calculate_recovery_rate,
        classify_recovery_pattern,
        recovery_efficiency_score,
    )

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    if args.returns_col not in df.columns:
        print(f"Error: Missing columns {[args.returns_col]}")
        print(f"Available columns: {df.columns}")
        return 1

    # NaN/inf would poison the cumulative equity curve every recovery is measured on
    returns = df[args.returns_col].cast(pl.Float64).drop_nulls()
    returns = returns.filter(returns.is_finite())
    if returns.len() < 2:
        print(f"Error: Need at least 2 non-null returns, got {returns.len()}")
        return 1

    recoveries = calculate_recovery_rate(returns)
    patterns = classify_recovery_pattern(returns)
    velocity = analyze_recovery_velocity(returns)
    score = recovery_efficiency_score(returns)

    # Still underwater? Bootstrap how long the current drawdown takes to close.
    equity = (1.0 + returns).cum_prod()
    current_dd = float(1.0 - equity[-1] / equity.max())
    outlook = None
    if current_dd >= 0.01:
        est = estimate_recovery_time(
            returns, current_dd, method="monte_carlo", n_simulations=2000, seed=0
        )
        outlook = {
            "current_drawdown": current_dd,
            "expected_bars": est["expected_days"],
            "ci_90": list(est["confidence_interval_90"]),
            "prob_recover_30": est["prob_recover_30d"],
            "prob_recover_90": est["prob_recover_90d"],
            "prob_recover_252": est["prob_recover_252d"],
        }

    if args.json:
        payload = {
            "n_observations": returns.len(),
            "efficiency_score": score,
            "patterns": patterns,
            "velocity": velocity,
            "recovery_outlook": outlook,
            "recoveries": [
                {
                    "start_idx": m.period.start_idx,
                    "trough_idx": m.period.trough_idx,
                    "end_idx": m.period.end_idx,
                    "max_drawdown": m.period.max_drawdown,
                    "recovery_duration": m.period.recovery_duration,
                    "recovery_rate": m.recovery_rate,
                    "pattern": m.pattern.value,
                    "time_to_50pct": m.time_to_50pct,
                    "time_to_90pct": m.time_to_90pct,
                }
                for m in recoveries
            ],
        }
        print(json_module.dumps(payload, indent=2))
        return 0

    print()
    print(f"Drawdown recovery ({returns.len()} obs)")
    print("=" * 60)
    if recoveries:
        print(f"{'Trough':>7}{'Depth':>9}{'Bars':>6}{'50%':>6}{'90%':>6}  Shape")
        for m in recoveries:
            t50 = "-" if m.time_to_50pct is None else str(m.time_to_50pct)
            t90 = "-" if m.time_to_90pct is None else str(m.time_to_90pct)
            print(
                f"{m.period.trough_idx:>7}{m.period.max_drawdown:>9.2%}"
                f"{m.period.recovery_duration:>6}{t50:>6}{t90:>6}  {m.pattern.value}"
            )
    else:
        print("No completed recoveries from drawdowns of 1% or more.")
    print()
    print("Patterns:          " + ", ".join(f"{k} {v}" for k, v in patterns.items() if v))
    print(f"Avg recovery rate: {velocity['avg_recovery_rate']:+.3%} per bar")
    print(f"Accelerating:      {velocity['positive_velocity_pct']:.0%} of recoveries")
    print(f"Efficiency score:  {score:.3f}")
    if patterns["Incomplete"]:
        print("Still underwater: the latest drawdown has not recovered.")
    if outlook:
        print(
            f"Recovery outlook:  {outlook['current_drawdown']:.2%} down; bootstrap "
            f"P(back to peak) {outlook['prob_recover_30']:.0%} in 30 bars, "
            f"{outlook['prob_recover_90']:.0%} in 90, {outlook['prob_recover_252']:.0%} in 252"
        )
    return 0


def cmd_signal_corr(args: argparse.Namespace) -> int:
    """Report how correlated, redundant and in-agreement a set of signals is.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.signal_correlation import (
        analyze_signal_lead_lag,
        calculate_signal_agreement,
        calculate_signal_correlation_matrix,
        calculate_signal_diversification,
    )

    signals = list(dict.fromkeys(c.strip() for c in args.signals.split(",") if c.strip()))
    if len(signals) < 2:
        print("Error: --signals needs at least 2 distinct columns")
        return 1
    if not 0 < args.threshold <= 1:
        print(f"Error: --threshold must be in (0, 1], got {args.threshold}")
        return 1
    if args.max_lag < 1:
        print(f"Error: --max-lag must be at least 1, got {args.max_lag}")
        return 1

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    needed = signals + ([args.returns_col] if args.returns_col else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}")
        print(f"Available columns: {df.columns}")
        return 1

    df = df.select(needed).drop_nulls()
    # NaN is not null in polars; drop it so one bad bar can't NaN every statistic
    floats = [c for c, t in df.schema.items() if t.is_float()]
    if floats:
        df = df.filter(pl.all_horizontal(pl.col(c).is_finite() for c in floats))
    if df.height < 3:
        print(f"Error: Need at least 3 complete rows, got {df.height}")
        return 1

    matrix = calculate_signal_correlation_matrix(df, signals, method=args.method)
    pairs = [
        (a, b, float(matrix[b][i]))
        for i, a in enumerate(signals)
        for b in signals[i + 1:]
        if abs(float(matrix[b][i])) >= args.threshold
    ]
    pairs.sort(key=lambda p: abs(p[2]), reverse=True)
    diversification = calculate_signal_diversification(df, signals)
    agreement = calculate_signal_agreement(df, signals).row(0, named=True)

    lead_lag = {}
    if args.returns_col:
        for sig in signals:
            lags = analyze_signal_lead_lag(df, sig, args.returns_col, args.max_lag)
            best = max(lags, key=lambda k: abs(lags[k]))
            lead_lag[sig] = {"best_lag": best, "correlation": lags[best], "lag_0": lags[0]}

    if args.json:
        payload = {
            "n_observations": df.height,
            "method": args.method,
            "matrix": {r["signal"]: {c: r[c] for c in signals} for r in matrix.to_dicts()},
            "redundant_pairs": [{"a": a, "b": b, "correlation": c} for a, b, c in pairs],
            "diversification": diversification,
            "agreement": agreement,
            "lead_lag": lead_lag,
        }
        print(json_module.dumps(payload, indent=2))
        return 0

    width = max(len(s) for s in signals) + 2
    print()
    print(f"Signal correlation ({args.method}, {df.height} obs)")
    print("=" * 60)
    print(" " * width + "".join(f"{s[:8]:>9}" for s in signals))
    for r in matrix.to_dicts():
        print(f"{r['signal']:<{width}}" + "".join(f"{r[c]:>9.2f}" for c in signals))
    print()
    if pairs:
        print(f"Redundant pairs (|corr| >= {args.threshold}):")
        for a, b, c in pairs:
            print(f"  {a} ~ {b}: {c:+.2f}")
    else:
        print(f"No redundant pairs at |corr| >= {args.threshold}.")
    print(f"Diversification:   {diversification:.3f}")
    print(f"Agreement rate:    {agreement['agreement_rate']:.1%}")
    if lead_lag:
        print()
        print(f"Lead/lag vs {args.returns_col} (+lag = signal leads returns):")
        for sig, ll in lead_lag.items():
            print(f"  {sig:<{width}} best lag {ll['best_lag']:+d}: {ll['correlation']:+.3f}"
                  f"  (lag 0: {ll['lag_0']:+.3f})")
    return 0


def cmd_rolling(args: argparse.Namespace) -> int:
    """Report rolling risk-adjusted performance and how stable it has been.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import numpy as np
    import polars as pl

    from imst_quant.utils.rolling_performance import (
        calculate_rolling_sharpe,
        calculate_rolling_sortino,
        calculate_rolling_volatility,
        calculate_rolling_win_rate,
    )

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    if args.returns_col not in df.columns:
        print(f"Error: Missing columns {[args.returns_col]}")
        print(f"Available columns: {df.columns}")
        return 1
    if args.window < 2:
        print("Error: --window must be at least 2")
        return 1

    # A NaN inside a window blanks the whole window, so a stray NaN makes "latest" stale
    returns = df[args.returns_col].drop_nulls().drop_nans().to_pandas().reset_index(drop=True)
    if len(returns) < args.window:
        print(f"Error: Need at least {args.window} non-null returns, got {len(returns)}")
        return 1

    series = {
        "sharpe": calculate_rolling_sharpe(
            returns, args.window, args.risk_free_rate, args.periods
        ),
        "sortino": calculate_rolling_sortino(
            returns, args.window, args.risk_free_rate, args.periods
        ),
        "volatility": calculate_rolling_volatility(returns, args.window, args.periods),
        "win_rate": calculate_rolling_win_rate(returns, args.window),
    }

    def _stats(values) -> dict:
        v = values.replace([np.inf, -np.inf], np.nan).dropna()
        if v.empty:
            return {"latest": None, "min": None, "median": None, "max": None}
        return {
            "latest": float(v.iloc[-1]),
            "min": float(v.min()),
            "median": float(v.median()),
            "max": float(v.max()),
        }

    metrics = {name: _stats(values) for name, values in series.items()}
    sharpe = series["sharpe"].replace([np.inf, -np.inf], np.nan).dropna()
    equity = (1 + returns).cumprod()
    payload = {
        "n_observations": len(returns),
        "window": args.window,
        "metrics": metrics,
        # Share of windows with positive Sharpe: how often the edge was there
        "pct_windows_positive_sharpe": float((sharpe > 0).mean()) if len(sharpe) else None,
        # Where today's Sharpe sits in its own history (0 = worst, 1 = best)
        "latest_sharpe_percentile": (
            float((sharpe <= sharpe.iloc[-1]).mean()) if len(sharpe) else None
        ),
        "current_drawdown": float(equity.iloc[-1] / max(equity.cummax().iloc[-1], 1.0) - 1),
    }

    if args.json:
        print(json_module.dumps(payload, indent=2))
        return 0

    def _fmt(value, pct: bool) -> str:
        if value is None:
            return "n/a"
        return f"{value:.2%}" if pct else f"{value:.2f}"

    print(f"\n=== Rolling Performance ({args.window}-period window) ===\n")
    print(f"Observations: {payload['n_observations']}\n")
    print(f"{'Metric':<12}{'Latest':>10}{'Min':>10}{'Median':>10}{'Max':>10}")
    for name, stats in metrics.items():
        pct = name in ("volatility", "win_rate")
        cells = "".join(f"{_fmt(stats[k], pct):>10}" for k in ("latest", "min", "median", "max"))
        print(f"{name:<12}{cells}")
    print()
    if payload["pct_windows_positive_sharpe"] is not None:
        print(f"Windows with Sharpe > 0:  {payload['pct_windows_positive_sharpe']:.1%}")
        print(f"Latest Sharpe percentile: {payload['latest_sharpe_percentile']:.1%}")
    print(f"Current drawdown:         {payload['current_drawdown']:.2%}")
    print()
    return 0


def cmd_calendar(args: argparse.Namespace) -> int:
    """Print compounded returns per calendar month and year.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    missing = [c for c in (args.date_col, args.returns_col) if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}")
        print(f"Available columns: {df.columns}")
        return 1

    try:
        df = df.select(
            pl.col(args.date_col).cast(pl.Date).alias("date"),
            pl.col(args.returns_col).cast(pl.Float64).alias("r"),
        )
    except Exception as e:
        print(f"Error: Could not parse {args.date_col!r} as dates: {e}")
        return 1
    df = df.drop_nulls().filter(pl.col("r").is_finite())
    if df.is_empty():
        print("Error: No rows with both a date and a finite return")
        return 1
    if (df["r"] <= -1).any():
        print("Error: Returns must be simple returns greater than -1")
        return 1

    def _compound(by: list[str]) -> pl.DataFrame:
        return (
            df.group_by(by)
            .agg(((pl.col("r") + 1).product() - 1).alias("ret"))
            .sort(by)
        )

    df = df.with_columns(
        pl.col("date").dt.year().alias("year"), pl.col("date").dt.month().alias("month")
    )
    monthly = _compound(["year", "month"])
    annual = _compound(["year"])

    table = {
        int(y): {"months": {}, "year": None} for y in annual["year"]
    }
    for y, m, r in monthly.iter_rows():
        table[int(y)]["months"][int(m)] = float(r)
    for y, r in annual.iter_rows():
        table[int(y)]["year"] = float(r)

    month_rets = monthly["ret"]
    payload = {
        "n_observations": df.height,
        "years": {str(y): v for y, v in table.items()},
        "n_months": monthly.height,
        "pct_positive_months": float((month_rets > 0).mean()),
        "best_month": float(month_rets.max()),
        "worst_month": float(month_rets.min()),
    }

    if args.json:
        print(json_module.dumps(payload, indent=2))
        return 0

    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    print("\n=== Calendar Returns ===\n")
    print("Year " + "".join(f"{n:>8}" for n in names) + f"{'Year':>9}")
    for y, row in table.items():
        cells = "".join(
            f"{row['months'][m]:>8.1%}" if m in row["months"] else f"{'':>8}"
            for m in range(1, 13)
        )
        print(f"{y:<5}{cells}{row['year']:>9.1%}")
    print()
    print(f"Positive months: {payload['pct_positive_months']:.1%} of {payload['n_months']}")
    print(f"Best month:      {payload['best_month']:.2%}")
    print(f"Worst month:     {payload['worst_month']:.2%}")
    print()
    return 0


# Maps the subcommand name registered in create_parser to its handler. Keep in
# sync with create_parser; tests/unit/test_cli_dispatch.py enforces that.
def cmd_breakeven(args: argparse.Namespace) -> int:
    """Report the trading cost at which a position series stops making money.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module

    import polars as pl

    from imst_quant.utils.transaction_costs import signal_cost_sensitivity

    try:
        costs = [float(c) for c in args.costs.split(",") if c.strip()]
    except ValueError:
        print(f"Error: --costs must be comma-separated numbers, got {args.costs!r}")
        return 1
    if not costs or any(c < 0 for c in costs):
        print("Error: --costs must contain non-negative values")
        return 1
    if args.periods_per_year <= 0:
        print(f"Error: --periods-per-year must be positive, got {args.periods_per_year}")
        return 1

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    missing = [c for c in (args.signal_col, args.returns_col) if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}")
        print(f"Available columns: {df.columns}")
        return 1

    if args.date_col in df.columns:
        df = df.sort(args.date_col)
    # Dropping a row in the middle merges two position changes into one, which
    # understates turnover slightly; acceptable versus poisoning every sum with NaN.
    df = df.select(
        pl.col(args.signal_col).cast(pl.Float64).alias("pos"),
        pl.col(args.returns_col).cast(pl.Float64).alias("r"),
    ).drop_nulls().filter(pl.col("pos").is_finite() & pl.col("r").is_finite())
    if df.height < 2:
        print(f"Error: Need at least 2 complete rows, got {df.height}")
        return 1

    result = signal_cost_sensitivity(
        df["pos"].to_numpy(), df["r"].to_numpy(), costs, args.periods_per_year
    )

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    gross = result["gross"]
    print("\n=== Breakeven Cost Analysis ===\n")
    print(f"Periods:             {result['n_periods']:>10,}")
    print(f"Annual Turnover:     {result['annual_turnover']:>10.2f}x")
    print(f"Gross Annual Return: {gross['annual_return']:>10.2%}")
    print(f"Gross Sharpe:        {gross['sharpe']:>10.2f}")
    be = result["breakeven_cost_bps"]
    print(f"Breakeven Cost:      {'n/a' if be is None else f'{be:.1f} bps':>10}")
    print()
    print(f"{'Cost (bps)':>10}  {'Ann. Return':>12}  {'Sharpe':>8}")
    for row in result["scenarios"]:
        print(f"{row['cost_bps']:>10.1f}  {row['annual_return']:>12.2%}  {row['sharpe']:>8.2f}")
    if be is None:
        print("\nNo positive gross PnL (or no turnover): there is no cost to break even against.")
    print()
    return 0


def cmd_impact(args: argparse.Namespace) -> int:
    """Estimate the market impact cost of an order before trading it.

    ADV, daily volatility and price come from flags, or from the trailing
    ``--lookback`` rows of ``--data`` when a flag is omitted.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module
    import math

    import polars as pl

    from imst_quant.utils.market_impact import (
        AlmgrenChrissModel,
        ImpactParameters,
        NonlinearImpactModel,
        SquareRootModel,
    )

    try:
        horizons = [float(h) for h in args.horizons.split(",") if h.strip()]
    except ValueError:
        print(f"Error: --horizons must be comma-separated numbers, got {args.horizons!r}")
        return 1
    if not horizons or any(not math.isfinite(h) or h <= 0 for h in horizons):
        print("Error: --horizons must contain positive values")
        return 1
    if not math.isfinite(args.shares) or args.shares == 0:
        print(f"Error: --shares must be a non-zero number, got {args.shares}")
        return 1
    if args.lookback < 2:
        print(f"Error: --lookback must be at least 2, got {args.lookback}")
        return 1
    if args.spread_bps < 0 or args.risk_aversion < 0:
        print("Error: --spread-bps and --risk-aversion must be non-negative")
        return 1

    adv, vol, price = args.adv, args.volatility, args.price
    source = {"adv": "flag", "volatility": "flag", "price": "flag"}
    if args.data and None in (adv, vol, price):
        data_path = Path(args.data)
        if not data_path.exists():
            print(f"Error: Data file not found: {data_path}")
            return 1
        try:
            df = pl.read_parquet(data_path)
        except Exception as e:
            print(f"Error reading data file: {e}")
            return 1
        if "date" in df.columns:
            df = df.sort("date")

        def _tail(col: str) -> "pl.Series":
            if col not in df.columns:
                return pl.Series([], dtype=pl.Float64)
            vals = df[col].cast(pl.Float64).drop_nulls()
            return vals.filter(vals.is_finite()).tail(args.lookback)

        if adv is None and (v := _tail(args.volume_col)).len() > 0:
            adv, source["adv"] = float(v.mean()), "data"
        if vol is None and (r := _tail(args.returns_col)).len() >= 2:
            vol, source["volatility"] = float(r.std()), "data"
        if price is None and (p := _tail(args.price_col)).len() > 0:
            price, source["price"] = float(p[-1]), "data"
    if vol is None:
        vol, source["volatility"] = 0.02, "default"

    missing = [n for n, v in (("--adv", adv), ("--price", price)) if v is None]
    if missing:
        print(f"Error: {', '.join(missing)} not given and not derivable from --data")
        return 1
    for name, value in (("ADV", adv), ("price", price)):
        if not math.isfinite(value) or value <= 0:
            print(f"Error: {name} must be positive, got {value}")
            return 1
    if not math.isfinite(vol) or vol < 0:
        print(f"Error: volatility must be non-negative, got {vol}")
        return 1

    params = ImpactParameters(volatility=vol, daily_volume=adv, spread_bps=args.spread_bps)
    shares = abs(args.shares)
    notional = shares * price
    participation = shares / adv
    sqrt_est = SquareRootModel(params).estimate_impact(shares, price, adv)
    power_est = NonlinearImpactModel(params).estimate_impact(shares, price, adv)
    ac = AlmgrenChrissModel(params)
    schedule = []
    for h in horizons:
        cost = ac.expected_cost(shares, h, adv, price, args.risk_aversion)
        # Std of price drift over a linear liquidation: sigma * sqrt(T / 3).
        risk_bps = vol * math.sqrt(h / 3) * 10000
        schedule.append({
            "horizon_days": h,
            "daily_participation": participation / h,
            "total_cost": cost["total_cost"],
            "cost_bps": cost["cost_bps"],
            "timing_risk_bps": risk_bps,
            "objective_bps": cost["cost_bps"] + args.risk_aversion * risk_bps,
        })
    # Impact always falls with a longer horizon; timing risk is what pushes back.
    best = min(schedule, key=lambda row: row["objective_bps"])

    result = {
        "shares": shares,
        "price": price,
        "notional": notional,
        "adv": adv,
        "daily_volatility": vol,
        "participation_rate": participation,
        "inputs_source": source,
        "square_root": {
            "impact_bps": sqrt_est["impact_bps"],
            "total_cost": sqrt_est["total_cost"],
            "total_cost_bps": sqrt_est["total_cost_bps"],
        },
        "power_law": {
            "impact_bps": power_est["impact_bps"],
            "total_cost": power_est["total_cost"],
        },
        "almgren_chriss": schedule,
        "best_horizon_days": best["horizon_days"],
    }

    if args.json:
        print(json_module.dumps(result, indent=2))
        return 0

    print("\n=== Pre-Trade Market Impact ===\n")
    print(f"Order:          {shares:,.0f} sh @ {price:,.2f} (${notional:,.0f})")
    print(f"ADV:            {adv:,.0f} sh [{source['adv']}]")
    print(f"Daily Vol:      {vol:.2%} [{source['volatility']}]")
    print(f"Participation:  {participation:.2%} of ADV")
    print()
    print(f"Square-root:    {sqrt_est['total_cost_bps']:>8.1f} bps (${sqrt_est['total_cost']:,.0f}, incl. half spread)")
    print(f"Power-law:      {power_est['impact_bps']:>8.1f} bps (${power_est['total_cost']:,.0f})")
    print()
    print(f"Almgren-Chriss schedule (risk aversion {args.risk_aversion:g}):")
    print(f"{'Horizon (d)':>12}  {'%ADV/day':>9}  {'Cost (bps)':>10}  {'Risk (bps)':>10}  {'Cost ($)':>14}")
    for row in schedule:
        mark = "  <- best" if row is best else ""
        print(
            f"{row['horizon_days']:>12g}  {row['daily_participation']:>9.1%}  "
            f"{row['cost_bps']:>10.1f}  {row['timing_risk_bps']:>10.1f}  "
            f"{row['total_cost']:>14,.0f}{mark}"
        )
    if participation > 0.2:
        print("\nWarning: order exceeds 20% of ADV; expect impact well beyond model estimates.")
    print()
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Rank several strategies' equity curves on return, risk and drawdown.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for invalid input or missing data).
    """
    import json as json_module
    from dataclasses import asdict

    import polars as pl

    from imst_quant.utils.equity_curve import compare_equity_curves

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return 1
    try:
        df = pl.read_parquet(data_path)
    except Exception as e:
        print(f"Error reading data file: {e}")
        return 1

    if args.columns:
        columns = [c.strip() for c in args.columns.split(",") if c.strip()]
        missing = [c for c in columns if c not in df.columns]
        if missing:
            print(f"Error: Missing columns {missing}")
            print(f"Available columns: {df.columns}")
            return 1
    else:
        columns = [c for c, t in df.schema.items() if t.is_numeric() and c != "date"]
    if not columns:
        print("Error: No numeric strategy columns found")
        return 1
    if args.periods_per_year <= 0:
        print("Error: --periods-per-year must be positive")
        return 1

    stats = compare_equity_curves(
        {c: df[c] for c in columns}, periods_per_year=args.periods_per_year
    )
    empty = [name for name, st in stats.items() if st.num_periods < 2]
    if empty:
        print(f"Error: Need at least 2 finite returns per strategy, too few in {empty}")
        return 1

    # max_drawdown is negative, so larger (shallower) is better like the rest
    field = {"sharpe": "sharpe_ratio", "calmar": "calmar_ratio"}.get(args.sort_by, args.sort_by)
    ranked = sorted(stats.items(), key=lambda kv: getattr(kv[1], field), reverse=True)

    if args.json:
        payload = {
            "sort_by": args.sort_by,
            "ranking": [{"strategy": name, **asdict(st)} for name, st in ranked],
        }
        print(json_module.dumps(payload, indent=2))
        return 0

    print()
    print(f"Strategy comparison ({len(ranked)} strategies, ranked by {args.sort_by})")
    print("=" * 92)
    print(
        f"{'#':>2}  {'Strategy':<20} {'Total':>9} {'CAGR':>9} {'Sharpe':>7} "
        f"{'MaxDD':>9} {'DD len':>7} {'Calmar':>7} {'Win%':>6}"
    )
    print("-" * 92)
    for i, (name, st) in enumerate(ranked, 1):
        win = st.positive_periods / st.num_periods
        print(
            f"{i:>2}  {name[:20]:<20} {st.total_return:>8.2%} {st.cagr:>8.2%} "
            f"{st.sharpe_ratio:>7.2f} {st.max_drawdown:>8.2%} {st.max_drawdown_duration:>7d} "
            f"{st.calmar_ratio:>7.2f} {win:>5.1%}"
        )
    print()
    return 0


COMMANDS = {
        "ingest": cmd_ingest,
        "process": cmd_process,
        "analyze": cmd_analyze,
        "backtest": cmd_backtest,
        "status": cmd_status,
        "portfolio": cmd_portfolio,
        "correlation": cmd_correlation,
        "validate": cmd_validate,
        "report": cmd_report,
        "montecarlo": cmd_montecarlo,
        "benchmark": cmd_benchmark,
        "regime": cmd_regime,
        "journal": cmd_journal,
        "seasonality": cmd_seasonality,
        "liquidity": cmd_liquidity,
        "pairs": cmd_pairs,
        "optimize": cmd_optimize,
        "orderflow": cmd_orderflow,
        "factors": cmd_factors,
        "execution": cmd_execution,
        "streaks": cmd_streaks,
        "volatility": cmd_volatility,
        "distribution": cmd_distribution,
        "signal": cmd_signal,
        "health": cmd_health,
        "summary": cmd_summary,
        "exposure": cmd_exposure,
        "risk-metrics": cmd_risk_metrics,
        "var-backtest": cmd_var_backtest,
        "circuitbreaker": cmd_circuitbreaker,
        "ddscale": cmd_ddscale,
        "options": cmd_options,
        "sectors": cmd_sectors,
        "deflated-sharpe": cmd_deflated_sharpe,
        "alpha": cmd_alpha,
        "quality-check": cmd_quality_check,
        "clean": cmd_clean,
        "signal-performance": cmd_signal_performance,
        "hurst": cmd_hurst,
        "meanreversion": cmd_meanreversion,
        "turbulence": cmd_turbulence,
        "changepoint": cmd_changepoint,
        "drawdown": cmd_drawdown,
        "kelly": cmd_kelly,
        "stress": cmd_stress,
        "tail-risk": cmd_tail_risk,
        "concentration": cmd_concentration,
        "indicators": cmd_indicators,
        "turnover": cmd_turnover,
        "attribution": cmd_attribution,
        "lots": cmd_lots,
        "shrinkage": cmd_shrinkage,
        "voltarget": cmd_voltarget,
        "riskparity": cmd_riskparity,
        "corrregime": cmd_corrregime,
        "behavior": cmd_behavior,
        "riskbudget": cmd_riskbudget,
        "fracdiff": cmd_fracdiff,
        "comoments": cmd_comoments,
        "barriers": cmd_barriers,
        "cfvar": cmd_cfvar,
        "decay": cmd_decay,
        "sentiment-strength": cmd_sentiment_strength,
        "leadlag": cmd_leadlag,
        "consistency": cmd_consistency,
        "recovery": cmd_recovery,
        "signal-corr": cmd_signal_corr,
        "rolling": cmd_rolling,
        "bootstrap": cmd_bootstrap,
        "pbo": cmd_pbo,
        "calendar": cmd_calendar,
        "breakeven": cmd_breakeven,
        "impact": cmd_impact,
        "compare": cmd_compare,
        "taildep": cmd_taildep,
        "drift": cmd_drift,
        "rebalance": cmd_rebalance,
        "paper": cmd_paper,
        "sigvalidate": cmd_sigvalidate,
        "stopsweep": cmd_stopsweep,
        "chandelier": cmd_chandelier,
        "supertrend": cmd_supertrend,
        "squeeze": cmd_squeeze,
        "psar": cmd_psar,
        "donchian": cmd_donchian,
        "aroon": cmd_aroon,
        "vortex": cmd_vortex,
        "mfi": cmd_mfi,
        "ichimoku": cmd_ichimoku,
        "cmf": cmd_cmf,
        "chop": cmd_chop,
        "kama": cmd_kama,
        "elder": cmd_elder,
        "pivots": cmd_pivots,
        "sentdiv": cmd_sentdiv,
        "crsi": cmd_crsi,
        "stochrsi": cmd_stochrsi,
        "trix": cmd_trix,
        "uo": cmd_uo,
        "fisher": cmd_fisher,
        "ppo": cmd_ppo,
        "cmo": cmd_cmo,
        "ao": cmd_ao,
        "hma": cmd_hma,
        "coppock": cmd_coppock,
        "kst": cmd_kst,
        "massindex": cmd_massindex,
        "tsi": cmd_tsi,
        "dpo": cmd_dpo,
        "force": cmd_force,
        "emv": cmd_emv,
        "stc": cmd_stc,
        "chaikinosc": cmd_chaikinosc,
        "klinger": cmd_klinger,
        "rvgi": cmd_rvgi,
        "pvt": cmd_pvt,
        "nvi": cmd_nvi,
        "qstick": cmd_qstick,
        "bop": cmd_bop,
        "vhf": cmd_vhf,
        "rwi": cmd_rwi,
        "smi": cmd_smi,
        "mcginley": cmd_mcginley,
        "kroll": cmd_kroll,
        "impulse": cmd_impulse,
        "alligator": cmd_alligator,
        "fractals": cmd_fractals,
        "linreg": cmd_linreg,
        "cog": cmd_cog,
        "rvi": cmd_rvi,
        "chaikin-vol": cmd_chaikin_vol,
        "pgo": cmd_pgo,
        "gapo": cmd_gapo,
        "zlema": cmd_zlema,
        "tema": cmd_tema,
        "wad": cmd_wad,
        "safezone": cmd_safezone,
        "vidya": cmd_vidya,
        "ift-rsi": cmd_ift_rsi,
        "alma": cmd_alma,
        "tii": cmd_tii,
        "heikin-ashi": cmd_heikin_ashi,
        "frama": cmd_frama,
        "demarker": cmd_demarker,
        "laguerre-rsi": cmd_laguerre_rsi,
        "confluence": cmd_confluence,
}


if __name__ == "__main__":
    sys.exit(main())

