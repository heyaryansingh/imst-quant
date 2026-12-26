"""Train on the past, forecast the held-out future (input for run_backtest)."""

import math
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .lightgbm_model import train_lightgbm
from .train import FEATURE_COLS, _feature_matrix, predict, train_forecaster


def out_of_sample_predictions(
    features_path: Path,
    model_type: str = "lstm",
    window: int = 5,
    epochs: int = 20,
    test_fraction: float = 0.3,
    model_path: Path | None = None,
) -> pl.DataFrame:
    """Forecast the last ``test_fraction`` of dates with a model that never saw them.

    The split is by date, shared by all assets, so no asset's future can inform
    another's forecast. Early test windows may reach back into the training
    period for features, which were known at the time.

    Args:
        features_path: Gold features parquet (date, asset_id, return_1d, ...).
        model_type: lstm, cnn, transformer or lightgbm.
        window: Lookback rows per forecast (ignored by lightgbm).
        epochs: Training epochs (ignored by lightgbm).
        test_fraction: Share of dates held out, in (0, 1).
        model_path: Optional path for the trained model.

    Returns:
        DataFrame with columns date, asset_id, prob_up.
    """
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be between 0 and 1, got {test_fraction}")

    df = pl.read_parquet(features_path).sort(["asset_id", "date"])
    dates = df["date"].unique().sort()
    split = len(dates) - math.ceil(len(dates) * test_fraction)
    if split < 2:
        raise ValueError(f"Insufficient data: only {len(dates)} dates")
    test_start = dates[split]
    cols = [c for c in FEATURE_COLS if c in df.columns]

    if model_type == "lightgbm":
        model = train_lightgbm(
            features_path, output_path=model_path, feature_cols=cols, train_end=test_start
        )
        if model is None:
            raise RuntimeError("lightgbm is not installed")
        test = df.filter(pl.col("date") >= test_start)
        classes = list(model.classes_)
        proba = model.predict_proba(_feature_matrix(test, cols))
        # A training period with only down days never learns an "up" class.
        prob_up = proba[:, classes.index(1)] if 1 in classes else np.zeros(test.height)
        return test.select("date", "asset_id").with_columns(pl.Series("prob_up", prob_up))

    model = train_forecaster(
        features_path,
        model_type=model_type,
        output_path=model_path,
        window=window,
        epochs=epochs,
        train_end=test_start,
    )
    keys, windows = [], []
    for adf in df.partition_by("asset_id", maintain_order=True):
        values = _feature_matrix(adf, cols)
        for i, (day, asset) in enumerate(adf.select("date", "asset_id").iter_rows()):
            if day >= test_start and i >= window - 1:
                keys.append({"date": day, "asset_id": asset})
                windows.append(values[i - window + 1 : i + 1])
    if not windows:
        raise ValueError(f"Insufficient data: no {window}-row window in the test period")
    probs = predict(model, torch.tensor(np.stack(windows), dtype=torch.float32))
    return pl.DataFrame(keys).with_columns(
        pl.Series("prob_up", probs[:, 1].numpy().astype(np.float64))
    )


def average_predictions(paths: list[Path]) -> pl.DataFrame:
    """Average prob_up over forecast files, on the dates and assets all of them cover."""
    return (
        pl.concat([pl.read_parquet(p).select("date", "asset_id", "prob_up") for p in paths])
        .group_by("date", "asset_id")
        .agg(pl.col("prob_up").mean(), pl.len().alias("_n"))
        .filter(pl.col("_n") == len(paths))
        .drop("_n")
        .sort("asset_id", "date")
    )
