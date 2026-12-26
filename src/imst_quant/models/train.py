"""Training and prediction for forecasters (FORE-04, FORE-05)."""

from pathlib import Path
from typing import List, Literal

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .cnn import CNNClassifier
from .lstm import LSTMClassifier
from .transformer import TransformerClassifier

FEATURE_COLS = [
    "return_1d",
    "return_5d",
    "volatility_30d",
    "related_return_1",
    "related_return_2",
    "related_return_3",
    "sentiment_index",
    "post_count",
]


def add_direction_target(df: pl.DataFrame) -> pl.DataFrame:
    """Add ``target``: 1 when the asset's next row has a positive return.

    A feature row's own ``return_1d`` is already known on its date, so the next
    row holds the first return a forecast can earn. The shift is per asset: a
    plain shift labels each asset's last row with another asset's return.
    Rows with no known next return (the latest per asset, bad data) are dropped.
    """
    return (
        df.sort(["asset_id", "date"])
        .with_columns(
            (
                pl.col("return_1d").cast(pl.Float64).fill_nan(None).shift(-1).over("asset_id")
                > 0
            )
            .cast(pl.Int64)
            .alias("target")
        )
        .drop_nulls("target")
    )


def _feature_matrix(df: pl.DataFrame, cols: List[str]) -> np.ndarray:
    return df.select(
        pl.col(c).cast(pl.Float64).fill_nan(None).fill_null(0.0) for c in cols
    ).to_numpy()


def _prepare_data(
    df: pl.DataFrame,
    window: int = 5,
    feature_cols: List[str] | None = None,
) -> tuple:
    cols = feature_cols or [c for c in FEATURE_COLS if c in df.columns]
    if not cols:
        cols = ["return_1d", "volatility_30d", "sentiment_index"]
    df = add_direction_target(df)
    X, y = [], []
    for adf in df.partition_by("asset_id", maintain_order=True):
        vals = _feature_matrix(adf, cols)
        tgt = adf["target"].to_numpy()
        # The window ends on the row being labelled, so the newest features
        # are used and the forecast is for the very next return.
        for i in range(window - 1, len(vals)):
            X.append(vals[i - window + 1 : i + 1])
            y.append(tgt[i])
    if not X:
        return None, None
    return (
        torch.tensor(np.stack(X), dtype=torch.float32),
        torch.tensor(np.array(y), dtype=torch.long),
    )


def train_forecaster(
    features_path: Path,
    model_type: Literal["lstm", "cnn", "transformer"] = "lstm",
    output_path: Path | None = None,
    window: int = 5,
    epochs: int = 20,
    lr: float = 0.001,
    train_end: str | None = None,
) -> nn.Module:
    """Train forecaster on gold features dated before ``train_end`` (default: all)."""
    df = pl.read_parquet(features_path)
    if train_end is not None:
        df = df.filter(pl.col("date") < pl.lit(train_end))
    X, y = _prepare_data(df, window=window)
    if X is None or len(X) < 10:
        raise ValueError("Insufficient data")
    dim = X.shape[2]
    if model_type == "lstm":
        model = LSTMClassifier(input_dim=dim)
    elif model_type == "cnn":
        model = CNNClassifier(input_dim=dim)
    elif model_type == "transformer":
        model = TransformerClassifier(input_dim=dim)
    else:
        raise ValueError(
            f"Unknown model_type {model_type!r}: use lstm, cnn or transformer "
            "(LightGBM is trained by lightgbm_model.train_lightgbm)"
        )
    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=32,
        shuffle=True,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            opt.step()
    model.eval()
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), output_path)
    return model


def predict(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    """Predict class probabilities."""
    model.eval()
    with torch.no_grad():
        logits = model(X)
        return torch.softmax(logits, dim=-1)
