"""Forecast labels must stay inside one asset and line up with the newest features."""

import polars as pl
import pytest

from imst_quant.models.train import _prepare_data, add_direction_target, train_forecaster


def _features():
    # Interleaved by date, the order a multi-asset file often has.
    rows = []
    for i, (up, down) in enumerate(zip([0.01, 0.02, 0.03, 0.04], [-0.01, -0.02, -0.03, -0.04])):
        rows.append({"date": f"2024-01-0{i + 1}", "asset_id": "UP", "return_1d": up})
        rows.append({"date": f"2024-01-0{i + 1}", "asset_id": "DOWN", "return_1d": down})
    return pl.DataFrame(rows)


def test_target_never_crosses_assets():
    out = add_direction_target(_features())
    assert out.filter(pl.col("asset_id") == "UP")["target"].to_list() == [1, 1, 1]
    assert out.filter(pl.col("asset_id") == "DOWN")["target"].to_list() == [0, 0, 0]


def test_nan_next_return_is_not_an_up_day():
    df = pl.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "asset_id": ["A"] * 3,
            "return_1d": [0.01, float("nan"), -0.01],
        }
    )
    assert add_direction_target(df)["target"].to_list() == [0]


def test_window_ends_on_the_labelled_row():
    X, y = _prepare_data(_features(), window=2, feature_cols=["return_1d"])
    assert X.shape == (4, 2, 1)  # 3 labelled rows per asset -> 2 windows each
    # DOWN sorts first: its first window is days 1-2, labelled with day 3.
    assert X[0].flatten().tolist() == pytest.approx([-0.01, -0.02])
    assert y.tolist() == [0, 0, 1, 1]


def test_unknown_model_type_is_rejected(tmp_path):
    df = pl.concat([_features().with_columns(pl.col("date") + f"-{i}") for i in range(5)])
    df.write_parquet(tmp_path / "f.parquet")
    with pytest.raises(ValueError, match="Unknown model_type"):
        train_forecaster(tmp_path / "f.parquet", model_type="lightgbm", window=2, epochs=1)
