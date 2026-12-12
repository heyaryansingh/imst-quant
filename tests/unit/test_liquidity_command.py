"""Tests for the `liquidity` CLI command."""

import json
import math

import polars as pl

from imst_quant.cli import cmd_liquidity, create_parser


def _run(tmp_path, capsys, df, *extra):
    path = tmp_path / "features.parquet"
    df.write_parquet(path)
    args = create_parser().parse_args(["liquidity", "--features", str(path), "--json", *extra])
    code = cmd_liquidity(args)
    return code, capsys.readouterr().out


def test_single_row_with_order_size(tmp_path, capsys):
    df = pl.DataFrame({"asset_id": ["A"], "close": [10.0], "volume": [100.0], "return_1d": [0.01]})
    code, out = _run(tmp_path, capsys, df, "--order-size", "10")
    assert code == 0
    assert json.loads(out)["market_impact"]["volatility"] == 0.02


def test_nan_values_ignored(tmp_path, capsys):
    nan = float("nan")
    df = pl.DataFrame({
        "asset_id": ["A"] * 5,
        "close": [10.0] * 5,
        "volume": [100.0, nan, 100.0, 100.0, 100.0],
        "return_1d": [0.01, nan, -0.01, 0.02, -0.02],
    })
    code, out = _run(tmp_path, capsys, df, "--order-size", "10")
    assert code == 0
    payload = json.loads(out)
    assert payload["avg_daily_volume"] == 100.0
    assert not math.isnan(payload["market_impact"]["volatility"])


def test_asset_without_id_column_errors(tmp_path, capsys):
    df = pl.DataFrame({"close": [10.0] * 5, "volume": [100.0] * 5})
    code, out = _run(tmp_path, capsys, df, "--asset", "A")
    assert code == 1
    assert "asset" in out.lower()


def test_high_low_spread_reported_per_asset(tmp_path, capsys):
    # Flat bars carry no spread.
    df = pl.DataFrame({
        "asset_id": ["A"] * 3 + ["B"] * 3,
        "high": [10.0] * 3 + [100.0] * 3,
        "low": [10.0] * 3 + [100.0] * 3,
        "close": [10.0] * 3 + [100.0] * 3,
        "volume": [100.0] * 6,
        "return_1d": [0.0] * 6,
    })
    code, out = _run(tmp_path, capsys, df)
    assert code == 0
    assert json.loads(out)["high_low_spread_estimate"] == 0.0


def test_high_low_spread_null_without_ohlc(tmp_path, capsys):
    df = pl.DataFrame({"close": [10.0] * 5, "volume": [100.0] * 5})
    code, out = _run(tmp_path, capsys, df)
    assert code == 0
    assert json.loads(out)["high_low_spread_estimate"] is None
