"""Tests for schaff_trend_cycle, chaikin_oscillator and the stc/chaikinosc CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_chaikinosc, cmd_stc, create_parser
from imst_quant.utils.technical_indicators import chaikin_oscillator, schaff_trend_cycle


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlcv(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pl.DataFrame({"high": close * 1.005, "low": close * 0.995, "close": close,
                         "volume": rng.uniform(1e5, 2e5, n)})


def test_stc_bounds_and_trend():
    vals = schaff_trend_cycle(_ohlcv())["stc"].drop_nulls().to_numpy()
    assert vals.min() >= 0 and vals.max() <= 100
    assert schaff_trend_cycle(_ohlcv(drift=0.01))["stc"][-1] > 50
    with pytest.raises(ValueError):
        schaff_trend_cycle(_ohlcv(), cycle=1)


def test_chaikin_osc_accumulation():
    # closes pinned at the high -> A/D rises every bar
    df = pl.DataFrame({"high": [2.0] * 30, "low": [1.0] * 30, "close": [2.0] * 30,
                       "volume": [float(i) for i in range(1, 31)]})
    out = chaikin_oscillator(df)
    assert out["chaikin_osc"][-1] > 0
    flat = df.with_columns(pl.col("high").alias("low"))  # zero-range bars: no flow
    assert chaikin_oscillator(flat)["adl"].to_list() == [0.0] * 30
    with pytest.raises(ValueError):
        chaikin_oscillator(df, fast=10, slow=3)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_stc, "stc", "Schaff Trend Cycle"),
    (cmd_chaikinosc, "chaikinosc", "Chaikin Oscillator"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlcv(5))[0] == 1  # too short


def test_command_validation_and_divergence(tmp_path, capsys):
    assert _run(cmd_stc, "stc", tmp_path, capsys, _ohlcv(), "--cycle", "1")[0] == 1
    assert _run(cmd_chaikinosc, "chaikinosc", tmp_path, capsys, _ohlcv(), "--fast", "10")[0] == 1
    # price rising while every close sits at the bar low -> bearish divergence
    n = 60
    close = 100 + 0.2 * np.arange(n)
    df = pl.DataFrame({"high": close + 1, "low": close, "close": close, "volume": [1e5] * n})
    res = json.loads(_run(cmd_chaikinosc, "chaikinosc", tmp_path, capsys, df, "--json")[1])
    assert res["divergence"] == "bearish"
