"""Tests for qstick, balance_of_power and the qstick/bop CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_bop, cmd_qstick, create_parser
from imst_quant.utils.technical_indicators import balance_of_power, qstick


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlcv(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.003, n))
    return pl.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.005,
                         "low": np.minimum(open_, close) * 0.995, "close": close})


def test_qstick_is_sma_of_body():
    df = pl.DataFrame({"open": [1.0, 2.0, 3.0, 4.0], "close": [2.0, 2.0, 2.0, 2.0]})
    assert qstick(df, period=2)["qstick"].to_list() == [None, 0.5, -0.5, -1.5]
    with pytest.raises(ValueError):
        qstick(df, period=0)


def test_bop_math_and_zero_range():
    df = pl.DataFrame({"open": [1.0, 2.0, 2.0], "high": [3.0, 3.0, 2.0],
                       "low": [1.0, 1.0, 2.0], "close": [2.0, 1.0, 2.0]})  # +0.5, -0.5, zero-range
    out = balance_of_power(df, period=2)
    assert out["bop_raw"].to_list() == [0.5, -0.5, 0.0]
    assert out["bop"].to_list() == [None, 0.0, -0.25]
    with pytest.raises(ValueError):
        balance_of_power(df, period=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_qstick, "qstick", "Qstick"),
    (cmd_bop, "bop", "Balance of Power"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlcv(5))[0] == 1  # too short


def test_command_validation_and_signal_semantics(tmp_path, capsys):
    assert _run(cmd_qstick, "qstick", tmp_path, capsys, _ohlcv(), "--period", "0")[0] == 1
    assert _run(cmd_bop, "bop", tmp_path, capsys, _ohlcv(), "--period", "0")[0] == 1
    # 20 bearish bodies then 10 bullish ones -> bulls in control for exactly 10 bars (period 1)
    n = 30
    bull = np.arange(n) >= 20
    open_ = np.full(n, 100.0)
    df = pl.DataFrame({"open": open_, "high": open_ + 1.0, "low": open_ - 1.0,
                       "close": np.where(bull, 100.5, 99.5)})
    res = json.loads(_run(cmd_bop, "bop", tmp_path, capsys, df, "--period", "1", "--json")[1])
    assert res["control"] == "bulls" and res["control_streak"] == 10
    res = json.loads(_run(cmd_qstick, "qstick", tmp_path, capsys, df, "--period", "1", "--json")[1])
    assert res["last_zero_cross"] == "up" and res["bars_since_zero_cross"] == 9
    assert res["sign_streak"] == 10
