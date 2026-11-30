"""Tests for force_index, ease_of_movement and the force/emv CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_emv, cmd_force, create_parser
from imst_quant.utils.technical_indicators import ease_of_movement, force_index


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


def test_force_index_sign():
    assert force_index(_ohlcv(drift=0.01))["fi_long"][-1] > 0
    assert force_index(_ohlcv(drift=-0.01))["fi_long"][-1] < 0
    with pytest.raises(ValueError):
        force_index(_ohlcv(), short=0)


def test_emv_sign_and_zero_volume():
    assert ease_of_movement(_ohlcv(drift=0.01))["emv_sma"][-1] > 0
    df = pl.DataFrame({"high": [2.0, 3, 4], "low": [1.0, 2, 3], "volume": [0.0, 0, 0]})
    assert ease_of_movement(df, period=1)["emv"].to_list() == [None, 0.0, 0.0]
    with pytest.raises(ValueError):
        ease_of_movement(df, scale=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_force, "force", "Elder Force Index"),
    (cmd_emv, "emv", "Ease of Movement"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlcv(5))[0] == 1  # too short


def test_command_validation_and_setup(tmp_path, capsys):
    assert _run(cmd_force, "force", tmp_path, capsys, _ohlcv(), "--short", "13")[0] == 1
    assert _run(cmd_emv, "emv", tmp_path, capsys, _ohlcv(), "--period", "0")[0] == 1
    # steady uptrend then a one-bar dip on higher volume -> buy setup
    close = list(100 + 0.5 * np.arange(100)) + [149.0]
    df = pl.DataFrame({"close": close, "volume": [1e5] * 100 + [1.5e5]})
    res = json.loads(_run(cmd_force, "force", tmp_path, capsys, df, "--json")[1])
    assert res["trend"] == "up" and res["setup"] == "buy" and res["control"] == "bulls"
    res = json.loads(_run(cmd_emv, "emv", tmp_path, capsys, _ohlcv(drift=0.01), "--json")[1])
    assert res["regime"] in {"easy_up", "heavy"}
