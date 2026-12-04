"""Tests for relative_volatility_index, chaikin_volatility and the rvi/chaikin-vol CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_chaikin_vol, cmd_rvi, create_parser
from imst_quant.utils.technical_indicators import chaikin_volatility, relative_volatility_index


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pl.DataFrame({"high": close * 1.005, "low": close * 0.995, "close": close})


def test_rvi_bounds_and_direction():
    up = relative_volatility_index(pl.DataFrame({"close": np.arange(1.0, 40.0)}), std_period=5)
    assert up["rvi"][:4].null_count() == 4 and up["rvi"][-1] == pytest.approx(100.0)
    down = relative_volatility_index(pl.DataFrame({"close": np.arange(40.0, 1.0, -1)}), std_period=5)
    assert down["rvi"][-1] == pytest.approx(0.0)
    flat = relative_volatility_index(pl.DataFrame({"close": [5.0] * 20}))
    assert flat["rvi"].drop_nulls().to_list() == [50.0] * 11
    rnd = relative_volatility_index(_ohlc())["rvi"].drop_nulls()
    assert rnd.min() >= 0 and rnd.max() <= 100
    with pytest.raises(ValueError):
        relative_volatility_index(flat, std_period=1)


def test_chaikin_vol_range_expansion():
    df = pl.DataFrame({"high": [2.0] * 5 + [4.0] * 5, "low": [1.0] * 10})
    out = chaikin_volatility(df, ema_period=1, roc_period=5)
    assert out["chaikin_vol"].to_list() == [None] * 5 + [200.0] * 5
    zero = pl.DataFrame({"high": [1.0] * 12, "low": [1.0] * 12})
    assert chaikin_volatility(zero)["chaikin_vol"].null_count() == 12
    with pytest.raises(ValueError):
        chaikin_volatility(df, roc_period=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_rvi, "rvi", "Relative Volatility Index"),
    (cmd_chaikin_vol, "chaikin-vol", "Chaikin Volatility"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlc(5))[0] == 1  # too short


def test_signal_semantics(tmp_path, capsys):
    res = json.loads(_run(cmd_rvi, "rvi", tmp_path, capsys, _ohlc(drift=0.01, seed=4), "--json")[1])
    assert res["confirms"] == "long" and res["zone"] == "high"
    assert _run(cmd_rvi, "rvi", tmp_path, capsys, _ohlc(), "--std-period", "1")[0] == 1
    # ranges quadruple on the last 10 bars -> expanding spike at the top percentile
    c = np.full(80, 100.0)
    w = np.r_[np.full(70, 0.5), np.full(10, 2.0)]
    df = pl.DataFrame({"high": c + w, "low": c - w})
    res = json.loads(_run(cmd_chaikin_vol, "chaikin-vol", tmp_path, capsys, df, "--json")[1])
    assert res["regime"] == "expanding" and res["spike"] and res["percentile"] == 1.0
