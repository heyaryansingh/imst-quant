"""Tests for demarker, laguerre_rsi and the demarker/laguerre-rsi CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_demarker, cmd_laguerre_rsi, create_parser
from imst_quant.utils.technical_indicators import demarker, laguerre_rsi


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def test_demarker_values():
    up = pl.DataFrame({"high": np.arange(2.0, 32.0), "low": np.arange(1.0, 31.0)})
    out = demarker(up, period=5)["demarker"]
    assert out[:5].to_list() == [None] * 5 and out[-1] == 1.0
    down = pl.DataFrame({"high": np.arange(32.0, 2.0, -1), "low": np.arange(31.0, 1.0, -1)})
    assert demarker(down, period=5)["demarker"][-1] == 0.0
    flat = pl.DataFrame({"high": [5.0] * 20, "low": [4.0] * 20})
    assert demarker(flat, period=5)["demarker"][-1] == 0.5  # no movement -> neutral
    # inside bars after a 3-up/2-down mix: 3 / (3 + 2)
    mix = pl.DataFrame({"high": [10.0, 11, 12, 13, 13, 13], "low": [9.0, 9, 9, 9, 8, 7]})
    assert demarker(mix, period=5)["demarker"][-1] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        demarker(up, period=0)


def test_laguerre_rsi_values():
    up = pl.DataFrame({"close": np.arange(1.0, 41.0)})
    out = laguerre_rsi(up)["laguerre_rsi"]
    assert out[0] == 0.5 and out[-1] == pytest.approx(1.0)  # seeded flat, then all stages ordered up
    down = pl.DataFrame({"close": np.arange(40.0, 0.0, -1)})
    assert laguerre_rsi(down)["laguerre_rsi"][-1] == pytest.approx(0.0)
    assert laguerre_rsi(pl.DataFrame({"close": [5.0] * 10}))["laguerre_rsi"].to_list() == [0.5] * 10
    vals = laguerre_rsi(pl.DataFrame({"close": 100 + np.sin(np.arange(200) / 5)}))["laguerre_rsi"]
    assert vals.min() >= 0 and vals.max() <= 1
    assert laguerre_rsi(pl.DataFrame({"close": []}, schema={"close": pl.Float64})).height == 0
    with pytest.raises(ValueError):
        laguerre_rsi(up, gamma=1.0)


def _run(cmd, name, tmp_path, capsys, close, *extra):
    path = tmp_path / "px.parquet"
    close = np.asarray(close, dtype=float)
    pl.DataFrame({"close": close, "high": close * 1.01, "low": close * 0.99}).write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


def _walk(n=300, seed=0):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))


@pytest.mark.parametrize("cmd,name,title,bad", [
    (cmd_demarker, "demarker", "DeMarker", ["--period", "0"]),
    (cmd_laguerre_rsi, "laguerre-rsi", "Laguerre RSI", ["--gamma", "1.5"]),
])
def test_commands(cmd, name, title, bad, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _walk(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _walk())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _walk(5))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _walk(), *bad)[0] == 1


@pytest.mark.parametrize("cmd,name", [(cmd_demarker, "demarker"), (cmd_laguerre_rsi, "laguerre-rsi")])
def test_signal_semantics(cmd, name, tmp_path, capsys):
    # selloff into oversold, then a rebound lifts the oscillator out -> buy
    close = np.r_[np.linspace(150, 100, 40), np.linspace(101, 115, 8)]
    res = json.loads(_run(cmd, name, tmp_path, capsys, close, "--json")[1])
    assert res["last_signal"] == "buy" and res["signal_bars_ago"] < 8
    res = json.loads(_run(cmd, name, tmp_path, capsys, np.linspace(100, 150, 60), "--json")[1])
    assert res["zone"] == "overbought"
