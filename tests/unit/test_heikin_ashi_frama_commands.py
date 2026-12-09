"""Tests for heikin_ashi, frama and the heikin-ashi/frama CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_frama, cmd_heikin_ashi, create_parser
from imst_quant.utils.technical_indicators import frama, heikin_ashi


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(close):
    close = np.asarray(close, dtype=float)
    return pl.DataFrame({"open": close - 0.2, "high": close + 0.5, "low": close - 0.5, "close": close})


def test_heikin_ashi_values():
    df = pl.DataFrame({"open": [10.0, 11.0], "high": [12.0, 13.0], "low": [9.0, 10.0], "close": [11.0, 12.0]})
    ha = heikin_ashi(df)
    assert ha["ha_close"].to_list() == [10.5, 11.5]
    assert ha["ha_open"].to_list() == [10.5, 10.5]
    assert ha["ha_high"].to_list() == [12.0, 13.0] and ha["ha_low"].to_list() == [9.0, 10.0]


def test_frama_trend_vs_noise():
    trend = frama(_ohlc(np.arange(1.0, 61.0)), period=16)
    assert trend["frama"][:15].to_list() == [None] * 15
    # straight line: dim ~1, alpha ~1 -> hugs price
    assert trend["frama_dim"][-1] == pytest.approx(1.0, abs=0.1)
    assert trend["frama"][-1] == pytest.approx(60.0, abs=1.0)
    noise = frama(_ohlc(100 + np.tile([0.0, 3.0], 30)), period=16)
    assert noise["frama_dim"][-1] > 1.6 and noise["frama_alpha"][-1] < 0.1
    with pytest.raises(ValueError):
        frama(_ohlc(np.arange(1.0, 30.0)), period=15)


def test_commands(tmp_path, capsys):
    path = tmp_path / "px.parquet"
    _ohlc(np.r_[np.linspace(100, 80, 30), np.linspace(80, 110, 30)]).write_parquet(path)
    p = create_parser()

    assert cmd_heikin_ashi(p.parse_args(["heikin-ashi", "--data", str(path), "--json"])) == 0
    ha = json.loads(capsys.readouterr().out)
    assert ha["color"] == "green" and ha["streak"] >= 20 and ha["bars_since_flip"] == ha["streak"] - 1
    assert cmd_heikin_ashi(p.parse_args(["heikin-ashi", "--data", str(path)])) == 0
    assert "Color streak" in capsys.readouterr().out

    assert cmd_frama(p.parse_args(["frama", "--data", str(path), "--json"])) == 0
    fr = json.loads(capsys.readouterr().out)
    # straight-line rally: alpha hits 1 so FRAMA sits on the close
    assert fr["side"] == "at" and fr["slope"] == "rising" and fr["regime"] == "trending"
    assert fr["alpha"] == pytest.approx(1.0)
    assert cmd_frama(p.parse_args(["frama", "--data", str(path), "--period", "7"])) == 1
    assert cmd_frama(p.parse_args(["frama", "--data", str(tmp_path / "missing.parquet")])) == 1
