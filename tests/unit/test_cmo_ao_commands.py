"""Tests for chande_momentum, awesome_oscillator and the cmo/ao CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_ao, cmd_cmo, create_parser
from imst_quant.utils.technical_indicators import awesome_oscillator, chande_momentum


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    spread = close * rng.uniform(0.002, 0.01, n)
    return pl.DataFrame({"high": close + spread, "low": close - spread, "close": close})


def test_cmo_bounds_trend_and_flat():
    vals = chande_momentum(_ohlc())["cmo"].drop_nulls()
    assert vals.min() >= -100 and vals.max() <= 100
    assert chande_momentum(_ohlc(drift=0.01))["cmo"][-1] > 50
    assert chande_momentum(_ohlc(drift=-0.01))["cmo"][-1] < -50
    flat = pl.DataFrame({"close": [5.0] * 20})
    assert chande_momentum(flat)["cmo"][-1] == 0.0
    with pytest.raises(ValueError):
        chande_momentum(flat, period=0)


def test_ao_sign_follows_trend_and_delta():
    up = awesome_oscillator(_ohlc(drift=0.01))
    assert up["ao"][-1] > 0
    assert awesome_oscillator(_ohlc(drift=-0.01))["ao"][-1] < 0
    np.testing.assert_allclose(up["ao_delta"][-1], up["ao"][-1] - up["ao"][-2])
    with pytest.raises(ValueError):
        awesome_oscillator(_ohlc(), fast=34, slow=5)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_cmo, "cmo", "Chande Momentum Oscillator"),
    (cmd_ao, "ao", "Awesome Oscillator"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc(), "--json")
    res = json.loads(out)
    assert code == 0 and res["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlc(5))[0] == 1  # too short


def test_command_validation_and_zone(tmp_path, capsys):
    assert _run(cmd_cmo, "cmo", tmp_path, capsys, _ohlc(), "--level", "0")[0] == 1
    assert _run(cmd_ao, "ao", tmp_path, capsys, _ohlc(), "--fast", "40")[0] == 1
    res = json.loads(_run(cmd_cmo, "cmo", tmp_path, capsys, _ohlc(drift=0.01), "--json")[1])
    assert res["zone"] == "overbought" and res["bars_in_zone"] >= 1
    res = json.loads(_run(cmd_ao, "ao", tmp_path, capsys, _ohlc(drift=0.01), "--json")[1])
    assert res["momentum"] == "bullish" and res["color_streak"] >= 1


def test_ao_bullish_saucer(tmp_path, capsys):
    # steady rise, short dip in momentum (2 red bars), then resume -> bullish saucer
    mid = list(np.linspace(100, 140, 60)) + [140.2, 140.3, 145.0]
    df = pl.DataFrame({"high": [m + 0.5 for m in mid], "low": [m - 0.5 for m in mid]})
    out = awesome_oscillator(df)["ao_delta"].to_list()
    assert out[-3] < 0 and out[-2] < 0 and out[-1] > 0
    res = json.loads(_run(cmd_ao, "ao", tmp_path, capsys, df, "--json")[1])
    assert res["saucer"] == "bullish" and res["bar_color"] == "green"
