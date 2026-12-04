"""Tests for vertical_horizontal_filter, random_walk_index and the vhf/rwi CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_rwi, cmd_vhf, create_parser
from imst_quant.utils.technical_indicators import random_walk_index, vertical_horizontal_filter


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pl.DataFrame({"high": close * 1.005, "low": close * 0.995, "close": close})


def test_vhf_straight_line_vs_chop():
    line = pl.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]})
    assert vertical_horizontal_filter(line, period=3)["vhf"].to_list() == [None, None, None, 1.0]
    chop = pl.DataFrame({"close": [1.0, 2.0] * 10})
    assert vertical_horizontal_filter(chop, period=10)["vhf"][-1] == pytest.approx(0.1)
    flat = pl.DataFrame({"close": [5.0] * 6})
    assert vertical_horizontal_filter(flat, period=3)["vhf"][-1] == 0.0
    with pytest.raises(ValueError):
        vertical_horizontal_filter(line, period=1)


def test_rwi_uptrend_beats_random_walk():
    n = 30
    up = pl.DataFrame({"high": np.arange(n) + 1.0, "low": np.arange(n, dtype=float),
                       "close": np.arange(n) + 0.5})
    out = random_walk_index(up, period=5)
    assert out["rwi_high"][:5].null_count() == 5
    assert out["rwi_high"][-1] > 1 > out["rwi_low"][-1]
    with pytest.raises(ValueError):
        random_walk_index(up, period=1)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_vhf, "vhf", "Vertical Horizontal Filter"),
    (cmd_rwi, "rwi", "Random Walk Index"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlc(5))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _ohlc(), "--period", "1")[0] == 1


def test_signal_semantics(tmp_path, capsys):
    # steady drift -> trending, uptrend; descending -> downtrend
    up = _ohlc(drift=0.01, seed=1)
    res = json.loads(_run(cmd_vhf, "vhf", tmp_path, capsys, up, "--json")[1])
    assert res["regime"] == "trending" and res["direction"] == "up"
    assert 0 < res["percentile"] <= 1
    res = json.loads(_run(cmd_rwi, "rwi", tmp_path, capsys, up, "--json")[1])
    assert res["trend"] == "uptrend"
    res = json.loads(_run(cmd_rwi, "rwi", tmp_path, capsys, _ohlc(drift=-0.01, seed=1), "--json")[1])
    assert res["trend"] == "downtrend"
