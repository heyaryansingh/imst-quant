"""Tests for alma, trend_intensity_index and the alma/tii CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_alma, cmd_tii, create_parser
from imst_quant.utils.technical_indicators import alma, trend_intensity_index


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def test_alma_values():
    df = pl.DataFrame({"close": np.arange(1.0, 21.0)})
    out = alma(df, window=5)["alma"]
    assert out[:4].to_list() == [None] * 4
    # weights sum to 1 and peak near the newest bar -> between SMA (18) and close (20)
    assert 18 < out[-1] < 20
    # huge sigma divisor -> sharp spike at the offset bar
    assert alma(df, window=5, offset=1.0, sigma=1e6)["alma"][-1] == pytest.approx(20.0)
    # centered offset on a line equals the window midpoint
    assert alma(df, window=5, offset=0.5)["alma"][-1] == pytest.approx(18.0)
    assert alma(pl.DataFrame({"close": [5.0] * 10}), window=4)["alma"][-1] == pytest.approx(5.0)
    assert alma(pl.DataFrame({"close": [1.0, 2.0]}), window=5)["alma"].null_count() == 2
    for bad in ({"window": 0}, {"offset": 1.5}, {"sigma": 0}):
        with pytest.raises(ValueError):
            alma(df, **bad)


def test_trend_intensity_index_values():
    up = pl.DataFrame({"close": np.arange(1.0, 41.0)})
    out = trend_intensity_index(up, period=10)["tii"]
    assert out.null_count() == 13 and out[-1] == 100.0  # 10 + 5 - 2 warm-up nulls
    down = pl.DataFrame({"close": np.arange(40.0, 0.0, -1)})
    assert trend_intensity_index(down, period=10)["tii"][-1] == 0.0
    assert trend_intensity_index(pl.DataFrame({"close": [5.0] * 30}), period=10)["tii"][-1] == 50.0
    with pytest.raises(ValueError):
        trend_intensity_index(up, period=1)


def _run(cmd, name, tmp_path, capsys, close, *extra):
    path = tmp_path / "px.parquet"
    pl.DataFrame({"close": close}).write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


def _walk(n=300, seed=0):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))


@pytest.mark.parametrize("cmd,name,title,bad", [
    (cmd_alma, "alma", "ALMA", ["--offset", "2"]),
    (cmd_tii, "tii", "Trend Intensity Index", ["--period", "1"]),
])
def test_commands(cmd, name, title, bad, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _walk(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _walk())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _walk(5))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _walk(), *bad)[0] == 1


def test_signal_semantics(tmp_path, capsys):
    close = np.r_[np.linspace(150, 100, 40), np.linspace(101, 120, 10)]
    res = json.loads(_run(cmd_alma, "alma", tmp_path, capsys, close, "--json")[1])
    assert res["side"] == "above" and res["slope"] == "rising" and res["bars_since_cross"] < 10
    close = np.r_[[100.0] * 40, np.linspace(100, 140, 50)]
    res = json.loads(_run(cmd_tii, "tii", tmp_path, capsys, close, "--period", "20", "--json")[1])
    assert res["zone"] == "strong_up" and res["tii"] == 100.0 and 0 < res["bars_in_zone"] < 50
