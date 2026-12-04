"""Tests for stochastic_momentum_index, mcginley_dynamic and the smi/mcginley CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_mcginley, cmd_smi, create_parser
from imst_quant.utils.technical_indicators import mcginley_dynamic, stochastic_momentum_index


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pl.DataFrame({"high": close * 1.005, "low": close * 0.995, "close": close})


def test_smi_bounds_extremes_and_flat():
    out = stochastic_momentum_index(_ohlc())["smi"].drop_nulls()
    assert out.min() >= -100 and out.max() <= 100
    # close pinned at the high of a rising series -> strongly positive
    c = np.arange(40, dtype=float) + 100
    rising = pl.DataFrame({"high": c, "low": c - 1, "close": c})
    assert stochastic_momentum_index(rising)["smi"][-1] > 40
    flat = pl.DataFrame({"high": [5.0] * 20, "low": [5.0] * 20, "close": [5.0] * 20})
    assert stochastic_momentum_index(flat)["smi"][-1] == 0.0
    with pytest.raises(ValueError):
        stochastic_momentum_index(flat, smooth2=0)


def test_mcginley_tracks_and_reacts_faster_to_drops():
    flat = pl.DataFrame({"close": [10.0] * 5})
    assert mcginley_dynamic(flat)["mcginley"].to_list() == [10.0] * 5
    up = mcginley_dynamic(pl.DataFrame({"close": [100.0, 110.0]}), period=10)["mcginley"][-1]
    down = mcginley_dynamic(pl.DataFrame({"close": [100.0, 90.0]}), period=10)["mcginley"][-1]
    assert 100 - down > up - 100 > 0  # chases the selloff harder
    with pytest.raises(ValueError):
        mcginley_dynamic(flat, period=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_smi, "smi", "Stochastic Momentum Index"),
    (cmd_mcginley, "mcginley", "McGinley Dynamic"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlc(5))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _ohlc(), "--period", "0")[0] == 1


def test_signal_semantics(tmp_path, capsys):
    up = _ohlc(drift=0.01, seed=2)
    res = json.loads(_run(cmd_mcginley, "mcginley", tmp_path, capsys, up, "--json")[1])
    assert res["price_side"] == "above" and res["slope"] == "up" and res["distance_pct"] > 0
    down = _ohlc(drift=-0.01, seed=2)
    res = json.loads(_run(cmd_smi, "smi", tmp_path, capsys, down, "--json")[1])
    assert res["smi"] < 0
    assert _run(cmd_smi, "smi", tmp_path, capsys, down, "--level", "0")[0] == 1
