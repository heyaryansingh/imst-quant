"""Tests for klinger_oscillator, relative_vigor_index and the klinger/rvgi CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_klinger, cmd_rvgi, create_parser
from imst_quant.utils.technical_indicators import klinger_oscillator, relative_vigor_index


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
                         "low": np.minimum(open_, close) * 0.995, "close": close,
                         "volume": rng.uniform(1e5, 2e5, n)})


def test_klinger_signs_volume_by_trend():
    up = pl.DataFrame({"high": np.arange(2.0, 82.0), "low": np.arange(1.0, 81.0),
                       "close": np.arange(1.5, 81.5), "volume": [10.0] * 80})
    out = klinger_oscillator(up)
    assert out["kvo"][0] == 0.0 and out["kvo"][-1] > 0 and out["kvo_signal"].null_count() == 0
    down = up.with_columns(-pl.col(c) for c in ("high", "low", "close"))
    assert klinger_oscillator(down)["kvo"][-1] < 0
    with pytest.raises(ValueError):
        klinger_oscillator(up, fast=55, slow=34)


def test_rvgi_math_and_zero_range():
    df = pl.DataFrame({"open": [1.0] * 12, "high": [3.0] * 12, "low": [1.0] * 12, "close": [2.0] * 12})
    out = relative_vigor_index(df, period=4)
    assert out["rvgi"][-1] == pytest.approx(0.5) and out["rvgi_signal"][-1] == pytest.approx(0.5)
    assert out["rvgi"].null_count() == 6 and out["rvgi_signal"].null_count() == 9
    flat = pl.DataFrame({"open": [2.0] * 12, "high": [2.0] * 12, "low": [2.0] * 12, "close": [2.0] * 12})
    assert relative_vigor_index(flat, period=4)["rvgi"].drop_nulls().to_list() == [0.0] * 6
    with pytest.raises(ValueError):
        relative_vigor_index(df, period=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_klinger, "klinger", "Klinger Volume Oscillator"),
    (cmd_rvgi, "rvgi", "Relative Vigor Index"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlcv(5))[0] == 1  # too short


def test_command_validation_and_signal_semantics(tmp_path, capsys):
    assert _run(cmd_klinger, "klinger", tmp_path, capsys, _ohlcv(), "--fast", "60")[0] == 1
    assert _run(cmd_rvgi, "rvgi", tmp_path, capsys, _ohlcv(), "--period", "0")[0] == 1
    # every bar opens at its low and closes at its high -> bullish vigor
    n = 60
    close = 100 + 0.2 * np.arange(n)
    df = pl.DataFrame({"open": close - 1, "high": close, "low": close - 1, "close": close})
    res = json.loads(_run(cmd_rvgi, "rvgi", tmp_path, capsys, df, "--json")[1])
    assert res["zone"] == "bullish" and res["rvgi"] == pytest.approx(1.0)
