"""Tests for price_volume_trend, volume_indices and the pvt/nvi CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_nvi, cmd_pvt, create_parser
from imst_quant.utils.technical_indicators import price_volume_trend, volume_indices


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlcv(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pl.DataFrame({"close": close, "volume": rng.uniform(1e5, 2e5, n)})


def test_pvt_weights_volume_by_return():
    df = pl.DataFrame({"close": [100.0, 101.0, 100.0], "volume": [5.0, 100.0, 200.0]})
    pvt = price_volume_trend(df)["pvt"].to_list()
    assert pvt[0] == 0.0
    assert pvt[1] == pytest.approx(1.0)
    assert pvt[2] == pytest.approx(1.0 + 200 * (100 / 101 - 1))


def test_volume_indices_split_by_volume_direction():
    df = pl.DataFrame({"close": [100.0, 110.0, 121.0, 108.9], "volume": [5.0, 3.0, 4.0, 4.0]})
    out = volume_indices(df, signal=2)
    assert out["nvi"].to_list() == pytest.approx([1000.0, 1100.0, 1100.0, 1100.0])
    assert out["pvi"].to_list() == pytest.approx([1000.0, 1000.0, 1100.0, 1100.0])  # equal volume moves neither
    assert out["nvi_signal"][0] == 1000.0
    with pytest.raises(ValueError):
        volume_indices(df, signal=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_pvt, "pvt", "Price Volume Trend"),
    (cmd_nvi, "nvi", "Negative/Positive Volume Index"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlcv())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlcv(1))[0] == 1  # too short


def test_command_validation_and_signal_semantics(tmp_path, capsys):
    assert _run(cmd_pvt, "pvt", tmp_path, capsys, _ohlcv(), "--lookback", "0")[0] == 1
    assert _run(cmd_nvi, "nvi", tmp_path, capsys, _ohlcv(), "--signal", "0")[0] == 1
    # price grinds up on thin volume but drops on heavy volume -> bearish PVT divergence
    n = 60
    rets = np.where(np.arange(n) % 2 == 0, 0.01, -0.005)
    df = pl.DataFrame({"close": 100 * np.cumprod(1 + rets),
                       "volume": np.where(rets > 0, 1.0, 100.0)})
    res = json.loads(_run(cmd_pvt, "pvt", tmp_path, capsys, df, "--json")[1])
    assert res["divergence"] == "bearish" and res["slope_per_bar"] < 0
    # price rises while volume shrinks every bar -> NVI climbs above its EMA
    df = pl.DataFrame({"close": 100 * 1.01 ** np.arange(300), "volume": np.linspace(1e6, 1e5, 300)})
    res = json.loads(_run(cmd_nvi, "nvi", tmp_path, capsys, df, "--json")[1])
    assert res["smart_money"] == "bullish" and res["crowd"] == "neutral"
