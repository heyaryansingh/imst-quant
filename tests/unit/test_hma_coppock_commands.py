"""Tests for hull_ma, coppock_curve and the hma/coppock CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_coppock, cmd_hma, create_parser
from imst_quant.utils.technical_indicators import _wma, coppock_curve, hull_ma


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _close(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))})


def test_wma_weights_and_warmup():
    out = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}).select(_wma(pl.col("x"), 3).alias("w"))["w"]
    assert out.to_list()[:2] == [None, None]
    assert out[2] == pytest.approx((1 + 4 + 9) / 6) and out[3] == pytest.approx((2 + 6 + 12) / 6)


def test_hma_lags_less_than_sma():
    x = np.arange(100.0)
    hma = hull_ma(pl.DataFrame({"close": x}), period=16)["hma"][-1]
    assert abs(hma - x[-1]) < abs(x[-16:].mean() - x[-1]) / 5   # SMA lags 7.5, HMA ~0.7
    assert hull_ma(_close(drift=0.01))["hma_slope"][-1] > 0
    with pytest.raises(ValueError):
        hull_ma(_close(), period=1)


def test_coppock_sign_and_flat():
    assert coppock_curve(_close(drift=0.01))["coppock"][-1] > 0
    assert coppock_curve(_close(drift=-0.01))["coppock"][-1] < 0
    assert coppock_curve(pl.DataFrame({"close": [7.0] * 40}))["coppock"][-1] == 0.0
    with pytest.raises(ValueError):
        coppock_curve(_close(), wma_period=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_hma, "hma", "Hull Moving Average"),
    (cmd_coppock, "coppock", "Coppock Curve"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _close(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _close())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _close(5))[0] == 1  # too short


def test_command_validation_and_signals(tmp_path, capsys):
    assert _run(cmd_hma, "hma", tmp_path, capsys, _close(), "--period", "1")[0] == 1
    assert _run(cmd_coppock, "coppock", tmp_path, capsys, _close(), "--wma", "0")[0] == 1
    res = json.loads(_run(cmd_hma, "hma", tmp_path, capsys, _close(drift=0.01), "--json")[1])
    assert res["trend"] == "up" and res["close_vs_hma_pct"] is not None
    # decline then recovery: curve bottoms below zero -> buy turn is the active signal
    px = list(np.linspace(100, 60, 80)) + list(np.linspace(60, 70, 15))
    res = json.loads(_run(cmd_coppock, "coppock", tmp_path, capsys,
                          pl.DataFrame({"close": px}), "--json")[1])
    assert res["signal"] == "buy" and res["direction"] == "rising"
    assert res["bars_since_buy_turn"] is not None and res["bars_since_sell_turn"] is None
