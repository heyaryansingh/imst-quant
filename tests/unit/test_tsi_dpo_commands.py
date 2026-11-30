"""Tests for true_strength_index, detrended_price_oscillator and the tsi/dpo CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_dpo, cmd_tsi, create_parser
from imst_quant.utils.technical_indicators import detrended_price_oscillator, true_strength_index


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _close(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))})


def test_tsi_sign_bounds_flat():
    assert true_strength_index(_close(drift=0.01))["tsi"][-1] > 0
    assert true_strength_index(_close(drift=-0.01))["tsi"][-1] < 0
    vals = true_strength_index(_close())["tsi"].drop_nulls().to_numpy()
    assert np.all(np.abs(vals) <= 100 + 1e-9)
    flat = true_strength_index(pl.DataFrame({"close": [5.0] * 30}))["tsi"].drop_nulls()
    assert flat.to_list() == [0.0] * 29
    with pytest.raises(ValueError):
        true_strength_index(_close(), long=0)


def test_dpo_linear_trend_is_constant():
    # a pure linear trend has no cycle: DPO is a constant offset
    lin = detrended_price_oscillator(pl.DataFrame({"close": np.arange(1.0, 101.0)}), period=10)
    vals = lin["dpo"].drop_nulls().to_numpy()
    np.testing.assert_allclose(vals, vals[0])
    with pytest.raises(ValueError):
        detrended_price_oscillator(_close(), period=1)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_tsi, "tsi", "True Strength Index"),
    (cmd_dpo, "dpo", "Detrended Price Oscillator"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _close(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _close())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _close(5))[0] == 1  # too short


def test_command_validation_and_cycle(tmp_path, capsys):
    assert _run(cmd_tsi, "tsi", tmp_path, capsys, _close(), "--long", "0")[0] == 1
    assert _run(cmd_dpo, "dpo", tmp_path, capsys, _close(), "--period", "1")[0] == 1
    res = json.loads(_run(cmd_tsi, "tsi", tmp_path, capsys, _close(drift=0.01), "--json")[1])
    assert res["momentum"] == "bullish" and res["zone"] == "overbought"
    # 40-bar sine cycle on a trend -> estimated cycle ~40
    t = np.arange(400)
    df = pl.DataFrame({"close": 100 + 0.05 * t + 5 * np.sin(2 * np.pi * t / 40)})
    res = json.loads(_run(cmd_dpo, "dpo", tmp_path, capsys, df, "--json")[1])
    assert res["est_cycle_bars"] == pytest.approx(40, abs=2)
