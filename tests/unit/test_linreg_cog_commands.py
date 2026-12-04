"""Tests for linear_regression_channel, center_of_gravity and the linreg/cog CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_cog, cmd_linreg, create_parser
from imst_quant.utils.technical_indicators import center_of_gravity, linear_regression_channel


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _close(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))})


def test_linreg_matches_polyfit_and_is_causal():
    df = _close(120, seed=1)
    out = linear_regression_channel(df, period=20)
    assert out["lr_slope"][:19].null_count() == 19
    y = df["close"].to_numpy()[-20:]
    b, a = np.polyfit(np.arange(20), y, 1)
    last = out.row(-1, named=True)
    assert last["lr_slope"] == pytest.approx(b)
    assert last["lr_fit"] == pytest.approx(a + b * 19)
    assert last["lr_r2"] == pytest.approx(np.corrcoef(np.arange(20), y)[0, 1] ** 2)
    # appending a bar must not change earlier values
    more = linear_regression_channel(pl.concat([df, pl.DataFrame({"close": [1e6]})]), period=20)
    assert more["lr_slope"][-2] == pytest.approx(last["lr_slope"])
    assert linear_regression_channel(pl.DataFrame({"close": [5.0] * 4}), period=3)["lr_r2"].null_count() == 4
    assert linear_regression_channel(pl.DataFrame({"close": [1.0, 2.0]}), period=3).height == 2
    with pytest.raises(ValueError):
        linear_regression_channel(df, period=2)


def test_cog_sign_and_flat():
    up = center_of_gravity(pl.DataFrame({"close": np.arange(1.0, 30.0)}), period=10)
    assert up["cog"][:9].null_count() == 9 and all(v > 0 for v in up["cog"][9:])
    assert up["cog_signal"][10] == up["cog"][9]
    flat = center_of_gravity(pl.DataFrame({"close": [5.0] * 12}), period=10)
    assert flat["cog"][-1] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        center_of_gravity(flat, period=1)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_linreg, "linreg", "Linear Regression Channel"),
    (cmd_cog, "cog", "Center of Gravity"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _close(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _close())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _close(5))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _close(), "--period", "1")[0] == 1


def test_signal_semantics(tmp_path, capsys):
    trend = pl.DataFrame({"close": 100 * 1.01 ** np.arange(80)})
    res = json.loads(_run(cmd_linreg, "linreg", tmp_path, capsys, trend, "--json")[1])
    assert res["trend"] == "up" and res["r2"] > 0.99
    spike = pl.concat([_close(100, seed=2), pl.DataFrame({"close": [500.0]})])
    res = json.loads(_run(cmd_linreg, "linreg", tmp_path, capsys, spike, "--json")[1])
    assert res["position"] == "above channel" and res["z"] > 2
    # V shape: decline then a fresh rebound -> bullish cross near the turn
    v = pl.DataFrame({"close": np.r_[np.linspace(150, 100, 40), np.linspace(102, 110, 5)]})
    res = json.loads(_run(cmd_cog, "cog", tmp_path, capsys, v, "--json")[1])
    assert res["last_cross"] == "bullish" and res["cross_bars_ago"] <= 4
