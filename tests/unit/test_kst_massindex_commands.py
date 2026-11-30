"""Tests for know_sure_thing, mass_index and the kst/massindex CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_kst, cmd_massindex, create_parser
from imst_quant.utils.technical_indicators import know_sure_thing, mass_index


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(n=300, seed=0, drift=0.0, spread=0.005):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    s = close * spread
    return pl.DataFrame({"high": close + s, "low": close - s, "close": close})


def test_kst_sign_and_scale_free():
    assert know_sure_thing(_ohlc(drift=0.01))["kst"][-1] > 0
    assert know_sure_thing(_ohlc(drift=-0.01))["kst"][-1] < 0
    df = _ohlc()
    np.testing.assert_allclose(know_sure_thing(df)["kst"].to_numpy(),
                               know_sure_thing(df.with_columns(pl.col("close") * 50))["kst"].to_numpy())
    with pytest.raises(ValueError):
        know_sure_thing(df, roc_periods=(10, 15, 20))
    with pytest.raises(ValueError):
        know_sure_thing(df, signal=0)


def test_mass_index_flat_and_expansion():
    flat = pl.DataFrame({"high": [3.0] * 60, "low": [3.0] * 60})
    assert mass_index(flat)["mass_index"][-1] == pytest.approx(25.0)
    # steady ranges sit at sum_period; a sudden range expansion pushes it above
    steady = mass_index(_ohlc())["mass_index"][-1]
    assert steady == pytest.approx(25.0, abs=1.0)
    hi = [101.0] * 80 + [101 + 0.5 * k for k in range(1, 21)]
    lo = [99.0] * 80 + [99.0] * 20
    assert mass_index(pl.DataFrame({"high": hi, "low": lo}))["mass_index"][-1] > 27
    with pytest.raises(ValueError):
        mass_index(flat, ema_period=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_kst, "kst", "Know Sure Thing"),
    (cmd_massindex, "massindex", "Mass Index"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlc(5))[0] == 1  # too short


def test_command_validation_and_bulge(tmp_path, capsys):
    assert _run(cmd_kst, "kst", tmp_path, capsys, _ohlc(), "--signal", "0")[0] == 1
    assert _run(cmd_massindex, "massindex", tmp_path, capsys, _ohlc(),
                "--setup", "26", "--trigger", "27")[0] == 1
    res = json.loads(_run(cmd_kst, "kst", tmp_path, capsys, _ohlc(drift=0.01), "--json")[1])
    assert res["momentum"] == "bullish"
    # expansion (range widens) then contraction back to normal -> one bulge trigger
    widths = [2.0] * 80 + [2.0 + 0.4 * k for k in range(1, 16)] + [2.0] * 60
    df = pl.DataFrame({"high": [100 + w / 2 for w in widths], "low": [100 - w / 2 for w in widths]})
    res = json.loads(_run(cmd_massindex, "massindex", tmp_path, capsys, df, "--json")[1])
    assert res["bulge_triggers"] == 1 and res["bars_since_trigger"] is not None
    assert res["state"] == "neutral"
