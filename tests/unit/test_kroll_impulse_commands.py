"""Tests for chande_kroll_stop, elder_impulse and the kroll/impulse CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_impulse, cmd_kroll, create_parser
from imst_quant.utils.technical_indicators import chande_kroll_stop, elder_impulse


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pl.DataFrame({"high": close * 1.005, "low": close * 0.995, "close": close})


def test_kroll_stops_on_steady_uptrend():
    c = np.arange(40, dtype=float) + 100
    df = pl.DataFrame({"high": c + 1, "low": c - 1, "close": c})
    out = chande_kroll_stop(df)
    # TR is 2 every bar -> ATR 2; short stop = HH(10) - 2 = high - 2; long stop = min over 9 of LL(10) + 2
    assert out["ck_stop_short"][-1] == pytest.approx(c[-1] - 1)
    assert out["ck_stop_long"][-1] == pytest.approx(c[-1] - 16)
    with pytest.raises(ValueError):
        chande_kroll_stop(df, multiplier=-1)
    with pytest.raises(ValueError):
        chande_kroll_stop(df, stop_period=0)


def test_impulse_colours():
    up = elder_impulse(pl.DataFrame({"close": 100 * 1.02 ** np.arange(60)}))["impulse"]
    assert up[0] is None and up[-1] == 1  # accelerating rise: EMA and histogram both climbing
    down = elder_impulse(pl.DataFrame({"close": 200 - 1.05 ** np.arange(60)}))["impulse"]
    assert down[-1] == -1
    flat = elder_impulse(pl.DataFrame({"close": [10.0] * 40}))["impulse"]
    assert set(flat.drop_nulls().to_list()) == {0}
    with pytest.raises(ValueError):
        elder_impulse(pl.DataFrame({"close": [1.0]}), fast=26, slow=12)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title,bad", [
    (cmd_kroll, "kroll", "Chande Kroll Stop", ["--period", "0"]),
    (cmd_impulse, "impulse", "Elder Impulse System", ["--fast", "30"]),
])
def test_commands(cmd, name, title, bad, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlc(5))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _ohlc(), *bad)[0] == 1


def test_signal_semantics(tmp_path, capsys):
    c = 100 * 1.01 ** np.arange(80)
    up = pl.DataFrame({"high": c * 1.002, "low": c * 0.998, "close": c})
    res = json.loads(_run(cmd_kroll, "kroll", tmp_path, capsys, up, "--json")[1])
    assert res["bias"] == "bullish" and res["active_stop"] < res["close"]
    assert 0 < res["stop_distance_pct"] < 0.2
    res = json.loads(_run(cmd_impulse, "impulse", tmp_path, capsys, up.reverse(), "--json")[1])
    assert res["colour"] == "red" and res["allowed"] == "short only"
