"""Tests for williams_ad, elder_safezone and the wad/safezone CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_safezone, cmd_wad, create_parser
from imst_quant.utils.technical_indicators import elder_safezone, williams_ad


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pl.DataFrame({"high": close * 1.005, "low": close * 0.995, "close": close})


def test_williams_ad_values():
    df = pl.DataFrame({"high": [10.2, 11.5, 11.0, 10.8], "low": [9.8, 10.5, 10.0, 10.2],
                       "close": [10.0, 11.0, 10.5, 10.5]})
    out = williams_ad(df)
    # up close vs TRL=min(10.5, 10)=10 -> +1; down close vs TRH=max(11, 11) -> -0.5; unchanged -> 0
    assert out["wad_delta"].to_list() == pytest.approx([0.0, 1.0, -0.5, 0.0])
    assert out["wad"].to_list() == pytest.approx([0.0, 1.0, 0.5, 0.5])


def test_elder_safezone_values():
    lows = [10.0, 9.0, 9.5, 8.5, 9.0]
    df = pl.DataFrame({"high": [x + 1 for x in lows], "low": lows})
    out = elder_safezone(df, lookback=2, mult=2.0, hold=1)["safezone_long"].to_list()
    # penetrations [_, 1, 0, 1, 0]; each 2-bar window averages 1 -> stop = prior low - 2
    assert out[:3] == [None, None, None] and out[3] == pytest.approx(7.5) and out[4] == pytest.approx(6.5)
    held = elder_safezone(df, lookback=2, mult=2.0, hold=2)["safezone_long"].to_list()
    assert held[4] == pytest.approx(7.5)  # ratchet keeps the higher stop
    flat = pl.DataFrame({"high": [2.0] * 6, "low": [1.0] * 6})
    assert elder_safezone(flat, lookback=2)["safezone_long"].null_count() == 6
    with pytest.raises(ValueError):
        elder_safezone(df, mult=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title,bad", [
    (cmd_wad, "wad", "Williams Accumulation/Distribution", ["--window", "1"]),
    (cmd_safezone, "safezone", "Elder SafeZone Stops", ["--mult", "0"]),
])
def test_commands(cmd, name, title, bad, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlc(5))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _ohlc(), *bad)[0] == 1


def test_signal_semantics(tmp_path, capsys):
    res = json.loads(_run(cmd_wad, "wad", tmp_path, capsys, _ohlc(drift=0.005), "--json")[1])
    assert res["flow"] == "accumulation"
    # bar 3 spikes to 115 then closes at 100 (-15 WAD); the new closing high at 110.5 leaves WAD at 5.5 < 10
    c = [100.0, 110, 100, 110.5]
    df = pl.DataFrame({"high": [101.0, 111, 115, 111.5], "low": [99.0, 109, 99, 109.5], "close": c})
    res = json.loads(_run(cmd_wad, "wad", tmp_path, capsys, df, "--json", "--window", "3")[1])
    assert res["wad"] == pytest.approx(5.5) and res["divergence"] == "bearish"
    # steady uptrend: long stop below price, short stop above; a final crash breaches the long stop
    up = _ohlc(drift=0.003)
    res = json.loads(_run(cmd_safezone, "safezone", tmp_path, capsys, up, "--json")[1])
    assert res["long_stop"] < res["close"] < res["short_stop"] and not res["long_stopped"]
    last = up["close"][-1] * 0.8
    crash = pl.concat([up, pl.DataFrame({"high": [up["close"][-1]], "low": [last], "close": [last]})])
    res = json.loads(_run(cmd_safezone, "safezone", tmp_path, capsys, crash, "--json")[1])
    assert res["long_stopped"]
