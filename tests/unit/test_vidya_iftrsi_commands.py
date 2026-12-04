"""Tests for vidya, inverse_fisher_rsi and the vidya/ift-rsi CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_ift_rsi, cmd_vidya, create_parser
from imst_quant.utils.technical_indicators import inverse_fisher_rsi, vidya


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def test_vidya_values():
    df = pl.DataFrame({"close": np.arange(1.0, 61.0)})
    v = vidya(df, period=9, cmo_period=5)["vidya"].to_list()
    # one-way move: |CMO| = 100 so VIDYA is a plain EMA (alpha 0.2) seeded at bar 5
    assert v[:5] == [None] * 5 and v[5] == 6.0 and v[6] == pytest.approx(6.2)
    flat = pl.DataFrame({"close": [5.0] * 30})
    assert vidya(flat, cmo_period=5)["vidya"][-1] == 5.0
    # chop: CMO stays near 0 so VIDYA barely moves off its seed
    chop = pl.DataFrame({"close": [10.0, 11.0] * 30})
    assert abs(vidya(chop, period=9, cmo_period=4)["vidya"][-1] - 10.5) < 0.6
    assert vidya(pl.DataFrame({"close": [1.0, 2.0]}), cmo_period=5)["vidya"].null_count() == 2
    with pytest.raises(ValueError):
        vidya(df, period=0)


def test_inverse_fisher_rsi_values():
    up = pl.DataFrame({"close": np.arange(1.0, 61.0)})
    out = inverse_fisher_rsi(up)["ift_rsi"]
    assert out[-1] == pytest.approx(np.tanh(5.0))  # RSI 100 -> 0.1 * 50
    down = pl.DataFrame({"close": np.arange(60.0, 0.0, -1)})
    assert inverse_fisher_rsi(down)["ift_rsi"][-1] == pytest.approx(-np.tanh(5.0))
    assert inverse_fisher_rsi(pl.DataFrame({"close": [5.0] * 30}))["ift_rsi"][-1] == 0.0
    with pytest.raises(ValueError):
        inverse_fisher_rsi(up, smooth=0)


def _run(cmd, name, tmp_path, capsys, close, *extra):
    path = tmp_path / "px.parquet"
    pl.DataFrame({"close": close}).write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


def _walk(n=300, seed=0):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))


@pytest.mark.parametrize("cmd,name,title,bad", [
    (cmd_vidya, "vidya", "VIDYA", ["--cmo-period", "0"]),
    (cmd_ift_rsi, "ift-rsi", "Inverse Fisher RSI", ["--smooth", "0"]),
])
def test_commands(cmd, name, title, bad, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _walk(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _walk())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _walk(5))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _walk(), *bad)[0] == 1


def test_signal_semantics(tmp_path, capsys):
    up = np.linspace(100, 150, 80)
    res = json.loads(_run(cmd_vidya, "vidya", tmp_path, capsys, up, "--json")[1])
    assert res["side"] == "above" and res["slope"] == "rising" and res["regime"] == "trending"
    # selloff into oversold, then a rebound lifts IFT back through -0.5 -> buy
    close = np.r_[np.linspace(150, 100, 40), np.linspace(101, 115, 8)]
    res = json.loads(_run(cmd_ift_rsi, "ift-rsi", tmp_path, capsys, close, "--json")[1])
    assert res["last_signal"] == "buy" and res["signal_bars_ago"] < 8
