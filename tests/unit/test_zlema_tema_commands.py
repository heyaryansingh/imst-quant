"""Tests for zero_lag_ema, triple_ema and the zlema/tema CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import _bars_since_sign_change, cmd_tema, cmd_zlema, create_parser
from imst_quant.utils.technical_indicators import triple_ema, zero_lag_ema


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def test_zero_lag_on_linear_trend():
    df = pl.DataFrame({"close": np.arange(1.0, 301.0)})
    z = zero_lag_ema(df, period=9)["zlema"]
    assert z[:4].null_count() == 4 and z[4] is not None
    assert z[-1] == pytest.approx(300.0)
    t = triple_ema(df, period=10)
    assert t["dema"][-1] == pytest.approx(300.0) and t["tema"][-1] == pytest.approx(300.0)
    with pytest.raises(ValueError):
        zero_lag_ema(df, period=0)
    with pytest.raises(ValueError):
        triple_ema(df, period=0)


def test_bars_since_sign_change():
    assert _bars_since_sign_change([1, 2, 3]) is None
    assert _bars_since_sign_change([1, -1, -2, -3]) == 2
    assert _bars_since_sign_change([-1, 0, 1, 0]) == 1  # zeros skipped


def _run(cmd, name, tmp_path, capsys, close, *extra):
    path = tmp_path / "px.parquet"
    pl.DataFrame({"close": close}).write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


def _walk(n=300, seed=0):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))


@pytest.mark.parametrize("cmd,name,title,bad", [
    (cmd_zlema, "zlema", "Zero-Lag EMA", ["--period", "1"]),
    (cmd_tema, "tema", "TEMA Momentum", ["--period", "1"]),
])
def test_commands(cmd, name, title, bad, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _walk(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _walk())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _walk(5))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _walk(), *bad)[0] == 1


def test_signal_semantics(tmp_path, capsys):
    rng = np.random.default_rng(1)
    # noisy rally then sharp selloff: price below a falling ZLEMA, TEMA under EMA
    close = 100 * np.exp(np.cumsum(np.r_[rng.normal(0.004, 0.004, 150), rng.normal(-0.012, 0.004, 15)]))
    res = json.loads(_run(cmd_zlema, "zlema", tmp_path, capsys, close, "--json")[1])
    assert res["side"] == "below" and res["slope"] == "falling" and res["bars_since_cross"] < 15
    res = json.loads(_run(cmd_tema, "tema", tmp_path, capsys, close, "--json")[1])
    assert res["trend"] == "bearish" and res["bars_since_cross"] < 15
    up = 100 * np.exp(np.linspace(0, 0.5, 120))
    res = json.loads(_run(cmd_tema, "tema", tmp_path, capsys, up, "--json")[1])
    assert res["trend"] == "bullish" and res["bars_since_cross"] is None
