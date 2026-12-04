"""Tests for pretty_good_oscillator, gopalakrishnan_range_index and the pgo/gapo CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_gapo, cmd_pgo, create_parser
from imst_quant.utils.technical_indicators import gopalakrishnan_range_index, pretty_good_oscillator


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pl.DataFrame({"high": close * 1.005, "low": close * 0.995, "close": close})


def test_pgo_linear_ramp_and_zero_range():
    c = np.arange(1.5, 41.5)
    df = pl.DataFrame({"high": c + 0.5, "low": c - 0.5, "close": c})
    out = pretty_good_oscillator(df, period=5)
    assert out["pgo"][:4].null_count() == 4
    # close sits 2 above its 5-bar SMA; true range converges to 1.5 (gap-adjusted) -> 4/3
    assert out["pgo"][-1] == pytest.approx(4 / 3, rel=1e-3)
    flat = pl.DataFrame({"high": [1.0] * 10, "low": [1.0] * 10, "close": [1.0] * 10})
    assert pretty_good_oscillator(flat, period=3)["pgo"].null_count() == 10
    with pytest.raises(ValueError):
        pretty_good_oscillator(df, period=0)


def test_gapo_values():
    df = pl.DataFrame({"high": [1.0, 2.0, 3.0, 30.0, 5.0], "low": [1.0, 1.0, 1.0, 2.0, 4.0]})
    out = gopalakrishnan_range_index(df, period=2)["gapo"].to_list()
    assert out[0] is None and out[1] == 0.0 and out[2] == pytest.approx(1.0)
    assert out[3] == pytest.approx(np.log2(29))
    zero = pl.DataFrame({"high": [1.0] * 5, "low": [1.0] * 5})
    assert gopalakrishnan_range_index(zero, period=2)["gapo"].null_count() == 5
    with pytest.raises(ValueError):
        gopalakrishnan_range_index(df, period=1)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_pgo, "pgo", "Pretty Good Oscillator"),
    (cmd_gapo, "gapo", "Gopalakrishnan Range Index"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlc(4))[0] == 1  # too short
    assert _run(cmd, name, tmp_path, capsys, _ohlc(), "--period", "0")[0] == 1


def test_signal_semantics(tmp_path, capsys):
    # flat, then a jump far above the SMA -> long; then back below the SMA -> flat
    c = np.r_[np.full(40, 100.0), np.full(3, 110.0)]
    df = pl.DataFrame({"high": c + 0.5, "low": c - 0.5, "close": c})
    res = json.loads(_run(cmd_pgo, "pgo", tmp_path, capsys, df, "--json")[1])
    assert res["position"] == "long" and res["extreme"] and res["position_bars"] == 2
    c2 = np.r_[c, np.full(20, 90.0)]
    df2 = pl.DataFrame({"high": c2 + 0.5, "low": c2 - 0.5, "close": c2})
    res = json.loads(_run(cmd_pgo, "pgo", tmp_path, capsys, df2, "--json")[1])
    assert res["position"] != "long"
    # range blows out on the last bars -> top percentile, erratic
    w = np.r_[np.full(60, 0.5), np.full(3, 5.0)]
    df3 = pl.DataFrame({"high": 100 + w, "low": 100 - w})
    res = json.loads(_run(cmd_gapo, "gapo", tmp_path, capsys, df3, "--json")[1])
    assert res["regime"] == "erratic" and res["percentile"] == 1.0
