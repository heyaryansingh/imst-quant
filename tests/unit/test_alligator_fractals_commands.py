"""Tests for williams_alligator, williams_fractals and the alligator/fractals CLI commands."""

import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_alligator, cmd_fractals, create_parser
from imst_quant.utils.technical_indicators import williams_alligator, williams_fractals


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _ohlc(n=300, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pl.DataFrame({"high": close * 1.005, "low": close * 0.995, "close": close})


def test_alligator_is_causal_and_ordered_in_trend():
    c = 100 * 1.01 ** np.arange(80)
    df = pl.DataFrame({"high": c * 1.001, "low": c * 0.999})
    out = williams_alligator(df)
    assert out["gator_jaw"][:8].null_count() == 8  # shifted forward 8 bars
    # changing the last bar must not move the shifted jaw value at that bar
    bumped = df.with_columns(pl.when(pl.int_range(pl.len()) == 79).then(1e6)
                             .otherwise(pl.col("high")).alias("high"))
    assert williams_alligator(bumped)["gator_jaw"][-1] == out["gator_jaw"][-1]
    last = out.row(-1, named=True)
    assert last["gator_lips"] > last["gator_teeth"] > last["gator_jaw"]
    with pytest.raises(ValueError):
        williams_alligator(df, jaw=0)


def test_fractals_need_strict_extremes_and_full_span():
    df = pl.DataFrame({"high": [1.0, 2.0, 5.0, 2.0, 1.0, 5.0, 1.0],
                       "low": [3.0, 2.0, 2.5, 0.5, 2.0, 2.0, 3.0]})
    out = williams_fractals(df)
    assert out["fractal_up"].to_list() == [False, False, True, False, False, False, False]
    assert out["fractal_down"].to_list() == [False, False, False, True, False, False, False]
    eq = pl.DataFrame({"high": [1.0, 2.0, 5.0, 5.0, 1.0, 1.0], "low": [1.0] * 6})
    assert not any(williams_fractals(eq)["fractal_up"])  # tie is not a fractal
    with pytest.raises(ValueError):
        williams_fractals(df, span=0)


def _run(cmd, name, tmp_path, capsys, df, *extra):
    path = tmp_path / "px.parquet"
    df.write_parquet(path)
    code = cmd(create_parser().parse_args([name, "--data", str(path), *extra]))
    return code, capsys.readouterr().out


@pytest.mark.parametrize("cmd,name,title", [
    (cmd_alligator, "alligator", "Williams Alligator"),
    (cmd_fractals, "fractals", "Williams Fractals"),
])
def test_commands(cmd, name, title, tmp_path, capsys):
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc(), "--json")
    assert code == 0 and json.loads(out)["n_bars"] == 300
    code, out = _run(cmd, name, tmp_path, capsys, _ohlc())
    assert code == 0 and title in out
    assert _run(cmd, name, tmp_path, capsys, _ohlc(5))[0] == 1  # too short


def test_signal_semantics(tmp_path, capsys):
    up = _ohlc(drift=0.01, seed=3)
    res = json.loads(_run(cmd_alligator, "alligator", tmp_path, capsys, up, "--json")[1])
    assert res["state"] == "eating up" and res["price_vs_lines"] == "above"
    # swing high at 110 then a close at 120 -> upside breakout
    high = [100.0, 105.0, 110.0, 105.0, 100.0, 101.0, 121.0]
    df = pl.DataFrame({"high": high, "low": [h - 2 for h in high],
                       "close": [h - 1 for h in high]})
    res = json.loads(_run(cmd_fractals, "fractals", tmp_path, capsys, df, "--json")[1])
    assert res["fractal_high"] == {"level": 110.0, "bars_ago": 4}
    assert res["breakout"] == "up"
    assert _run(cmd_fractals, "fractals", tmp_path, capsys, df, "--span", "0")[0] == 1
