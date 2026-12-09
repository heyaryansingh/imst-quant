"""Tests for sterling_ratio, max_drawdown_duration and their risk-metrics wiring."""

import json
import math
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_risk_metrics, create_parser
from imst_quant.utils.risk_metrics import max_drawdown_duration, sterling_ratio


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def test_sterling_averages_worst_episodes():
    # episodes: -10% (recovered), -50% (recovered), -20% (open)
    r = [-0.1, 1 / 0.9 - 1, -0.5, 1.0, -0.2]
    excess = np.mean(r) * 252
    assert sterling_ratio(pl.Series(r)) == pytest.approx(excess / np.mean([0.5, 0.2, 0.1]))
    assert sterling_ratio(pl.Series(r), n_worst=1) == pytest.approx(excess / 0.5)
    assert sterling_ratio(pl.Series([0.01, 0.02])) == math.inf
    assert sterling_ratio(pl.Series([], dtype=pl.Float64)) == 0.0
    with pytest.raises(ValueError):
        sterling_ratio(pl.Series(r), n_worst=0)


def test_max_drawdown_duration():
    assert max_drawdown_duration(pl.Series([0.01, -0.05, 0.01, 0.01, 0.1, -0.01])) == 3
    assert max_drawdown_duration(pl.Series([0.01, -0.01, -0.01, -0.01])) == 3  # open at end
    assert max_drawdown_duration(pl.Series([0.01, 0.02])) == 0
    assert max_drawdown_duration(pl.Series([], dtype=pl.Float64)) == 0


def test_risk_metrics_command(tmp_path, capsys):
    rets = np.random.default_rng(2).normal(0.0005, 0.01, 300)
    path = tmp_path / "r.parquet"
    pl.DataFrame({"returns": rets}).write_parquet(path)
    assert cmd_risk_metrics(create_parser().parse_args(["risk-metrics", "--returns", str(path), "--json"])) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["max_dd_duration"] == max_drawdown_duration(pl.Series(rets))
    assert res["sterling"] is not None
    assert cmd_risk_metrics(create_parser().parse_args(["risk-metrics", "--returns", str(path)])) == 0
    out = capsys.readouterr().out
    assert "Sterling" in out and "Longest Underwater" in out
