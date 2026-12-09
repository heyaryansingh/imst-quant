"""Tests for profit_factor, common_sense_ratio and their risk-metrics wiring."""

import json
import math
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_risk_metrics, create_parser
from imst_quant.utils.risk_metrics import (
    calculate_tail_ratio,
    common_sense_ratio,
    profit_factor,
)


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def test_profit_factor():
    assert profit_factor(pl.Series([0.03, -0.01, 0.01, -0.02])) == pytest.approx(0.04 / 0.03)
    assert profit_factor(pl.Series([0.01, 0.0])) == math.inf
    assert profit_factor(pl.Series([-0.01, 0.0])) == 0.0
    assert profit_factor(pl.Series([], dtype=pl.Float64)) == 0.0


def test_common_sense_is_profit_factor_times_tail_ratio():
    r = pl.Series(np.random.default_rng(0).normal(0.001, 0.01, 500))
    assert common_sense_ratio(r) == pytest.approx(profit_factor(r) * calculate_tail_ratio(r))
    # Short-vol profile: steady small wins, 5% crash days -> profit factor > 1 but CSR < 1.
    rng = np.random.default_rng(1)
    short_vol = pl.Series(rng.permutation(np.r_[rng.normal(0.002, 0.002, 950), [-0.03] * 50]))
    assert profit_factor(short_vol) > 1
    assert common_sense_ratio(short_vol) < 1
    assert common_sense_ratio(pl.Series([-0.01, -0.02])) == 0.0


def test_risk_metrics_command_reports_common_sense(tmp_path, capsys):
    path = tmp_path / "r.parquet"
    pl.DataFrame({"returns": np.random.default_rng(3).normal(0.0005, 0.01, 300)}).write_parquet(path)
    assert cmd_risk_metrics(create_parser().parse_args(["risk-metrics", "--returns", str(path), "--json"])) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["profit_factor"] > 0 and res["common_sense"] > 0
    assert cmd_risk_metrics(create_parser().parse_args(["risk-metrics", "--returns", str(path)])) == 0
    out = capsys.readouterr().out
    assert "Profit Factor" in out and "Common Sense Ratio" in out


def test_tail_ratio_without_left_tail_losses_is_unbounded():
    # All-positive returns: left tail is small gains, not losses.
    assert calculate_tail_ratio(pl.Series(np.linspace(0.001, 0.02, 100))) == math.inf
    assert calculate_tail_ratio(pl.Series([0.0] * 10)) == 0.0
