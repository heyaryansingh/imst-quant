"""Tests for ulcer_index, martin_ratio, pain_ratio and their risk-metrics wiring."""

import json
import math
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_risk_metrics, create_parser
from imst_quant.utils.risk_metrics import calculate_all_metrics, martin_ratio, pain_ratio, ulcer_index


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def test_ulcer_index():
    # equity 1.0, 0.5, 1.0 -> drawdowns 0, 0.5, 0
    r = pl.Series([0.0, -0.5, 1.0])
    assert ulcer_index(r) == pytest.approx(math.sqrt(0.25 / 3))
    assert ulcer_index(pl.Series([0.01, 0.02])) == 0.0
    assert ulcer_index(pl.Series([], dtype=pl.Float64)) == 0.0
    # first-bar loss counts as a drawdown from the 1.0 start
    assert ulcer_index(pl.Series([-0.1])) == pytest.approx(0.1)


def test_martin_and_pain():
    r = pl.Series([0.0, -0.5, 1.0])
    excess = np.mean([0.0, -0.5, 1.0]) * 252
    assert martin_ratio(r) == pytest.approx(excess / math.sqrt(0.25 / 3))
    assert pain_ratio(r) == pytest.approx(excess / (0.5 / 3))
    up = pl.Series([0.01, 0.02])
    assert martin_ratio(up) == math.inf and pain_ratio(up) == math.inf
    assert martin_ratio(pl.Series([0.0, 0.0])) == 0.0 and pain_ratio(pl.Series([0.0])) == 0.0
    loser = pl.Series([-0.01] * 10)
    assert martin_ratio(loser) < 0 and pain_ratio(loser) < 0


def test_all_metrics_and_command(tmp_path, capsys):
    rets = np.random.default_rng(1).normal(0.0005, 0.01, 300)
    m = calculate_all_metrics(pl.Series(rets))
    assert {"ulcer_index", "martin", "pain"} <= m.keys() and m["ulcer_index"] > 0
    path = tmp_path / "r.parquet"
    pl.DataFrame({"returns": rets}).write_parquet(path)
    assert cmd_risk_metrics(create_parser().parse_args(["risk-metrics", "--returns", str(path), "--json"])) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["ulcer_index"] == pytest.approx(m["ulcer_index"])  # rf-independent
    assert res["martin"] is not None and res["pain"] is not None
    assert cmd_risk_metrics(create_parser().parse_args(["risk-metrics", "--returns", str(path)])) == 0
    out = capsys.readouterr().out
    assert "Martin Ratio" in out and "Ulcer Index" in out and "Pain Ratio" in out
