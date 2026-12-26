"""Tests for the `rebalance` CLI command and its policy simulator."""

import datetime as dt
import json
import sys

import numpy as np
import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_rebalance, create_parser
from imst_quant.utils.rebalance_strategies import simulate_policy

DAYS = [d for d in (dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(400))
        if d.weekday() < 5][:252]
HALF = np.array([0.5, 0.5])


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _run(tmp_path, capsys, *extra, text_dates=False):
    rng = np.random.default_rng(3)
    df = pl.DataFrame([
        {"date": str(d) if text_dates else d, "asset_id": a, "return_1d": float(r)}
        for a, vol in (("CALM", 0.003), ("WILD", 0.04))
        for d, r in zip(DAYS, rng.normal(0.0005, vol, len(DAYS)))
    ])
    path = tmp_path / "f.parquet"
    df.write_parquet(path)
    code = cmd_rebalance(
        create_parser().parse_args(["rebalance", "--features", str(path), *extra])
    )
    return code, capsys.readouterr().out


def test_never_matches_buy_and_hold():
    r = np.random.default_rng(0).normal(0, 0.02, (60, 2))
    sim = simulate_policy(DAYS[:60], r, HALF, cost_bps=50)
    assert np.prod(1 + sim["returns"]) == pytest.approx((HALF * np.prod(1 + r, axis=0)).sum())
    assert (sim["rebalances"], sim["cost"]) == (0, 0.0)


def test_band_trades_once_and_pays_for_what_it_trades():
    r = np.array([[0.5, 0.0], [0.0, 0.0]])  # weights drift to 0.6 / 0.4
    sim = simulate_policy(DAYS[:2], r, HALF, band=0.05, cost_bps=100)
    assert sim["rebalances"] == 1
    assert sim["turnover"] == pytest.approx(0.2)
    assert sim["max_drift"] == pytest.approx(0.1)
    assert sim["returns"] == pytest.approx([1.25 * (1 - 0.002) - 1, 0.0])
    assert simulate_policy(DAYS[:2], r, HALF, band=0.15)["rebalances"] == 0


def test_monthly_trades_on_last_session_of_each_finished_month():
    r = np.zeros((len(DAYS), 2))
    sim = simulate_policy(DAYS, r, HALF, frequency="monthly")
    finished = len({(d.year, d.month) for d in DAYS}) - 1
    assert sim["rebalances"] == finished
    assert sim["cost"] == 0.0


def test_total_loss_is_an_error():
    with pytest.raises(ValueError):
        simulate_policy(DAYS[:1], np.array([[-1.0, -1.0]]), HALF)


@pytest.mark.parametrize("text_dates", [False, True])
def test_command_ranks_policies(tmp_path, capsys, text_dates):
    code, out = _run(tmp_path, capsys, "--json", "--bands", "0.02", text_dates=text_dates)
    assert code == 0
    payload = json.loads(out)
    by = {p["policy"]: p for p in payload["policies"]}
    assert payload["target_weights"] == {"CALM": 0.5, "WILD": 0.5}
    assert by["never"]["annual_turnover"] == 0
    assert by["weekly"]["annual_turnover"] > by["quarterly"]["annual_turnover"] > 0
    assert by["weekly"]["annual_cost"] == pytest.approx(by["weekly"]["annual_turnover"] * 0.001)
    assert by["band 2.0%"]["max_drift"] < by["never"]["max_drift"]


def test_command_table(tmp_path, capsys):
    code, out = _run(tmp_path, capsys, "--weights", "WILD=0.2,CALM=0.8")
    assert code == 0
    assert "WILD 20.0%" in out and "quarterly" in out and "band 5.0%" in out


@pytest.mark.parametrize("extra, message", [
    (["--weights", "WILD=0.5"], "sum to 1"),
    (["--weights", "WILD=0.5,NOPE=0.5"], "NOPE"),
    (["--weights", "WILD=nan,CALM=1"], "Invalid --weights"),
    (["--weights", "WILD=1"], "at least 2"),
    (["--bands", "5"], "--bands"),
    (["--cost-bps", "-1"], "--cost-bps"),
])
def test_command_rejects_bad_input(tmp_path, capsys, extra, message):
    code, out = _run(tmp_path, capsys, *extra)
    assert code == 1 and message in out
