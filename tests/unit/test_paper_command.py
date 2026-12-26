"""Tests for the `paper` CLI command."""

import json
import sys
from datetime import datetime

import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_paper, create_parser

COLS = ["timestamp", "symbol", "side", "quantity", "price"]
FREE = ["--slippage-bps", "0", "--commission", "0", "--min-commission", "0"]


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _day(d):
    return datetime(2026, 1, d)


def _run(tmp_path, capsys, rows, *extra, csv=False):
    df = pl.DataFrame(rows, schema=COLS, orient="row")
    path = tmp_path / ("orders.csv" if csv else "orders.parquet")
    df.write_csv(path) if csv else df.write_parquet(path)
    code = cmd_paper(create_parser().parse_args(["paper", "--orders", str(path), *extra]))
    return code, capsys.readouterr().out


ROWS = [  # deliberately out of order
    (_day(3), "X", "sell", 50, 120.0),
    (_day(1), "X", "BUY", 100, 100.0),
    (_day(2), "X", "buy", 100, 80.0),
]


@pytest.mark.parametrize("csv", [False, True])
def test_replays_in_time_order(tmp_path, capsys, csv):
    code, out = _run(tmp_path, capsys, ROWS, "--json", "--cash", "20000", *FREE, csv=csv)
    assert code == 0
    r = json.loads(out)
    # avg cost 90; sell 50 at 120 -> 1500 realized; 150 left marked at 120
    assert r["total_realized_pnl"] == pytest.approx(1500)
    assert r["total_unrealized_pnl"] == pytest.approx(4500)
    assert r["total_equity"] == pytest.approx(26_000)
    assert r["max_drawdown"] == pytest.approx(0.10)  # 20000 -> 18000 on day 2
    assert r["positions"][0]["quantity"] == 150


def test_costs_reconcile_with_equity(tmp_path, capsys):
    code, out = _run(tmp_path, capsys, ROWS, "--json", "--cash", "20000", "--slippage-bps", "50")
    assert code == 0
    r = json.loads(out)
    assert r["commission_paid"] == pytest.approx(3.0)
    assert r["slippage_cost"] == pytest.approx((10_000 + 8_000 + 6_000) * 0.005)
    assert r["total_equity"] == pytest.approx(26_000 - r["commission_paid"] - r["slippage_cost"])


def test_rejections_are_reported_with_reasons(tmp_path, capsys):
    rows = [
        (_day(1), "X", "sell", 10, 100.0),
        (_day(2), "X", "buy", 60, 100.0),
        (_day(3), "Y", "buy", 40, 100.0),
        (_day(4), "Z", "buy", 40, 100.0),
    ]
    args = ["--no-short", "--max-position", "5000", "--cash", "6000", *FREE]
    code, out = _run(tmp_path, capsys, rows, "--json", *args)
    assert code == 0
    r = json.loads(out)
    reasons = [t["reject_reason"] for t in r["rejections"]]
    assert reasons == ["short_selling_disabled", "position_limit", "insufficient_cash"]
    code, out = _run(tmp_path, capsys, rows, *args)
    assert code == 0
    assert "1 filled, 3 rejected" in out


@pytest.mark.parametrize(
    "row, message",
    [
        ((_day(1), "X", "hold", 1, 10.0), "side must be"),
        ((_day(1), "X", "buy", 0, 10.0), "quantity must be"),
        ((_day(1), "X", "buy", 1, float("nan")), "price must be"),
        ((None, "X", "buy", 1, 10.0), "missing timestamp"),
    ],
)
def test_bad_rows_are_rejected_up_front(tmp_path, capsys, row, message):
    code, out = _run(tmp_path, capsys, [ROWS[1], row])
    assert code == 1
    assert "order 2" in out and message in out


def test_missing_column_and_file(tmp_path, capsys):
    path = tmp_path / "o.parquet"
    pl.DataFrame({"symbol": ["X"]}).write_parquet(path)
    parse = create_parser().parse_args
    assert cmd_paper(parse(["paper", "--orders", str(path)])) == 1
    assert "Missing columns" in capsys.readouterr().out
    assert cmd_paper(parse(["paper", "--orders", str(tmp_path / "nope.csv")])) == 1
