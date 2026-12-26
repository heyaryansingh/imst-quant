"""Orders that never filled must not count as trades executed at a price of 0."""

import json
import sys

import pandas as pd
import pytest
import structlog

from imst_quant.cli import cmd_execution, create_parser


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


def _run(tmp_path, capsys, rows):
    path = tmp_path / "trades.csv"
    pd.DataFrame(rows, columns=[
        "symbol", "side", "order_price", "fill_price", "quantity_ordered", "quantity_filled",
        "commission",
    ]).to_csv(path, index=False)
    code = cmd_execution(create_parser().parse_args(["execution", "--trades", str(path), "--json"]))
    return code, capsys.readouterr().out


FILLED = ("A", " Buy", 100.0, 100.1, 10, 10, 1.0)


@pytest.mark.parametrize("fill_price, filled", [(None, 0), (0.0, 0), (None, None)])
def test_unfilled_order_only_lowers_the_fill_rate(tmp_path, capsys, fill_price, filled):
    code, out = _run(tmp_path, capsys, [FILLED, ("A", "buy", 100.0, fill_price, 10, filled, 0.0)])
    assert code == 0
    r = json.loads(out)
    assert r["avg_slippage_bps"] == pytest.approx(10.0)
    assert r["total_slippage_cost"] == pytest.approx(1.0)
    assert (r["total_trades"], r["fill_rate"]) == (2, 0.5)


def test_nothing_filled(tmp_path, capsys):
    code, out = _run(tmp_path, capsys, [("A", "sell", 100.0, None, 10, 0, 0.5)])
    r = json.loads(out)
    assert code == 0
    assert (r["fill_rate"], r["avg_slippage_bps"], r["commission_cost"]) == (0, 0, 0.5)


def test_unknown_side_is_rejected(tmp_path, capsys):
    code, out = _run(tmp_path, capsys, [FILLED, ("A", "long", 100.0, 101.0, 10, 10, 0.0)])
    assert code == 1 and "long" in out
