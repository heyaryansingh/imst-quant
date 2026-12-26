"""Per-ticker price coverage in the `health` command."""

import json
import sys
from types import SimpleNamespace

import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_health, create_parser
from imst_quant.utils.health_check import validate_data_coverage


@pytest.fixture(autouse=True)
def _logs_to_stderr():
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    yield
    structlog.reset_defaults()


@pytest.fixture
def data_dir(tmp_path):
    def day(d, closes):
        out = tmp_path / "bronze/market" / f"date={d}"
        out.mkdir(parents=True)
        pl.DataFrame(
            {"ticker": list(closes), "date": [d] * len(closes), "close": list(closes.values())},
            schema_overrides={"close": pl.Float64},
        ).write_parquet(out / "data.parquet")

    day("2024-01-02", {"AAPL": 1.0, "OLD": 1.0})
    day("2024-02-01", {"AAPL": 1.0, "JPM": 1.0, "NULL": None})
    broken = tmp_path / "bronze/market/date=2024-01-15"
    broken.mkdir()
    (broken / "data.parquet").write_bytes(b"not parquet")
    return tmp_path


def test_reports_missing_and_stopped_tickers(data_dir):
    cov = validate_data_coverage(data_dir, ["AAPL", "OLD", "NOPE", "NULL"])
    assert not cov["valid"]
    assert cov["missing_tickers"] == ["NOPE", "NULL"]
    assert cov["stale_tickers"] == ["OLD"]
    assert cov["latest_date"]["AAPL"] == "2024-02-01"
    assert "NOPE" in cov["reason"] and "OLD (2024-01-02)" in cov["reason"]


def test_full_coverage_is_valid(data_dir):
    cov = validate_data_coverage(data_dir, ["AAPL", "JPM"])
    assert cov["valid"] and "reason" not in cov


def test_no_data_at_all(tmp_path):
    cov = validate_data_coverage(tmp_path, ["AAPL"])
    assert not cov["valid"] and cov["missing_tickers"] == ["AAPL"]


def test_health_command_reports_coverage(data_dir, capsys, monkeypatch):
    settings = SimpleNamespace(
        data=SimpleNamespace(raw_dir=data_dir / "raw"),
        market=SimpleNamespace(equity_tickers=["AAPL", "NOPE"]),
    )
    monkeypatch.setattr("imst_quant.config.settings.Settings", lambda: settings)

    def run(*extra):
        assert cmd_health(create_parser().parse_args(["health", *extra])) == 0
        return capsys.readouterr().out

    payload = json.loads(run("--json"))
    assert payload["coverage"]["missing_tickers"] == ["NOPE"]
    assert "No prices for NOPE" in payload["alerts"]
    assert json.loads(run("--json", "--tickers", "aapl, jpm"))["coverage"]["valid"]
    assert "NO DATA" in run()
