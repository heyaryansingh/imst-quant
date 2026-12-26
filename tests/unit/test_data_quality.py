"""Tests for data quality checks and how `quality-check` finds partitioned layers."""

import json
import sys
from datetime import date, timedelta
from types import SimpleNamespace

import polars as pl
import pytest
import structlog

from imst_quant.cli import cmd_quality_check, create_parser
from imst_quant.utils.data_quality import (
    check_missing_dates,
    detect_outliers,
    generate_quality_report,
    validate_ohlcv,
    validate_returns,
)


def _bars(days, ticker="AAPL", price=100.0):
    n = len(days)
    return pl.DataFrame({
        "ticker": [ticker] * n,
        "date": [str(d) for d in days],
        "open": [price] * n,
        "high": [price + 1] * n,
        "low": [price - 1] * n,
        "close": [price] * n,
        "volume": [1000] * n,
    })


def _weekdays(start, n):
    days = (start + timedelta(days=i) for i in range(n * 2))
    return [d for d in days if d.weekday() < 5][:n]


def _categories(report):
    return {i["category"] for i in report["issues"]}


@pytest.mark.parametrize("bad", [None, float("nan")])
def test_missing_prices_are_reported(bad):
    df = _bars(_weekdays(date(2024, 1, 1), 3)).with_columns(
        close=pl.Series([100.0, bad, 100.0])
    )
    issues = validate_ohlcv(df)
    assert [(i.category, i.affected_rows) for i in issues] == [("missing_data", 1)]


def test_nan_return_is_missing_not_extreme():
    issues = validate_returns(pl.DataFrame({"return_1d": [0.01, float("nan"), -0.01]}))
    assert [i.category for i in issues] == ["missing_data"]


def test_integer_returns_do_not_crash():
    assert validate_returns(pl.DataFrame({"return_1d": [0, 0, 0]})) == []


def test_duplicate_bars_are_reported_per_asset():
    days = _weekdays(date(2024, 1, 1), 5)
    clean = pl.concat([_bars(days), _bars(days, "XOM", 50.0)])
    assert "duplicate" not in _categories(generate_quality_report(clean))
    report = generate_quality_report(pl.concat([clean, _bars(days[:2])]))
    dup = [i for i in report["issues"] if i["category"] == "duplicate"]
    assert dup[0]["affected_rows"] == 2 and dup[0]["severity"] == "error"


def test_many_posts_per_day_are_not_duplicates():
    posts = pl.DataFrame({"id": ["a", "b"], "date": ["2024-01-01"] * 2, "score": [1, 2]})
    assert generate_quality_report(posts)["issues"] == []


@pytest.mark.parametrize(
    "prev, curr, gap",
    [
        (date(2024, 3, 28), date(2024, 4, 1), False),  # Good Friday
        (date(2024, 1, 5), date(2024, 1, 8), False),  # weekend
        (date(2024, 1, 12), date(2024, 1, 16), False),  # MLK Monday
        (date(2024, 1, 9), date(2024, 1, 12), True),  # Wed + Thu missing
        (date(2024, 1, 10), date(2024, 1, 15), True),  # Thu + Fri missing
    ],
)
@pytest.mark.parametrize("as_text", [True, False])
def test_gaps_count_weekdays(prev, curr, gap, as_text):
    days = [str(prev), str(curr)] if as_text else [prev, curr]
    assert bool(check_missing_dates(pl.DataFrame({"date": days}))) is gap


def test_timestamps_as_text_do_not_crash():
    df = pl.DataFrame({"date": ["2024-01-02 09:30:00", "2024-01-02 09:31:00"]})
    assert check_missing_dates(df) == []


def test_outliers_are_judged_within_each_asset():
    cheap = [10.0 + i % 3 for i in range(90)]
    dear = [900.0 + i % 3 for i in range(10)]
    df = pl.DataFrame({"ticker": ["A"] * 90 + ["B"] * 10, "close": cheap + dear})
    assert detect_outliers(df, ["close"])[0].affected_rows == 10
    assert detect_outliers(df, ["close"], asset_col="ticker") == []
    spiked = df.with_columns(
        close=pl.when(pl.int_range(pl.len()) == 5).then(500.0).otherwise("close")
    )
    for method, threshold in (("iqr", 1.5), ("zscore", 3.0)):
        found = detect_outliers(spiked, ["close"], method, threshold, asset_col="ticker")
        assert found[0].affected_rows == 1


def test_custom_ohlcv_column_names():
    df = _bars(_weekdays(date(2024, 1, 1), 3)).rename({"open": "o", "high": "h"})
    names = {"open": "o", "high": "h", "low": "low", "close": "close", "volume": "volume"}
    assert generate_quality_report(df, ohlcv_cols=names)["issues"] == []


@pytest.fixture
def run_bronze(tmp_path, capsys, monkeypatch):
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    data = SimpleNamespace(bronze_dir=tmp_path, silver_dir=tmp_path, gold_dir=tmp_path)
    monkeypatch.setattr(
        "imst_quant.config.settings.Settings", lambda: SimpleNamespace(data=data)
    )

    def run(days, *extra):
        for d in days:
            part = tmp_path / "market" / f"date={d}"
            part.mkdir(parents=True)
            _bars([d]).write_parquet(part / "data.parquet")
        args = create_parser().parse_args(["quality-check", "--layer", "bronze", *extra])
        return cmd_quality_check(args), capsys.readouterr().out

    yield run
    structlog.reset_defaults()


def test_quality_check_reads_date_partitions(run_bronze):
    days = _weekdays(date(2024, 1, 1), 15)
    code, out = run_bronze(days[:5] + days[10:])  # a week is missing
    assert code == 0
    assert "Checking 10 file(s)" in out
    assert "market/date=*/data.parquet" in out
    assert "1 date gaps" in out


def test_quality_check_date_selects_one_partition(run_bronze):
    code, out = run_bronze(_weekdays(date(2024, 1, 1), 5), "--date", "2024-01-03", "--json")
    assert code == 0
    assert json.loads(out)["files_checked"] == 1
