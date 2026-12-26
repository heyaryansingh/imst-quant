"""imst backtest trades the trained model's own out-of-sample forecasts."""

from datetime import date, timedelta

import polars as pl
import pytest

from imst_quant.cli import main
from imst_quant.models.out_of_sample import out_of_sample_predictions


def _write_features(path, n=60):
    """Sentiment perfectly announces the next day's direction."""
    rows = []
    for asset, phase in (("AAPL", 0), ("JPM", 1)):
        up = [((i // 2) + phase) % 2 == 0 for i in range(n + 1)]
        for i in range(n):
            rows.append(
                {
                    "date": (date(2024, 1, 1) + timedelta(days=i)).isoformat(),
                    "asset_id": asset,
                    "return_1d": 0.01 if up[i] else -0.01,
                    "sentiment_index": 1.0 if up[i + 1] else -1.0,
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(path)


@pytest.fixture
def gold(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_features(tmp_path / "data/gold/features.parquet")
    return tmp_path / "data/gold"


def _run(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["imst", "backtest", *argv])
    return main()


def test_lightgbm_forecasts_are_held_out_and_profitable(gold):
    preds = out_of_sample_predictions(gold / "features.parquet", "lightgbm", test_fraction=0.25)
    assert preds["date"].min() == "2024-02-15"  # last 15 of 60 dates
    assert preds.height == 30

    from imst_quant.trading.backtest import run_backtest

    result = run_backtest(gold / "features.parquet", preds, transaction_cost=0.0)
    assert result["hit_rate"] == 1.0


def test_command_trades_and_can_replay(gold, monkeypatch, capsys):
    assert _run(monkeypatch, "--model", "lightgbm") == 0
    out = capsys.readouterr().out
    assert "Hit Rate:     100.00%" in out
    assert (gold / "lightgbm_model.txt").exists()
    assert _run(monkeypatch, "--model", "lightgbm", "--backtest-only") == 0
    assert "Hit Rate:     100.00%" in capsys.readouterr().out


def test_neural_model_runs_end_to_end(gold, monkeypatch, capsys):
    assert _run(monkeypatch, "--model", "lstm", "--epochs", "1") == 0
    assert "Out of sample: 2024-02-12" in capsys.readouterr().out


def test_backtest_only_without_forecasts_is_an_error(gold, monkeypatch, capsys):
    assert _run(monkeypatch, "--model", "cnn", "--backtest-only") == 1
    assert "No saved forecasts" in capsys.readouterr().out


def test_bad_fraction_rejected(gold):
    with pytest.raises(ValueError, match="test_fraction"):
        out_of_sample_predictions(gold / "features.parquet", test_fraction=1.0)
