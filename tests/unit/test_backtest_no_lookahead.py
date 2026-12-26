"""run_backtest must pay forecasts with the next return and charge costs on turnover."""

import polars as pl
import pytest

from imst_quant.trading.backtest import backtest_positions, run_backtest

DATES = [f"2024-01-0{i}" for i in range(1, 6)]


def _features(returns, asset="A"):
    return pl.DataFrame({"date": DATES, "asset_id": [asset] * 5, "return_1d": returns})


def _preds(probs, asset="A"):
    return pl.DataFrame({"date": DATES, "asset_id": [asset] * 5, "prob_up": probs})


def _run(tmp_path, features, preds, cost=0.0):
    features.write_parquet(tmp_path / "f.parquet")
    return run_backtest(tmp_path / "f.parquet", preds, transaction_cost=cost)


def test_known_return_earns_nothing(tmp_path):
    # Forecast = sign of the return already printed on the row, on a series that
    # alternates: scored on its own row it always wins, on the next it always loses.
    returns = [0.01, -0.01, 0.01, -0.01, 0.01]
    preds = _preds([0.9 if r > 0 else 0.1 for r in returns])
    result = _run(tmp_path, _features(returns), preds)
    assert result["total_pnl"] == pytest.approx(-0.04)
    assert result["hit_rate"] == 0.0


def test_costs_charged_on_position_changes(tmp_path):
    held = _run(tmp_path, _features([0.0] * 5), _preds([0.9] * 5), cost=0.001)
    assert held["total_pnl"] == pytest.approx(-0.001)
    assert held["trades"] == 1
    flip = _run(tmp_path, _features([0.0] * 5), _preds([0.9, 0.1, 0.1, 0.1, 0.1]), cost=0.001)
    assert flip["total_pnl"] == pytest.approx(-0.003)  # open 1 unit, flip 2


def test_assets_do_not_share_returns():
    features = pl.concat([_features([0.01] * 5, "A"), _features([-0.01] * 5, "B")])
    preds = pl.concat([_preds([0.9] * 5, "A"), _preds([0.1] * 5, "B")])
    out = backtest_positions(features.sort("date"), preds, transaction_cost=0.0)
    assert out.height == 8
    assert out["pnl"].to_list() == pytest.approx([0.01] * 8)


def test_only_forecast_span_is_simulated(tmp_path):
    result = _run(tmp_path, _features([0.01, 0.02, 0.03, 0.02, 0.01]), _preds([0.9] * 5)[2:4])
    assert result["days"] == 2
    assert result["total_pnl"] == pytest.approx(0.03)


def test_nan_forecast_or_return_does_not_poison_totals(tmp_path):
    result = _run(
        tmp_path,
        _features([0.01, float("nan"), 0.01, 0.01, 0.01]),
        _preds([0.9, float("nan"), 0.9, 0.9, 0.9]),
    )
    assert result["total_pnl"] == pytest.approx(0.02)


def test_sharpe_is_annualized_mean_over_std(tmp_path):
    result = _run(tmp_path, _features([0.0, 0.01, 0.02, 0.01, 0.02]), _preds([0.9] * 5))
    daily = pl.Series([0.01, 0.02, 0.01, 0.02])
    assert result["sharpe"] == pytest.approx(daily.mean() / daily.std() * 252**0.5)
