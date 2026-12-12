import math

import polars as pl

from imst_quant.utils.trade_performance import calculate_trade_metrics, system_quality_number


def test_sqn_matches_formula_and_caps_trade_count():
    r = [2.0, -1.0, 1.5, -1.0, 3.0]
    mean = sum(r) / 5
    std = math.sqrt(sum((x - mean) ** 2 for x in r) / 4)
    assert math.isclose(system_quality_number(r), math.sqrt(5) * mean / std)
    # 400 trades with the same R profile score as 100: cap keeps N from inflating it
    assert math.isclose(system_quality_number(r * 80), system_quality_number(r * 20), rel_tol=0.02)


def test_sqn_degenerate_inputs_are_nan():
    assert math.isnan(system_quality_number([1.0]))
    assert math.isnan(system_quality_number([1.0, 1.0, 1.0]))
    assert math.isnan(system_quality_number([float("nan"), 1.0]))


def test_trade_metrics_reports_sqn_with_risk_column():
    m = calculate_trade_metrics(pl.DataFrame({"pnl": [100.0, -50.0, 150.0], "risk": [50.0] * 3}))
    assert math.isclose(m["sqn"], system_quality_number([2.0, -1.0, 3.0]))
