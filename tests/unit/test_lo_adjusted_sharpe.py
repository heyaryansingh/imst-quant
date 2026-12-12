import numpy as np
import polars as pl

from imst_quant.utils.risk_metrics import lo_adjusted_sharpe, sharpe_ratio


def _ar1(phi, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0005, 0.01, n)
    r = np.empty(n)
    r[0] = e[0]
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]
    return pl.Series(r)


def test_iid_returns_match_naive_sharpe():
    r = _ar1(0.0)
    assert abs(lo_adjusted_sharpe(r) - sharpe_ratio(r)) / abs(sharpe_ratio(r)) < 0.15


def test_positive_autocorrelation_shrinks_sharpe():
    r = _ar1(0.4)
    # Theoretical factor for AR(1) phi=0.4 is ~sqrt((1-phi)/(1+phi)) = 0.65
    ratio = lo_adjusted_sharpe(r) / sharpe_ratio(r)
    assert 0.5 < ratio < 0.8


def test_flat_series_is_zero():
    assert lo_adjusted_sharpe(pl.Series([0.01] * 50)) == 0.0
