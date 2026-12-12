"""Rogers-Satchell / Yang-Zhang range volatility estimators."""

import numpy as np
import pandas as pd
import pytest

from imst_quant.utils.volatility_forecast import (
    rogers_satchell_volatility,
    yang_zhang_volatility,
)


def _gbm_ohlc(n=2000, sigma=0.02, drift=0.0, steps=50, seed=0):
    rng = np.random.default_rng(seed)
    step_sd = sigma / np.sqrt(steps)
    log_p = np.cumsum(rng.normal(drift / steps, step_sd, n * steps)).reshape(n, steps)
    opens = np.concatenate([[0.0], log_p[:-1, -1]])
    paths = np.column_stack([opens, log_p])
    o, c = paths[:, 0], paths[:, -1]
    h, lo = paths.max(axis=1), paths.min(axis=1)
    return tuple(pd.Series(np.exp(x) * 100) for x in (o, h, lo, c))


def test_rs_and_yz_recover_true_vol():
    o, h, lo, c = _gbm_ohlc()
    for fn in (rogers_satchell_volatility, yang_zhang_volatility):
        est = fn(o, h, lo, c, window=1999, annualize=False).iloc[-1]
        # discrete sampling biases range estimators slightly low
        assert 0.017 < est < 0.021, (fn.__name__, est)


def test_rs_is_drift_independent():
    flat = rogers_satchell_volatility(*_gbm_ohlc(drift=0.0), window=2000, annualize=False).iloc[-1]
    trend = rogers_satchell_volatility(*_gbm_ohlc(drift=0.02), window=2000, annualize=False).iloc[-1]
    assert abs(flat - trend) / flat < 0.05


def test_yz_needs_prior_close_and_window():
    o, h, lo, c = _gbm_ohlc(n=30)
    vol = yang_zhang_volatility(o, h, lo, c, window=5)
    assert vol.iloc[:5].isna().all() and vol.iloc[5:].notna().all()
    with pytest.raises(ValueError):
        yang_zhang_volatility(o, h, lo, c, window=1)
