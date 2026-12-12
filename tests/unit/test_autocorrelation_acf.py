"""calculate_autocorrelation uses the standard full-sample ACF."""

import numpy as np
import pandas as pd

from imst_quant.utils.data_utils import calculate_autocorrelation


def test_matches_textbook_acf_and_handles_edges():
    x = pd.Series([1.0, 3.0, 2.0, 5.0, 4.0, np.nan, 6.0])
    acf = calculate_autocorrelation(x, max_lags=8)
    v = x.dropna().to_numpy() - x.dropna().mean()
    assert acf[0] == 1.0
    assert np.isclose(acf[1], np.dot(v[:-1], v[1:]) / np.dot(v, v))
    assert acf.iloc[6:].isna().all()  # lags >= n are undefined
    flat = calculate_autocorrelation(pd.Series([0.01] * 10), max_lags=3)
    assert list(flat) == [1.0, 0.0, 0.0, 0.0]
    # pandas autocorr gives -1 here; the true ACF is bounded well inside that
    assert abs(calculate_autocorrelation(pd.Series([0.01, -0.02, 0.005]), max_lags=1)[1]) < 1
