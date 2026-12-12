"""Constant return series must not produce NaN Cornish-Fisher outputs."""

import math

import polars as pl

from imst_quant.utils.cornish_fisher_var import (
    cornish_fisher_var,
    jarque_bera_test,
    modified_sharpe_ratio,
    risk_summary,
)


def test_constant_gain_has_zero_var():
    s = pl.Series([0.01] * 30)
    assert cornish_fisher_var(s) == 0.0
    assert modified_sharpe_ratio(s) == 0.0
    jb = jarque_bera_test(s)
    assert jb["pvalue"] == 1.0 and not math.isnan(jb["skewness"])


def test_constant_loss_var_is_the_loss():
    s = pl.Series([-0.01] * 30)
    assert abs(cornish_fisher_var(s) - 0.01) < 1e-12
    assert not math.isnan(risk_summary(s).cornish_fisher_cvar)
