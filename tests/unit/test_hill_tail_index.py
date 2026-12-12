"""Tests for the Hill tail-index estimator."""

import numpy as np
import polars as pl
import pytest

from imst_quant.utils.tail_risk import calculate_all_tail_metrics, hill_tail_index


def test_recovers_pareto_exponent():
    rng = np.random.default_rng(0)
    losses = rng.pareto(3.0, 20000) + 1.0  # P(L > x) = x^-3
    alpha = hill_tail_index(pl.Series(-losses * 0.01))
    assert alpha == pytest.approx(3.0, rel=0.1)


def test_normal_tail_scores_thinner_than_student_t():
    rng = np.random.default_rng(1)
    normal = hill_tail_index(pl.Series(rng.normal(0, 0.01, 5000)))
    fat = hill_tail_index(pl.Series(rng.standard_t(2, 5000) * 0.01))
    assert fat < 3 < normal


def test_short_or_lossless_samples_return_none():
    assert hill_tail_index(pl.Series([-0.01] * 50)) is None  # k < 10
    assert hill_tail_index(pl.Series(np.linspace(0.001, 0.02, 1000))) is None  # no losses
    assert hill_tail_index(pl.Series([-0.01] * 1000)) is None  # flat tail


def test_rejects_bad_tail_fraction():
    with pytest.raises(ValueError):
        hill_tail_index(pl.Series([0.01, -0.01]), tail_fraction=1.5)


def test_included_in_all_metrics():
    assert calculate_all_tail_metrics(pl.Series([0.01, -0.02]))["hill_tail_index"] is None
