import polars as pl
import pytest

from imst_quant.utils.signal_filtering import calculate_signal_decay


def test_constant_signal_decays_by_half_life():
    out = calculate_signal_decay(
        pl.DataFrame({"signal": [1.0] * 5}), half_life=2, min_threshold=0.0
    )["signal_decayed"].to_list()
    assert out[0] == pytest.approx(1.0)
    assert out[2] == pytest.approx(0.5)
    assert out[4] == pytest.approx(0.25)


def test_decay_restarts_when_signal_changes():
    out = calculate_signal_decay(
        pl.DataFrame({"signal": [1.0] * 30 + [-1.0, -1.0, -1.0]}), half_life=2, min_threshold=0.0
    )["signal_decayed"].to_list()
    assert out[29] == pytest.approx(0.5 ** 14.5)
    assert out[30:] == pytest.approx([-1.0, -(0.5 ** 0.5), -0.5])


def test_adaptive_threshold_flat_and_low_vol():
    from imst_quant.utils.signal_filtering import calculate_adaptive_threshold

    flat = calculate_adaptive_threshold(
        pl.DataFrame({"signal": [0.6] * 25, "volatility": [0.2] * 25}), lookback=5
    )
    assert flat["threshold"].to_list() == [0.5] * 25 and flat["above_threshold"].all()
    vol = [1.0] * 19 + [0.0]  # last bar ~4.4 sd below mean -> raw threshold negative
    low = calculate_adaptive_threshold(pl.DataFrame({"signal": [0.01] * 20, "volatility": vol}))
    assert low["threshold"][-1] == pytest.approx(0.05) and not low["above_threshold"][-1]
